"""Lockstep batched play: many Rounds at once, one batched forward per tick.

The greedy promotion gate and the full tournament play every Round serially with
the deployed `MLAgent`, which runs one batch-1 network forward per Decision. On
CPU that per-call cost dominates: ~70% of a gate window's wall time, ~40% of a
whole co-train run (profiled 2026-12-05).

Lockstep play runs a chunk of Rounds in threads and swaps the agents' network
modules for proxies that hand each forward to a shared `LockstepBatcher`. A
forward blocks until EVERY live Round is waiting on one too, then the batcher
concatenates the requests per module and runs them as a single call. Each Round
sees the same row of the same network it would have seen alone, so the agent's
decision logic — featurize, legal masks, ranking, fallbacks — is untouched. The
GIL already serialises the Python half, so threads cost nothing there; the win is
purely the batched matmul.

Determinism: a Round's moves depend only on its own Position and the networks'
outputs for its own rows, so results match the serial path exactly (pinned by
tests/eval/test_lockstep.py) as long as the batched kernels reproduce the batch-1
values, which holds for the MLP nets on CPU.
"""

from __future__ import annotations

import threading
from typing import Callable

import numpy as np
import torch

# The MLAgent attributes that hold a network. Anything else that quacks like an
# Agent (RuleAgent, RandomAgent) has none of them and plays through unchanged.
_MODULE_ATTRS = ("_module", "_schupfen", "_tichu_call", "_grand_call")

# Rounds in flight per process. Measured on the v7 exports (2026-12-05): 64 -> 128
# is ~11% faster, beyond 128 flat — the residue is engine Python, not forwards.
DEFAULT_CONCURRENCY = 128


class _Request:
    __slots__ = ("module", "args", "result", "error", "done")

    def __init__(self, module, args):
        self.module = module
        self.args = args
        self.result = None
        self.error: BaseException | None = None
        self.done = False


class _Proxy:
    """Stands in for a network module; every call goes through the batcher."""

    def __init__(self, batcher: "LockstepBatcher", module):
        self._batcher = batcher
        self.module = module

    def __call__(self, *args):
        return self._batcher.submit(self.module, args)


class LockstepBatcher:
    """Collects forwards from `live` threads and runs them as batched calls.

    Protocol: call `expect(n)` before starting n threads, and run each thread's
    body through `run(fn, ...)` so its exit is counted. A batch is flushed as soon
    as every live thread is waiting on a forward — a thread that is still doing
    Python work (or has finished) never holds the others up for longer than it
    takes to reach its next forward."""

    def __init__(self, *, served: bool = False) -> None:
        lock = threading.RLock()
        self._cv = threading.Condition(lock)
        # `served`: forwards run on the one thread inside `serve()` instead of on
        # whichever thread completed the batch. The CPU float kernels keep ~1 MB of
        # scratch for every thread that ever ran one and do not free it when the
        # thread ends, so short-lived threads must not run forwards themselves.
        self._ready = threading.Condition(lock) if served else None
        self._live = 0
        self._queue: list[_Request] = []
        self.batches = 0  # forwards actually run (diagnostic)

    def expect(self, n: int) -> None:
        with self._cv:
            self._live += n

    def run(self, fn: Callable, *args):
        try:
            return fn(*args)
        finally:
            with self._cv:
                self._live -= 1
                self._maybe_flush()

    def serve(self) -> None:
        """Run every batch on the calling thread until no thread is live."""
        with self._cv:
            while self._live:
                if self._queue and len(self._queue) >= self._live:
                    self._flush()
                else:
                    self._ready.wait()

    def proxy(self, module) -> _Proxy:
        return _Proxy(self, module)

    def submit(self, module, args: tuple):
        req = _Request(module, args)
        with self._cv:
            self._queue.append(req)
            self._maybe_flush()
            while not req.done:
                self._cv.wait()
        if req.error is not None:
            raise req.error
        return req.result

    # -- internals (called with the lock held) --------------------------------

    def _maybe_flush(self) -> None:
        full = self._queue and len(self._queue) >= self._live
        if self._ready is not None:
            if full or not self._live:
                self._ready.notify()
        elif full:
            self._flush()

    def _flush(self) -> None:
        queue, self._queue = self._queue, []
        groups: dict[tuple, list[_Request]] = {}
        for req in queue:
            groups.setdefault(_group_key(req), []).append(req)
        for reqs in groups.values():
            self._run_group(reqs)
        self._cv.notify_all()

    def _run_group(self, reqs: list[_Request]) -> None:
        self.batches += 1
        try:
            sizes = [int(r.args[0].shape[0]) for r in reqs]
            n_args = len(reqs[0].args)
            batched = [torch.cat([r.args[i] for r in reqs], dim=0) for i in range(n_args)]
            with torch.no_grad():
                out = reqs[0].module(*batched)
            offsets = np.cumsum([0] + sizes)
            for r, lo, hi in zip(reqs, offsets[:-1], offsets[1:]):
                r.result = _slice_rows(out, int(lo), int(hi))
        except Exception as e:  # noqa: BLE001 - every caller sees the failure
            for r in reqs:
                r.error = e
        for r in reqs:
            r.done = True


def _group_key(req: _Request) -> tuple:
    return (id(req.module),) + tuple(
        (tuple(a.shape[1:]), a.dtype) for a in req.args
    )


def _slice_rows(out, lo: int, hi: int):
    if isinstance(out, torch.Tensor):
        return out[lo:hi]
    if isinstance(out, dict):
        return {k: _slice_rows(v, lo, hi) for k, v in out.items()}
    if isinstance(out, (tuple, list)):
        return type(out)(_slice_rows(v, lo, hi) for v in out)
    raise TypeError(f"cannot split a batched network output of type {type(out)!r}")


def _patch(agents, batcher: LockstepBatcher) -> list[tuple]:
    """Swap each distinct agent's network modules for batcher proxies; returns
    what `_unpatch` needs to put them back."""
    saved = []
    seen: set[int] = set()
    for agent in agents:
        if id(agent) in seen:
            continue
        seen.add(id(agent))
        for attr in _MODULE_ATTRS:
            module = getattr(agent, attr, None)
            if module is not None and not isinstance(module, _Proxy):
                saved.append((agent, attr, module))
                setattr(agent, attr, batcher.proxy(module))
    return saved


def _unpatch(saved: list[tuple]) -> None:
    for agent, attr, module in saved:
        setattr(agent, attr, module)


def run_lockstep(agents, jobs: list[Callable], *, concurrency: int) -> list:
    """Run `jobs` in threads with the network forwards of `agents` batched;
    results in job order. The first error is re-raised.

    `agents` are patched for the duration of the call, so no other thread may use
    them meanwhile, and it must not run inside another lockstep batch."""
    results: list = [None] * len(jobs)
    errors: list[BaseException] = []
    batcher = LockstepBatcher(served=True)
    lock = threading.Lock()
    pending = iter(range(len(jobs)))

    def worker() -> None:
        while True:
            with lock:
                i = next(pending, None)
            if i is None or errors:
                return
            try:
                results[i] = jobs[i]()
            except BaseException as e:  # noqa: BLE001 - re-raised on the caller
                errors.append(e)
                return

    k = min(int(concurrency), len(jobs))
    saved = _patch(agents, batcher)
    try:
        threads = [threading.Thread(target=batcher.run, args=(worker,), daemon=True)
                   for _ in range(k)]
        batcher.expect(k)
        for t in threads:
            t.start()
        batcher.serve()
        for t in threads:
            t.join()
    finally:
        _unpatch(saved)
    if errors:
        raise errors[0]
    return results


def play_positions_lockstep(
    agent_a, agent_b, positions: list, *, concurrency: int = DEFAULT_CONCURRENCY,
    progress: Callable[[int], None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop-in for `tournament._play_pair_full`: seat-swapped A-minus-B
    `(totals, call_bonuses)`, 2 entries per Position in Position order, with up to
    `concurrency` Positions in flight and their forwards batched together."""
    from tichu_eval.tournament import _play_one_position

    n = len(positions)
    results: list[tuple | None] = [None] * n
    errors: list[BaseException] = []
    batcher = LockstepBatcher()
    next_idx = [0]
    idx_lock = threading.Lock()

    def worker() -> None:
        while True:
            with idx_lock:
                i = next_idx[0]
                if i >= n or errors:
                    return
                next_idx[0] = i + 1
            try:
                results[i] = _play_one_position(agent_a, agent_b, positions[i])
            except BaseException as e:  # noqa: BLE001 - re-raised on the caller
                errors.append(e)
                return
            if progress is not None:
                progress(1)

    k = max(1, min(int(concurrency), n))
    saved = _patch((agent_a, agent_b), batcher)
    try:
        threads = [threading.Thread(target=batcher.run, args=(worker,), daemon=True)
                   for _ in range(k)]
        batcher.expect(k)
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        _unpatch(saved)
    if errors:
        raise errors[0]
    totals: list[float] = []
    bonuses: list[float] = []
    for t0, b0, t1, b1 in results:  # type: ignore[misc]
        totals.extend((t0, t1))
        bonuses.extend((b0, b1))
    return np.array(totals, dtype=np.float64), np.array(bonuses, dtype=np.float64)
