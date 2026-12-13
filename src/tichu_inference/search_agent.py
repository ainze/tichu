"""The Grandmaster tier: the policy plus Value Search, off the event loop.

`/act` answers the other tiers inline in a few milliseconds. A search takes
seconds in the worst case and half of it is Python, so it runs in a worker
process: the event loop, `/health` and the other tiers never wait for it. Only
on-turn Play Decisions with a choice are searched. Calls, Wishes, the Dragon
give, Schupfen and Bomb Windows get the policy's answer at once, because search
gained nothing there (1,200 deals, 2026-12-13).

The policy's move is computed first, so it can always be served: when the time
limit passes (waiting for a free worker included) or when the search fails.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context

from tichu_engine.legality import is_bomb_window_seat, legal_actions_for
from tichu_inference.codec import private_state_to_json
from tichu_ml.agent import Agent

log = logging.getLogger(__name__)

TOP_K = 2  # alternatives compared with the policy's move
CONCURRENCY = 64  # play-outs batched together; covers 3 candidates x 16 worlds

# What became of a Decision's search (`search` in the /act answer, /metrics).
OUTCOMES = ("kept", "changed", "timeout", "error")


def is_searched(private_state) -> bool:
    """An on-turn Play Decision with more than one legal move."""
    public = private_state.public
    return (public.pending_decision is None
            and not is_bomb_window_seat(public, private_state.player)
            and len(legal_actions_for(private_state)) > 1)


class SearchAgent(Agent):
    """`policy` answers everything; `act_async` also searches.

    `nets` are the `MLAgent` constructor arguments the worker processes load
    their own copy from. Raises when a worker cannot load or run a search, so a
    bad config stops the service at startup like any other tier's."""

    def __init__(self, policy, *, nets: dict, worlds: int, stages=None,
                 compressed: bool = True, time_limit_s: float = 10.0,
                 workers: int = 1) -> None:
        self.policy = policy
        self._time_limit_s = float(time_limit_s)
        self._workers = int(workers)
        self._spec = dict(nets=nets, worlds=int(worlds),
                          stages=list(stages) if stages else None, compressed=bool(compressed))
        self._pool = self._start_pool()
        for ready in [self._pool.submit(_ready) for _ in range(self._workers)]:
            ready.result()

    def _start_pool(self) -> ProcessPoolExecutor:
        return ProcessPoolExecutor(
            self._workers, mp_context=get_context("spawn"),
            initializer=_load_worker, initargs=(self._spec,))

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    # -- the policy's own answers --------------------------------------------

    @property
    def last_fallback_used(self) -> bool:
        return self.policy.last_fallback_used

    @last_fallback_used.setter
    def last_fallback_used(self, value: bool) -> None:
        self.policy.last_fallback_used = value

    def act(self, private_state):
        return self.policy.act(private_state)

    def should_call(self, private_state, kind: str) -> bool:
        return self.policy.should_call(private_state, kind)

    # -- search ---------------------------------------------------------------

    async def act_async(self, private_state):
        """`(move, outcome)`; the outcome is None when nothing was searched."""
        deadline = time.time() + self._time_limit_s
        chosen = self.policy.act(private_state)
        if self.policy.last_fallback_used or not is_searched(private_state):
            return chosen, None
        pool = self._pool
        try:
            action, timed_out = await asyncio.wait_for(
                asyncio.wrap_future(
                    pool.submit(_search, private_state, _seed(private_state), deadline)),
                timeout=deadline - time.time())
        except asyncio.TimeoutError:
            log.warning("search not done within %.1fs, serving the policy's move",
                        self._time_limit_s)
            return chosen, "timeout"
        except Exception as exc:  # noqa: BLE001 - the policy's move is always playable
            log.exception("search failed, serving the policy's move")
            if isinstance(exc, BrokenProcessPool) and self._pool is pool:
                self._pool = self._start_pool()  # a worker died (out of memory, say)
            return chosen, "error"
        if timed_out:
            return chosen, "timeout"
        return action, "kept" if action == chosen else "changed"


def _seed(private_state) -> int:
    """The same Decision draws the same worlds, so a reported move can be replayed."""
    return zlib.crc32(json.dumps(private_state_to_json(private_state)).encode())


# -- in the worker process ----------------------------------------------------

_searcher = None


def _load_worker(spec: dict) -> None:
    global _searcher
    import copy

    import torch

    from tichu_inference.ml_agent import MLAgent
    from tichu_training.search.compressed_net import compressed_agent
    from tichu_training.search.value_search import ValueSearchAgent

    torch.set_num_threads(1)  # more threads gain ~10% and take cores from the other tiers
    policy = MLAgent(**spec["nets"])
    # A copy either way: a running search swaps the networks of its play-out agent.
    field = compressed_agent(policy) if spec["compressed"] else copy.copy(policy)
    _searcher = ValueSearchAgent(
        policy, None, field=[field] * 4, worlds=spec["worlds"], stages=spec["stages"],
        top_k=TOP_K, depth=None, sampler="uniform", concurrency=CONCURRENCY)


def _ready() -> bool:
    return _searcher is not None


def _search(private_state, seed: int, deadline: float):
    _searcher.reseed(seed)
    action = _searcher.act(private_state, deadline=deadline)
    return action, _searcher.timed_out
