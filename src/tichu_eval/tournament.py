"""All-vs-all tournament orchestrator.

For every unordered pair of named agents, plays each deal in the pool twice
with seat-swap (A in team-0 seats, then B in team-0 seats) to cancel the
team-assignment advantage of the Mahjong holder being at a fixed seat.

The output is a paired-difference matrix: mean A-minus-B score delta per pair,
with a percentile bootstrap 95% CI computed from the per-deal deltas.
"""

import contextlib
import itertools
import logging
import multiprocessing as mp
import os
import pickle
import tempfile
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from tichu_engine.state import GameState
from tichu_eval.play import play_round
from tichu_eval.play_full import play_full_round
from tichu_ml.agent import Agent


log = logging.getLogger(__name__)

# Target Position count per parallel task when a progress bar is attached. Small
# enough that the bar advances many times per pair, large enough that per-chunk
# pickling/IPC stays negligible (each chunk returns only a short list of floats).
_PROGRESS_CHUNK = 64


@dataclass
class MatrixResult:
    rows: list[dict]
    _mean: dict[tuple[str, str], float] = field(default_factory=dict)
    _ci: dict[tuple[str, str], tuple[float, float]] = field(default_factory=dict)
    _n: dict[tuple[str, str], int] = field(default_factory=dict)
    _call_bonus_mean: dict[tuple[str, str], float] = field(default_factory=dict)
    _win_rate: dict[tuple[str, str], float] = field(default_factory=dict)
    _tie_rate: dict[tuple[str, str], float] = field(default_factory=dict)
    # Decomposition of the total margin into its Call-bonus and card-play halves,
    # each with its own CI. A pair can be near-zero overall while both halves are
    # large and opposite — the iter27008 ship check was +0.14 total from +5.49 card
    # play and -5.35 call bonus — and reporting only the total hides that entirely.
    _call_bonus_ci: dict[tuple[str, str], tuple[float, float]] = field(default_factory=dict)
    _play_mean: dict[tuple[str, str], float] = field(default_factory=dict)
    _play_ci: dict[tuple[str, str], tuple[float, float]] = field(default_factory=dict)

    def call_bonus_ci(self, a: str, b: str) -> tuple[float, float]:
        return self._call_bonus_ci.get((a, b), (0.0, 0.0))

    def play_mean(self, a: str, b: str) -> float:
        """Total margin minus the Call-bonus component: pure card play."""
        return self._play_mean.get((a, b), 0.0)

    def play_ci(self, a: str, b: str) -> tuple[float, float]:
        return self._play_ci.get((a, b), (0.0, 0.0))

    def mean(self, a: str, b: str) -> float:
        return self._mean[(a, b)]

    def ci(self, a: str, b: str) -> tuple[float, float]:
        return self._ci[(a, b)]

    def n(self, a: str, b: str) -> int:
        return self._n[(a, b)]

    def win_rate(self, a: str, b: str) -> float:
        """Fraction of paired observations (Rounds, seat-swap) where A out-scored
        B — i.e. A-minus-B delta > 0. This is a PER-ROUND win-rate over the Pool,
        NOT a games-to-1000 win-rate. `win_rate(a,b) + tie_rate(a,b) +
        win_rate(b,a) == 1`."""
        return self._win_rate[(a, b)]

    def tie_rate(self, a: str, b: str) -> float:
        """Fraction of paired observations that tied exactly (delta == 0, i.e. a
        50-50 card-point split with no net Call-bonus). Symmetric: equal for
        (a,b) and (b,a)."""
        return self._tie_rate[(a, b)]

    def call_bonus_mean(self, a: str, b: str) -> float:
        """Mean A-minus-B Call-bonus delta per Round (Full-strength only; 0.0
        for the play-strength matrix, where calls are never made)."""
        return self._call_bonus_mean.get((a, b), 0.0)


def run_tournament(
    agents: dict[str, Agent],
    deals: list[GameState],
    *,
    bootstrap_iters: int = 1000,
    seed: int = 0,
) -> MatrixResult:
    """Play-strength all-vs-all matrix (no Schupfen, calls declined)."""
    def pair_fn(a: str, b: str):
        deltas = _play_pair(agents[a], agents[b], deals, label=f"{a} vs {b}")
        return deltas, None

    return _run_matrix(sorted(agents.keys()), pair_fn, bootstrap_iters, seed, len(deals))


def run_full_tournament(
    agent_builders: dict[str, Callable[[], Agent]],
    positions: list,
    *,
    bootstrap_iters: int = 1000,
    seed: int = 0,
    workers: int = 1,
    progress: Callable[[int], None] | None = None,
    paired: bool = False,
) -> MatrixResult:
    """Full-strength all-vs-all matrix: the complete stack (Grand-Tichu ->
    Schupfen -> Tichu -> Play), reporting the total delta plus the Call-bonus
    breakdown per pair. See ADR-0025.

    `paired` bootstraps per-DEAL seat-swap pair means instead of the 2N individual
    arrangements — the correct cluster for this design, which always seat-swaps
    (`_play_one_position`). It narrows the CI ~25% at an unchanged point estimate
    (rho ~ -0.43 measured on 40k ML-vs-ML deals). Off by default so existing
    matrices keep their historical (too-wide) intervals rather than silently
    shifting under a re-run.

    Agents are supplied as zero-argument **builder callables** (name -> builder)
    rather than live instances, so the same recipe can be rebuilt independently
    inside parallel workers (torch models do not pickle/fork cleanly). For the
    serial path the builders are simply invoked once up front.

    `workers` (default 1) sets the size of a process Pool that the Pool of
    Positions is chunked across. The play loop is embarrassingly parallel — every
    Position is independent — chunk results are stitched back in Position order,
    and the bootstrap is still drawn on the main process in pair order. So the
    *orchestration* is deterministic, and for **torch-free deterministic agents**
    (RuleAgent) a parallel run is bit-identical to the serial run for the same
    `seed`. Two caveats, both pre-existing and below the bootstrap CI:
      * **ML agents** are not bit-reproducible across the process boundary —
        identical inputs yield bit-different torch CPU logits in another process,
        occasionally flipping a near-tie greedy argmax. Parallel and serial then
        differ by torch float noise (~0.1% of the mean), not by anything the
        parallelization introduces.
      * **Stateful agents** (e.g. RandomAgent, which threads one RNG through the
        whole run) are reproducible per run-config but NOT stream-equal to serial
        under `workers > 1`, because each worker rebuilds its agents afresh.
    """
    names = sorted(agent_builders)

    if workers <= 1:
        agents = {name: agent_builders[name]() for name in names}

        def pair_fn(a: str, b: str):
            return _play_pair_full(
                agents[a], agents[b], positions, label=f"{a} vs {b}", progress=progress
            )

        return _run_matrix(names, pair_fn, bootstrap_iters, seed, len(positions),
                           paired=paired)

    return _run_full_tournament_parallel(
        names, agent_builders, positions, bootstrap_iters, seed, workers, progress,
        paired=paired,
    )


def _run_full_tournament_parallel(
    names, agent_builders, positions, bootstrap_iters, seed, workers, progress=None,
    paired: bool = False,
) -> MatrixResult:
    """Parallel full-strength matrix. Each worker rebuilds every agent once (from
    the builders) and caches the Pool of Positions; per-pair work is dispatched as
    a handful of contiguous Position-index chunks (NOT one task per Round — that
    would drown in pickling/IPC). Chunk results are stitched back in Position
    order so the delta arrays — and therefore the bootstrap — match the serial
    run exactly."""
    # Fail fast: build every agent once here so a broken builder (unknown
    # factory, missing checkpoint) raises a clear error on the main process
    # rather than from inside the Pool initializer — where an exception silently
    # deadlocks the run as multiprocessing endlessly respawns the dead worker.
    # The instances are discarded; workers rebuild their own (torch models do not
    # pickle/fork cleanly).
    for name in names:
        agent_builders[name]()

    # With a progress bar attached, cap chunk size so the bar advances steadily
    # through each pair instead of jumping when the few worker-sized chunks all
    # finish together at the end. Without a bar there is nothing to smooth, so the
    # coarse worker-sized chunking (less IPC) stands.
    bounds = _chunk_bounds(
        len(positions), workers,
        max_chunk=_PROGRESS_CHUNK if progress is not None else None,
    )
    ctx = mp.get_context("spawn")  # spawn on every platform; workers must rebuild.
    with _positions_file(positions) as positions_path, ctx.Pool(
        processes=workers,
        initializer=_worker_init,
        initargs=(agent_builders, positions_path),
    ) as pool:
        def pair_fn(a: str, b: str):
            log.debug("  [%s vs %s] dispatching %d chunks x2 (seat-swap)", a, b, len(bounds))
            # `callback` fires on the Pool's result-handler thread as each chunk
            # lands (completion order), advancing the bar by that chunk's Position
            # count. Result assembly below still reads `.get()` in submission order,
            # so the determinism guarantee is untouched — the bar is a side channel.
            pending = [
                pool.apply_async(
                    _worker_play_chunk, (a, b, start, end),
                    callback=(
                        None if progress is None
                        else (lambda _res, n=end - start: progress(n))
                    ),
                )
                for start, end in bounds
            ]
            totals: list[float] = []
            bonuses: list[float] = []
            for ar in pending:  # chunk order == Position order == serial order.
                chunk_totals, chunk_bonuses = ar.get()
                totals.extend(chunk_totals)
                bonuses.extend(chunk_bonuses)
            return (
                np.array(totals, dtype=np.float64),
                np.array(bonuses, dtype=np.float64),
            )

        return _run_matrix(names, pair_fn, bootstrap_iters, seed, len(positions),
                           paired=paired)


def collect_pair_deltas(
    builder_a: Callable[[], Agent], builder_b: Callable[[], Agent], positions: list,
    *, workers: int = 1, progress: Callable[[int], None] | None = None,
    max_chunk: int | None = None, lockstep: bool = False, pool=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Raw seat-swap A-minus-B deltas for ONE agent pair over `positions` —
    `(total_deltas, call_bonus_deltas)`, 2*len(positions) entries each, in Position
    order. These are exactly the per-Position observations `_bootstrap_ci` draws
    from, exposed so a sharded run can persist each slice's deltas and pool them
    into one exact bootstrap later (the resumable A/B path; the matrix writer only
    keeps aggregates). Builders (not instances) so each spawned worker rebuilds its
    own agents — torch models do not pickle/fork cleanly.

    `builder_a` / `builder_b` must be importable-by-qualname callables (e.g.
    module-level `partial`s), never closures or `__main__`-defined functions, or
    the spawn workers cannot unpickle them.

    `lockstep=True` plays each chunk's Positions concurrently with their network
    forwards batched (`tichu_eval.lockstep`) — same deltas, far fewer forwards.

    `pool` runs the chunks on an EXISTING spawn pool (e.g. the co-train rollout
    pool) instead of starting one: no process start-up, and on a GPU no second set
    of CUDA contexts. Its workers build the pair's agents on their first chunk of
    this call and drop them on the next call. `workers` still sets the chunk count."""
    if pool is not None:
        return _pair_deltas_on_pool(pool, builder_a, builder_b, positions, workers=workers,
                                    progress=progress, max_chunk=max_chunk, lockstep=lockstep)
    if workers <= 1:
        if lockstep:
            from tichu_eval.lockstep import play_positions_lockstep

            return play_positions_lockstep(builder_a(), builder_b(), positions,
                                           progress=progress)
        return _play_pair_full(builder_a(), builder_b(), positions, label="a vs b",
                               progress=progress)
    builder_a(); builder_b()  # fail-fast on the main process before the Pool
    builders = {"a": builder_a, "b": builder_b}
    # Lockstep wants big chunks (one per worker by default): its batch size is the
    # number of Positions in flight, and 64-Position slices would cap it there.
    bounds = _chunk_bounds(len(positions), workers,
                           max_chunk=(max_chunk or (None if lockstep else _PROGRESS_CHUNK)))
    ctx = mp.get_context("spawn")
    with _positions_file(positions) as positions_path, ctx.Pool(
            processes=workers, initializer=_worker_init,
            initargs=(builders, positions_path)) as pool:
        pending = [
            pool.apply_async(
                _worker_play_chunk, ("a", "b", s, e, lockstep),
                callback=(None if progress is None else (lambda _r, n=e - s: progress(n))),
            )
            for s, e in bounds
        ]
        totals: list[float] = []
        bonuses: list[float] = []
        for ar in pending:  # submission order == Position order
            ct, cb = ar.get()
            totals.extend(ct)
            bonuses.extend(cb)
    return np.array(totals, dtype=np.float64), np.array(bonuses, dtype=np.float64)


def _pair_deltas_on_pool(pool, builder_a, builder_b, positions, *, workers, progress,
                         max_chunk, lockstep) -> tuple[np.ndarray, np.ndarray]:
    """`collect_pair_deltas` on a caller-owned pool (see its `pool` argument)."""
    import uuid

    builder_a(); builder_b()  # fail-fast on the main process
    builders = {"a": builder_a, "b": builder_b}
    # Rollout-sized chunks even under lockstep: a shared (possibly GPU) worker already
    # holds the rollout nets, and a 400-deal lockstep batch's activations on top of
    # them overflowed a 12 GB card with 10 workers (measured 2026-12-10).
    bounds = _chunk_bounds(len(positions), max(1, workers),
                           max_chunk=(max_chunk or _PROGRESS_CHUNK))
    token = uuid.uuid4().hex
    with _positions_file(positions) as positions_path:
        pending = [
            pool.apply_async(
                _shared_pool_chunk, (token, positions_path, builders, s, e, lockstep),
                callback=(None if progress is None else (lambda _r, n=e - s: progress(n))),
            )
            for s, e in bounds
        ]
        totals: list[float] = []
        bonuses: list[float] = []
        for ar in pending:  # submission order == Position order
            ct, cb = ar.get()
            totals.extend(ct)
            bonuses.extend(cb)
    return np.array(totals, dtype=np.float64), np.array(bonuses, dtype=np.float64)


# Per-worker cache for `_shared_pool_chunk`: the agents and Positions of the CURRENT
# call (token) only, so a worker never plays a stale export from an earlier call.
_SHARED: dict = {"token": None, "agents": {}, "positions": []}


def _shared_pool_chunk(token: str, positions_path: str, builders: dict, start: int,
                       end: int, lockstep: bool) -> tuple[list[float], list[float]]:
    global _WORKER_AGENTS, _WORKER_POSITIONS
    if _SHARED["token"] != token:
        release_shared_agents()  # drop the previous call's agents first
        with open(positions_path, "rb") as fh:
            _SHARED["positions"] = pickle.load(fh)
        _SHARED["agents"] = {name: build() for name, build in builders.items()}
        _SHARED["token"] = token
    _WORKER_AGENTS, _WORKER_POSITIONS = _SHARED["agents"], _SHARED["positions"]
    return _worker_play_chunk("a", "b", start, end, lockstep)


def release_shared_agents() -> None:
    """Drop this worker's cached shared-pool agents and hand the GPU memory they and
    their batches reserved back to the driver. Called when a new pair arrives, and by
    the owner of the pool before its own work (the co-train rollout), so gate memory
    never sits on top of the rollout's."""
    global _WORKER_AGENTS, _WORKER_POSITIONS
    if not _SHARED["agents"] and _SHARED["token"] is None:
        return
    _SHARED.update(token=None, agents={}, positions=[])
    _WORKER_AGENTS, _WORKER_POSITIONS = {}, []
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    except Exception:  # pragma: no cover - torch always present in the real eval
        pass


def _chunk_bounds(
    n: int, workers: int, *, max_chunk: int | None = None
) -> list[tuple[int, int]]:
    """Split [0, n) into contiguous, near-equal, non-empty half-open ranges.
    Concatenating their results in order reproduces 0..n-1.

    Without `max_chunk` there are exactly min(workers, n) chunks (one per worker).
    With `max_chunk` set, the count is raised to whatever it takes to keep every
    chunk no larger than `max_chunk` — at least `workers` chunks (so all cores
    stay busy), at most `n` (no empty chunks). More, smaller chunks make the
    progress bar advance steadily through a pair rather than jumping at its end."""
    if n == 0:
        return []
    k = min(workers, n)
    if max_chunk is not None:
        k = min(n, max(k, -(-n // max_chunk)))  # ceil(n / max_chunk), >= workers
    base, extra = divmod(n, k)
    bounds: list[tuple[int, int]] = []
    start = 0
    for i in range(k):
        size = base + (1 if i < extra else 0)
        bounds.append((start, start + size))
        start += size
    return bounds


# --- Worker-process state (one set per spawned process) ----------------------
# Populated once by `_worker_init`; read by `_worker_play_chunk`. Module-level so
# both are importable under spawn, where the child re-imports this module.
_WORKER_AGENTS: dict[str, Agent] = {}
_WORKER_POSITIONS: list = []


@contextlib.contextmanager
def _positions_file(positions: list):
    """Pickle positions to a temp file for the pool's workers to load, and yield
    its path; removed when the pool is done.

    Spawn writes each worker's initargs into that worker's start pipe one worker
    at a time, and the write blocks until the child has booted and read it, so a
    Position list there serializes pool start-up: ~20 s for 4,096 gate deals on 10
    workers, every gate opponent. A path is a few bytes; workers read in parallel."""
    fd, path = tempfile.mkstemp(prefix="tichu_positions_", suffix=".pkl")
    try:
        with os.fdopen(fd, "wb") as fh:
            pickle.dump(positions, fh, protocol=pickle.HIGHEST_PROTOCOL)
        yield path
    finally:
        with contextlib.suppress(OSError):
            os.remove(path)


def _worker_init(agent_builders: dict[str, Callable[[], Agent]], positions_path: str) -> None:
    global _WORKER_AGENTS, _WORKER_POSITIONS
    # Pin torch (if present) to one thread per worker so W processes don't each
    # spin up W intra-op threads and oversubscribe the cores. Guarded: the
    # baseline agents have no torch dependency.
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:  # pragma: no cover - torch always present in the real eval
        pass
    _WORKER_AGENTS = {name: build() for name, build in agent_builders.items()}
    with open(positions_path, "rb") as fh:
        _WORKER_POSITIONS = pickle.load(fh)


def _worker_play_chunk(
    a_name: str, b_name: str, start: int, end: int, lockstep: bool = False,
) -> tuple[list[float], list[float]]:
    """Play one pair over the Position slice [start, end) using this worker's
    rebuilt agents and cached Pool. Returns (total deltas, call-bonus deltas) in
    Position order, two entries per Position (seat-swap)."""
    agent_a = _WORKER_AGENTS[a_name]
    agent_b = _WORKER_AGENTS[b_name]
    if lockstep:
        from tichu_eval.lockstep import play_positions_lockstep

        t, b = play_positions_lockstep(agent_a, agent_b, _WORKER_POSITIONS[start:end])
        return t.tolist(), b.tolist()
    totals: list[float] = []
    bonuses: list[float] = []
    for pos in _WORKER_POSITIONS[start:end]:
        t0, b0, t1, b1 = _play_one_position(agent_a, agent_b, pos)
        totals.extend((t0, t1))
        bonuses.extend((b0, b1))
    return totals, bonuses


def _run_matrix(names, pair_fn, bootstrap_iters: int, seed: int, n_units: int,
                paired: bool = False) -> MatrixResult:
    if len(names) < 2:
        raise ValueError(f"need at least 2 agents, got {len(names)}")
    rng = np.random.default_rng(seed)
    result = MatrixResult(rows=[])

    pairs = list(itertools.combinations(names, 2))
    for pair_i, (a, b) in enumerate(pairs, start=1):
        log.info(
            "pair %d/%d: %s vs %s -- %d positions x2 (seat-swap)",
            pair_i, len(pairs), a, b, n_units,
        )
        deltas, cb_deltas = pair_fn(a, b)
        mean_ab, lo, hi = _bootstrap_ci(deltas, bootstrap_iters, rng, paired=paired)
        n_obs = len(deltas)
        # Per-Round win-rate from the SAME deltas the mean uses (no extra RNG draw,
        # so serial/parallel and the existing mean-CIs are untouched). A wins when
        # its delta > 0; ties are an exact 50-50 split; B's win-rate is the rest.
        a_win = float((deltas > 0).mean()) if n_obs else 0.0
        tie = float((deltas == 0).mean()) if n_obs else 0.0
        b_win = float((deltas < 0).mean()) if n_obs else 0.0
        cb_mean = float(cb_deltas.mean()) if cb_deltas is not None and len(cb_deltas) else 0.0
        # Split the margin into its Call-bonus and card-play halves, each bootstrapped
        # on the same observations, so a pair that nets to ~0 from two large opposite
        # components is readable rather than invisible.
        if cb_deltas is not None and len(cb_deltas) == n_obs and n_obs:
            _, cb_lo, cb_hi = _bootstrap_ci(cb_deltas, bootstrap_iters, rng, paired=paired)
            play_deltas = deltas - cb_deltas
            pl_mean, pl_lo, pl_hi = _bootstrap_ci(
                play_deltas, bootstrap_iters, rng, paired=paired)
            result._call_bonus_ci[(a, b)] = (cb_lo, cb_hi)
            result._call_bonus_ci[(b, a)] = (-cb_hi, -cb_lo)
            result._play_mean[(a, b)] = pl_mean
            result._play_mean[(b, a)] = -pl_mean
            result._play_ci[(a, b)] = (pl_lo, pl_hi)
            result._play_ci[(b, a)] = (-pl_hi, -pl_lo)
        log.info(
            "  done: %s vs %s mean delta=%+.1f (call-bonus %+.1f, n=%d)",
            a, b, mean_ab, cb_mean, n_obs,
        )
        result._mean[(a, b)] = mean_ab
        result._mean[(b, a)] = -mean_ab
        result._ci[(a, b)] = (lo, hi)
        result._ci[(b, a)] = (-hi, -lo)
        result._n[(a, b)] = n_obs
        result._n[(b, a)] = n_obs
        result._win_rate[(a, b)] = a_win
        result._win_rate[(b, a)] = b_win
        result._tie_rate[(a, b)] = tie
        result._tie_rate[(b, a)] = tie
        if cb_deltas is not None:
            result._call_bonus_mean[(a, b)] = cb_mean
            result._call_bonus_mean[(b, a)] = -cb_mean
        result.rows.append({
            "agent_a": a, "agent_b": b,
            "mean": mean_ab, "ci_lower": lo, "ci_upper": hi, "n": n_obs,
            "win_rate": a_win, "tie_rate": tie,
            "call_bonus_mean": cb_mean,
        })
        result.rows.append({
            "agent_a": b, "agent_b": a,
            "mean": -mean_ab, "ci_lower": -hi, "ci_upper": -lo, "n": n_obs,
            "win_rate": b_win, "tie_rate": tie,
            "call_bonus_mean": -cb_mean,
        })

    for name in names:
        result._mean[(name, name)] = 0.0
        result._ci[(name, name)] = (0.0, 0.0)
        result._n[(name, name)] = 0
        result._call_bonus_mean[(name, name)] = 0.0
        # An agent vs itself ties every Round (identical deltas of 0).
        result._win_rate[(name, name)] = 0.0
        result._tie_rate[(name, name)] = 1.0
        result.rows.append({
            "agent_a": name, "agent_b": name,
            "mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "n": 0,
            "win_rate": 0.0, "tie_rate": 1.0,
            "call_bonus_mean": 0.0,
        })
    return result


def _play_pair(
    agent_a: Agent, agent_b: Agent, deals: list[GameState], *, label: str = "",
) -> np.ndarray:
    """Play every deal twice with seat-swap. Returns 2N score deltas A-minus-B.

    Emits ~10 evenly-spaced INFO progress ticks across the deal loop so a long
    run is observable (tournament mode has no other per-deal output).
    """
    n = len(deals)
    tick = max(1, n // 10)
    deltas: list[float] = []
    for i, deal in enumerate(deals, start=1):
        # Arrangement 1: A on team 0 (seats 0, 2), B on team 1 (seats 1, 3).
        s0, s1 = play_round((agent_a, agent_b, agent_a, agent_b), deal)
        deltas.append(float(s0 - s1))
        # Arrangement 2: rotated — A on team 1, B on team 0.
        s0, s1 = play_round((agent_b, agent_a, agent_b, agent_a), deal)
        deltas.append(float(s1 - s0))
        if i % tick == 0 or i == n:
            log.info("  [%s] %d/%d deals", label, i, n)
    return np.array(deltas, dtype=np.float64)


def _play_pair_full(
    agent_a: Agent, agent_b: Agent, positions: list, *, label: str = "",
    progress: Callable[[int], None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Full-strength seat-swap over the Pool. Returns (total deltas, call-bonus
    deltas), both A-minus-B, with 2N entries each. `progress`, if given, is called
    with 1 per completed Position so a caller can drive a bar (see
    `run_full_tournament`)."""
    n = len(positions)
    tick = max(1, n // 10)
    totals: list[float] = []
    bonuses: list[float] = []
    for i, pos in enumerate(positions, start=1):
        t0, b0, t1, b1 = _play_one_position(agent_a, agent_b, pos)
        totals.extend((t0, t1))
        bonuses.extend((b0, b1))
        if progress is not None:
            progress(1)
        if i % tick == 0 or i == n:
            log.debug("  [%s] %d/%d positions", label, i, n)
    return np.array(totals, dtype=np.float64), np.array(bonuses, dtype=np.float64)


def _play_one_position(agent_a: Agent, agent_b: Agent, pos) -> tuple[float, float, float, float]:
    """One Full-strength Starting Position played twice with seat-swap.

    Returns ``(total_1, bonus_1, total_2, bonus_2)`` — the A-minus-B total and
    Call-bonus deltas for arrangement 1 (A on team 0) and arrangement 2 (A on
    team 1). Pure given deterministic agents: the result depends only on `pos`
    and the agents, never on any previously played position. That purity is what
    lets the Pool replay arbitrary position chunks and still reproduce the serial
    matrix bit-for-bit (see `run_full_tournament(..., workers=...)`)."""
    # Arrangement 1: A on team 0 (seats 0, 2), B on team 1 (seats 1, 3).
    r1 = play_full_round((agent_a, agent_b, agent_a, agent_b), pos.state, pos.grand_prefixes)
    # Arrangement 2: rotated — A on team 1, B on team 0.
    r2 = play_full_round((agent_b, agent_a, agent_b, agent_a), pos.state, pos.grand_prefixes)
    return (
        float(r1.total[0] - r1.total[1]),
        float(r1.call_bonus[0] - r1.call_bonus[1]),
        float(r2.total[1] - r2.total[0]),
        float(r2.call_bonus[1] - r2.call_bonus[0]),
    )


def pair_cluster(deltas: np.ndarray) -> np.ndarray:
    """Collapse seat-swap deltas into one observation per Position.

    `_play_one_position` emits the two arrangements of a single deal ADJACENTLY
    (`totals.extend((t0, t1))`), and they are not independent: the deal's card luck
    enters them with opposite sign, so it cancels within the pair. Averaging the pair
    is the per-deal observation the experiment actually produces.

    Measured on the 40k wishfix-vs-cpfix3328 ship check: rho(t0, t1) = -0.42, and
    10.8% of deals cancel EXACTLY (both agents played the deal identically, so it
    carries zero information about which is better).
    """
    arr = np.asarray(deltas, dtype=float)
    if arr.size % 2:
        raise ValueError(
            f"paired CI needs an even number of seat-swap deltas, got {arr.size} — "
            "the two arrangements of a Position must both be present, adjacent")
    return arr.reshape(-1, 2).mean(axis=1)


def _bootstrap_ci(
    deltas: np.ndarray, iters: int, rng: np.random.Generator, *, paired: bool = False,
) -> tuple[float, float, float]:
    """95% bootstrap CI for the mean delta.

    `paired=True` resamples per-DEAL pair means rather than the 2N individual
    arrangements — the correct cluster for a seat-swapped design. The point estimate
    is unchanged; only the interval narrows (the flat resample double-counts card
    luck that structurally cancels, so it reports uncertainty the design already
    removed). Opt-in, because not every caller's deltas are seat-swap pairs: the
    SAMPLED promotion-gate stream records one margin per game with no pairing.
    """
    if paired:
        deltas = pair_cluster(deltas)
    if len(deltas) == 0:
        return (0.0, 0.0, 0.0)
    mean = float(deltas.mean())
    if iters <= 0:
        return (mean, mean, mean)
    idx = rng.integers(0, len(deltas), size=(iters, len(deltas)))
    boot_means = deltas[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 2.5))
    hi = float(np.percentile(boot_means, 97.5))
    return (mean, lo, hi)
