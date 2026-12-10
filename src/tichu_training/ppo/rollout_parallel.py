"""Process-parallel rollout for full-stack co-training (ADR-0034, lever #1).

Profiling showed an iteration is dominated by the per-game rules-engine Python
(legal-action enumeration, card hashing) — GIL-held, so threads can't parallelize
it. The M self-play games are independent, so we fan them out across worker
PROCESSES: each worker holds the net skeletons (built once in the pool initializer),
loads the current weights from a small file each iteration, rolls out its chunk via
the unchanged single-process `collect_rollout`, and returns whole trajectories
(coarse IPC — not the per-decision IPC that hurt AWR). The pool is persistent across
iterations (spawn startup is paid once). Opt-in via `rollout_workers`; workers=1
keeps the validated single-process path.
"""

import multiprocessing as mp

from typing import NamedTuple

import torch

# Per-worker state: the net skeletons built once by the initializer and reused
# (load_state_dict in place) on every task — avoids rebuilding nets per iteration.
_WORKER: dict = {}


def save_rollout_weights(path: str, models: dict, critic) -> None:
    """Write the current learner weights (four nets + shared critic) the workers
    load each iteration. Small (tens of MB), overwritten per iteration, read by all
    workers (OS file cache), so no large tensors cross the pool boundary.

    The file is stamped with this run's featurizer version (ADR-0046 point 9):
    the same format is every league / gate opponent file, and those are checked
    against the run's version at load (`opponent_files.load_opponent_weights`)."""
    from tichu_training.featurizer import FEATURIZER_VERSION
    from tichu_training.ppo.opponent_files import STAMP_KEY

    torch.save(
        {"models": {k: m.state_dict() for k, m in models.items()},
         "critic": critic.state_dict(),
         STAMP_KEY: FEATURIZER_VERSION},
        path,
    )


def _init_worker(arch_cfg: dict, critic_hidden: int, critic_depth: int, perfect_info: bool,
                 device: str = "cpu") -> None:
    from tichu_training.awr.value_baseline import ValueBaseline
    from tichu_training.cli.train_cotrain import _build_models
    from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM
    from tichu_training.perfect_info import PERFECT_INFO_DIM

    # Each worker is single-threaded; parallelism is across processes, so per-worker
    # BLAS threads would oversubscribe (W workers x N threads). One thread each.
    torch.set_num_threads(1)
    critic_dim = PERFECT_INFO_DIM if perfect_info else FEATURIZER_OUTPUT_DIM
    # `device` != "cpu" (rollout_device): the nets live on the GPU, shared by all
    # workers, and the policy calls them through `OnDevice` (CPU tensors in and out),
    # so the game loop is unchanged. load_state_dict copies the CPU weights file in.
    _WORKER.update(
        arch_cfg=arch_cfg,
        models={k: m.to(device) for k, m in _build_models(arch_cfg).items()},
        critic=ValueBaseline(critic_dim, hidden=int(critic_hidden),
                             depth=int(critic_depth)).to(device),
        perfect_info=bool(perfect_info),
        device=str(device),
        opp_models=None,  # built lazily on the first league task
    )


def _policy_nets(models: dict, critic):
    """The nets as the rollout policy should call them: wrapped by `OnDevice` when the
    worker runs on a GPU, else the modules themselves."""
    device = _WORKER.get("device", "cpu")
    if device == "cpu":
        return models, critic
    from tichu_training.ppo.on_device import OnDevice

    return {k: OnDevice(m, device) for k, m in models.items()}, OnDevice(critic, device)


def _opponent_models():
    """Lazily build (once per worker) a second net set for a league opponent, so the
    learner and the frozen opponent can hold different weights simultaneously."""
    from tichu_training.cli.train_cotrain import _build_models
    if _WORKER.get("opp_models") is None:
        _WORKER["opp_models"] = {k: m.to(_WORKER.get("device", "cpu"))
                                 for k, m in _build_models(_WORKER["arch_cfg"]).items()}
    return _WORKER["opp_models"]


def _league_opponent(opp_weights_path: str, *, skill_decile, seed: int, train_wish: bool,
                     train_dragon: bool = False):
    """Build the frozen league opponent for one task: a separate net set loaded from
    `opp_weights_path`. Its critic is unused (opponent choices aren't recorded), so
    reuse the learner's. When the run co-trains the wish, the opponent wishes via its
    own head too — its snapshot's full policy, matching how the eval master plays."""
    from tichu_training.ppo.cotrain import BatchedCoTrainPolicy
    from tichu_training.ppo.opponent_files import load_opponent_weights

    opp = _opponent_models()
    # The batched policy featurizes with the live featurizer, so only a file of
    # this run's version may play here (ADR-0046 point 9: pre-v8 is gate-only).
    opp_state = load_opponent_weights(opp_weights_path)
    for key, module in opp.items():
        module.load_state_dict(opp_state["models"][key])
    opp, critic = _policy_nets(opp, _WORKER["critic"])
    return BatchedCoTrainPolicy(
        opp["play"], opp["schupfen"], opp["tichu"], opp["grand"], critic,
        skill_decile=skill_decile, perfect_info=_WORKER["perfect_info"],
        generator=torch.Generator().manual_seed(int(seed) + 7919),
        train_wish=bool(train_wish), train_dragon=bool(train_dragon),
    )


def _vine_chunk(task):
    """Collect vine play-head rows for a chunk of dedicated vine games (ADR-0035).
    Loads the live weights like `_rollout_chunk`, then runs the deterministic
    branch-and-compare collection on this worker's positions. With a Reference
    Field path (ADR-0040) the frozen reference nets load into the worker's
    second skeleton set (the league-opponent mechanism) and play every branch
    continuation."""
    from tichu_training.ppo.vine import collect_vine_rows

    (positions, weights_path, decisions_per_game, branches, skill_decile, seed,
     emit_branches, min_abs_advantage, ref_weights_path, stratify) = task
    if _WORKER.get("device", "cpu") != "cpu":
        raise ValueError("vine collection runs on CPU nets; set rollout_device: cpu")
    state = torch.load(weights_path, map_location="cpu", weights_only=False)
    models = _WORKER["models"]
    for key, module in models.items():
        module.load_state_dict(state["models"][key])
    reference_models = None
    if ref_weights_path is not None:
        ref_state = torch.load(ref_weights_path, map_location="cpu", weights_only=False)
        reference_models = _opponent_models()
        for key, module in reference_models.items():
            module.load_state_dict(ref_state["models"][key])
    return collect_vine_rows(
        models, positions, decisions_per_game=decisions_per_game,
        branches=branches, skill_decile=skill_decile, seed=seed,
        emit_branches=emit_branches, min_abs_advantage=min_abs_advantage,
        reference_models=reference_models, stratify=stratify,
    )


class RolloutTask(NamedTuple):
    """One worker's slice of an iteration. Named (not positional) so adding a
    field can never silently mis-bind an existing one across the spawn boundary
    — the pool ships this verbatim to `_rollout_chunk`."""

    positions: list
    weights_path: str
    opp_weights_path: str | None
    learner_team: int
    skill_decile: int
    seed: int
    train_wish: bool
    skip_forced_play: bool = True
    train_dragon: bool = False


def _rollout_chunk(task: "RolloutTask"):
    from tichu_training.ppo.cotrain import BatchedCoTrainPolicy
    from tichu_training.ppo.rollout import collect_rollout

    (positions, weights_path, opp_weights_path, learner_team, skill_decile, seed,
     train_wish, skip_forced_play, train_dragon) = task
    # A greedy gate may have played on this worker since the last rollout
    # (greedy_shared_pool): free its agents and their GPU reserve first.
    from tichu_eval.tournament import release_shared_agents
    release_shared_agents()
    state = torch.load(weights_path, map_location="cpu", weights_only=False)
    models, critic = _WORKER["models"], _WORKER["critic"]
    for key, module in models.items():
        module.load_state_dict(state["models"][key])
    critic.load_state_dict(state["critic"])
    models, critic = _policy_nets(models, critic)

    gen = torch.Generator().manual_seed(int(seed))
    learner = BatchedCoTrainPolicy(
        models["play"], models["schupfen"], models["tichu"], models["grand"], critic,
        skill_decile=skill_decile, perfect_info=_WORKER["perfect_info"], generator=gen,
        train_wish=bool(train_wish), train_dragon=bool(train_dragon),
    )
    if opp_weights_path is None:
        opponent = learner  # pure self-play: opponents share the learner's weights
    else:
        opponent = _league_opponent(
            opp_weights_path, skill_decile=skill_decile, seed=int(seed),
            train_wish=bool(train_wish), train_dragon=bool(train_dragon),
        )
    return trajectories_to_numpy(collect_rollout(
        positions, learner, opponent_policy=opponent, learner_team=learner_team,
        skip_forced_play=bool(skip_forced_play),
    ))


_STEP_TENSOR_FIELDS = ("features", "legal_mask", "critic_features")


def _convert(value, fn, kind):
    if isinstance(value, kind):
        return fn(value)
    if isinstance(value, (tuple, list)) and any(isinstance(v, kind) for v in value):
        return type(value)(_convert(v, fn, kind) for v in value)
    return value


def _map_step_tensors(trajectories: list, fn, kind) -> list:
    for traj in trajectories:
        traj.steps = [
            step._replace(**{f: _convert(getattr(step, f), fn, kind) for f in _STEP_TENSOR_FIELDS})
            for step in traj.steps
        ]
    return trajectories


def trajectories_to_numpy(trajectories: list) -> list:
    """Worker side: turn each step's tensors into numpy copies before they cross the
    process boundary.

    Torch registers a shared-memory reducer for tensors, so a returned tensor is
    copied into a fresh shared-memory segment per storage and re-mapped by the
    trainer. With tens of thousands of small per-step tensors that handshake is
    most of the rollout's transfer cost; numpy arrays go through the result pipe by
    value instead (~9 KB a step). `trajectories_from_numpy` undoes it, exactly."""
    return _map_step_tensors(trajectories, lambda t: t.detach().numpy().copy(), torch.Tensor)


def trajectories_from_numpy(trajectories: list) -> list:
    """Trainer side: numpy arrays back to (zero-copy) tensors; values and dtypes unchanged."""
    import numpy as np

    return _map_step_tensors(trajectories, torch.from_numpy, np.ndarray)


class ParallelRollout:
    """Persistent spawn pool that rolls out chunks of the M games across processes.

    Build once (before the iteration loop); call `collect` each iteration with the
    path to the freshly-saved weights. `close` at the end."""

    def __init__(self, arch_cfg: dict, *, critic_hidden: int, critic_depth: int = 1,
                 skill_decile: int, perfect_info: bool, workers: int,
                 train_wish: bool = False, skip_forced_play: bool = True,
                 train_dragon: bool = False, device: str = "cpu") -> None:
        ctx = mp.get_context("spawn")
        self._pool = ctx.Pool(
            int(workers), initializer=_init_worker,
            initargs=(arch_cfg, int(critic_hidden), int(critic_depth), bool(perfect_info),
                      str(device)),
        )
        self._workers = int(workers)
        self._skill_decile = int(skill_decile)
        self._train_wish = bool(train_wish)
        self._train_dragon = bool(train_dragon)
        self._skip_forced_play = bool(skip_forced_play)

    @property
    def pool(self):
        """The worker pool itself, for other work between rollouts (the greedy gate's
        tournaments via `collect_pair_deltas(pool=...)`): no second set of processes,
        and on a GPU no second set of CUDA contexts."""
        return self._pool

    def collect(self, positions, weights_path: str, *, learner_team: int, base_seed: int,
                opp_weights_path: str | None = None):
        """Split the positions across workers (round-robin for balance), roll each
        chunk out, and concatenate the trajectories. Each chunk gets its own RNG seed
        so the workers don't sample identically (statistically equivalent to serial,
        not bit-identical). `opp_weights_path` (a league member) makes the opponent
        seats play those frozen weights; `None` is pure self-play."""
        positions = list(positions)
        w = max(1, min(self._workers, len(positions)))
        chunks = [positions[i::w] for i in range(w)]
        tasks = [
            RolloutTask(
                positions=chunk, weights_path=weights_path,
                opp_weights_path=opp_weights_path, learner_team=learner_team,
                skill_decile=self._skill_decile, seed=base_seed + i,
                train_wish=self._train_wish, skip_forced_play=self._skip_forced_play,
                train_dragon=self._train_dragon,
            )
            for i, chunk in enumerate(chunks) if chunk
        ]
        results = self._pool.map(_rollout_chunk, tasks)
        return trajectories_from_numpy([traj for chunk_trajs in results for traj in chunk_trajs])

    def collect_vine(self, positions, weights_path: str, *, decisions_per_game: int,
                     branches: int, base_seed: int, emit_branches: bool = False,
                     min_abs_advantage: float = 0.0,
                     ref_weights_path: str | None = None,
                     stratify: bool = False) -> list[dict]:
        """Vine play-head rows (ADR-0035) for dedicated vine games, fanned across
        the same worker pool. Deterministic per (positions, weights, base_seed).
        `ref_weights_path` (ADR-0040) is the Reference Field weights file — the
        gate's champion — whose nets play every branch continuation."""
        positions = list(positions)
        w = max(1, min(self._workers, len(positions)))
        chunks = [positions[i::w] for i in range(w)]
        tasks = [
            (chunk, weights_path, int(decisions_per_game), int(branches),
             self._skill_decile, base_seed + i, bool(emit_branches),
             float(min_abs_advantage), ref_weights_path, bool(stratify))
            for i, chunk in enumerate(chunks) if chunk
        ]
        results = self._pool.map(_vine_chunk, tasks)
        return [row for chunk_rows in results for row in chunk_rows]

    def close(self) -> None:
        self._pool.close()
        self._pool.join()
