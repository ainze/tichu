"""Search labels: what Value Search thinks of each candidate, world by world.

For sampled non-forced Play Decisions of greedy self-play Rounds, every
candidate (the policy's own move plus its top alternatives) is played to the end
in the same Determinized Worlds, and the whole `values[candidate, world]` table
is kept. Disjoint blocks of those worlds are independent searches of the same
Decision, which answers two questions before anything is trained on search:

* does search pick the same move when the worlds are re-drawn, and
* what is a pick worth in worlds it was not chosen on.

Same candidates, sampler and play-out as `ValueSearchAgent(depth=None,
sampler="uniform")`. The play-outs of many Decisions run in lockstep, so their
network forwards are batched.
"""

from __future__ import annotations

import random
import threading
from typing import Callable

import numpy as np

from tichu_engine.legality import legal_actions_for
from tichu_eval.lockstep import LockstepBatcher, _patch, _unpatch
from tichu_eval.play_full import play_full_round
from tichu_training.search.belief_chooser import asked_tichu_from_public
from tichu_training.search.blunder_miner import candidate_alternatives
from tichu_training.search.determinize import sample_uniform_world
from tichu_training.search.full_state_value import (
    _phase,
    resume_round,
    round_totals,
    team_points,
)
from tichu_training.search.value_search import pick_action


def run_lockstep(agent, jobs: list[Callable], *, concurrency: int) -> list:
    """Run `jobs` in threads with `agent`'s network forwards batched; results in
    job order. The first error is re-raised."""
    results: list = [None] * len(jobs)
    errors: list[BaseException] = []
    batcher = LockstepBatcher()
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
    saved = _patch((agent,), batcher)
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
    return results


def emit_search_labels(agent, positions, *, seed: int, worlds: int, top_k: int = 2,
                       decisions: int = 6, concurrency: int = 128) -> list[dict]:
    """One item per searched Decision:

    `features`, `mask` the policy's own input; `cand` action-space indices,
    candidate 0 the policy's move, -1 padded to `top_k + 1`; `values[c, w]` the
    Round outcome in points for the decider's team, NaN padded; `phase`; and
    `deal`, the index into `positions`. Alternatives that share an action index
    with an earlier candidate are dropped: the policy cannot tell them apart.
    """
    from tichu_inference.ml_agent import _combination_to_action_index, _trunk_legal_mask

    def record(position):
        seen: list[tuple] = []
        play_full_round([agent] * 4, position.state, position.grand_prefixes,
                        state_observer=lambda s, g, a: seen.append((s, g, a)))
        return seen

    rounds = run_lockstep(agent, [lambda p=p: record(p) for p in positions],
                          concurrency=concurrency)
    items: list[dict] = []
    jobs: list[Callable] = []
    where: list[tuple[int, int, int]] = []
    for d, seen in enumerate(rounds):
        rng = random.Random(f"{seed}:{d}")
        open_turns = [i for i, (seat, gs, _a) in enumerate(seen)
                      if len(legal_actions_for(gs.private_view(seat))) > 1]
        for turn in sorted(rng.sample(open_turns, min(decisions, len(open_turns)))):
            seat, gs, chosen = seen[turn]
            view = gs.private_view(seat)
            actions, cand = [], []
            for action in [chosen, *candidate_alternatives(agent, view, chosen, top_k=top_k)]:
                idx = _combination_to_action_index(action)
                if idx is None or idx in cand:
                    if not actions:
                        break  # the policy's own move has no index of its own
                    continue
                actions.append(action)
                cand.append(idx)
            if len(cand) < 2:
                continue
            asked = asked_tichu_from_public(view.public)
            features, _skill = agent._inputs(view)
            item = {
                "features": features[0].numpy().astype(np.float16),
                "mask": _trunk_legal_mask(view, is_play_decision=True)[0].numpy() > 0,
                "cand": np.asarray(cand + [-1] * (top_k + 1 - len(cand)), dtype=np.int16),
                "values": np.full((top_k + 1, worlds), np.nan, dtype=np.float32),
                "phase": _phase(gs, seat),
                "deal": d,
            }
            for w in range(worlds):
                world = sample_uniform_world(view, rng)
                for c, action in enumerate(actions):
                    jobs.append(lambda world=world, action=action, asked=asked, seat=seat:
                                _outcome(agent, world, action, asked, seat))
                    where.append((len(items), c, w))
            items.append(item)
    for (i, c, w), points in zip(where, run_lockstep(agent, jobs, concurrency=concurrency)):
        items[i]["values"][c, w] = points
    return items


def _outcome(agent, world, action, asked, seat) -> float:
    state, done = resume_round([agent] * 4, world, forced_action=action, asked_tichu=asked)
    assert done
    return team_points(round_totals(state.public.scores, (0, 0)), seat)


def block_picks(values: np.ndarray, block: int, *, delta: float = 10.0,
                t: float = 2.5) -> np.ndarray:
    """`picks[decision, b]`: the candidate search plays on each disjoint block of
    `block` worlds, under the `ValueSearchAgent` override rule."""
    n_blocks = values.shape[2] // block
    picks = np.zeros((len(values), n_blocks), dtype=np.int64)
    for i, table in enumerate(values):
        valid = int((~np.isnan(table[:, 0])).sum())
        for b in range(n_blocks):
            picks[i, b] = pick_action(table[:valid, b * block:(b + 1) * block],
                                      delta_threshold=delta, t_threshold=t)
    return picks


def stability(values: np.ndarray, block: int, **rule) -> dict:
    """How repeatable search's picks are across re-drawn worlds.

    `override_rate`: share of searches that leave the policy's move.
    `repeat_rate`: given one block overrides, how often another block of the same
    Decision makes the same override. `gain_seen` / `gain_fresh`: points per
    override on the worlds that chose it / on the Decision's other worlds. The
    fresh number is unbiased for the sampler's worlds.
    """
    picks = block_picks(values, block, **rule)
    n, n_blocks = picks.shape
    if n_blocks < 2:
        raise ValueError("stability needs at least two blocks of worlds")
    adv = values - values[:, :1]
    seen, fresh, repeats, per_decision = [], [], [], np.zeros(n)
    for i, b in zip(*np.nonzero(picks)):
        c = picks[i, b]
        inside = np.zeros(values.shape[2], dtype=bool)
        inside[b * block:(b + 1) * block] = True
        seen.append(adv[i, c, inside].mean())
        fresh.append(adv[i, c, ~inside].mean())
        repeats.append((np.delete(picks[i], b) == c).mean())
        per_decision[i] += fresh[-1] / n_blocks
    mean = (lambda x: float(np.mean(x)) if x else float("nan"))
    return {
        "block": block, "decisions": n, "searches": int(picks.size), "overrides": len(seen),
        "override_rate": len(seen) / picks.size, "repeat_rate": mean(repeats),
        "gain_seen": mean(seen), "gain_fresh": mean(fresh),
        "gain_fresh_per_decision": float(per_decision.mean()),
        "per_decision": per_decision,
    }
