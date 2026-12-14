r"""Where does a fine-tuned policy's offline gain go? Plays out its changed moves.

On greedy self-play Rounds of --base, every non-forced on-turn Play Decision where
--tuned prefers another move is played to the end four ways, with the champion's own
move as the comparison: in the REAL hidden hands and in one uniform Determinized World.
`real` vs `uniform` separates sampler bias from everything else; `real` summed per Round
is what the changes are worth one at a time, to hold against the full A/B.
"""

import argparse
import json
import multiprocessing as mp
import random
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
for p in (_ROOT, _ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

_A = None


def _init(base, tuned):
    global _A
    import torch

    torch.set_num_threads(1)
    from tichu_training.ppo.pmcpa import build_export_agent

    _A = (build_export_agent(export_dir=base), build_export_agent(export_dir=tuned))


def _shard(task):
    seed, deals = task
    from tichu_engine.legality import Pass
    from tichu_engine.legality import legal_actions_for
    from tichu_eval.full_position_pool import generate_full_position_pool
    from tichu_eval.play_full import play_full_round
    from tichu_training.search.belief_chooser import asked_tichu_from_public
    from tichu_training.search.determinize import sample_uniform_world
    from tichu_training.search.full_state_value import _phase
    from tichu_training.search.search_labels import _outcome, run_lockstep

    base, tuned = _A

    def record(pos):
        seen = []
        play_full_round([base] * 4, pos.state, pos.grand_prefixes,
                        state_observer=lambda s, g, a: seen.append((s, g, a)))
        return seen

    rounds = run_lockstep((base,), [lambda p=p: record(p)
                                 for p in generate_full_position_pool(seed, deals)], concurrency=64)
    rows, jobs, n_open = [], [], 0
    for d, seen in enumerate(rounds):
        rng = random.Random(f"flip:{seed + d}")
        for seat, gs, chosen in seen:
            view = gs.private_view(seat)
            if len(legal_actions_for(view)) < 2:
                continue
            n_open += 1
            other = tuned.act(view)
            if other == chosen:
                continue
            asked = asked_tichu_from_public(view.public)
            callers = set(view.public.tichu_callers) | set(view.public.grand_tichu_callers)
            live = 1 if seat in callers else 2 if (seat + 2) % 4 in callers else 3 if callers else 0
            kind = (1 if isinstance(chosen, Pass) else 2 if isinstance(other, Pass) else 0)
            rows.append((seed + d, _phase(gs, seat), live, kind))
            for world in (gs, sample_uniform_world(view, rng)):
                for act in (chosen, other):
                    jobs.append(lambda w=world, a=act, k=asked, s=seat: _outcome(base, w, a, k, s))
    v = np.asarray(run_lockstep((base,), jobs, concurrency=64)).reshape(-1, 4)
    return np.asarray(rows), np.stack([v[:, 1] - v[:, 0], v[:, 3] - v[:, 2]], 1), n_open


def clustered(x, deal):
    _, inv = np.unique(deal, return_inverse=True)
    return float(x.mean()), float(1.96 * np.sqrt((np.bincount(inv, x - x.mean()) ** 2).sum()) / len(x))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True)
    ap.add_argument("--tuned", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--deals", type=int, default=4000)
    ap.add_argument("--deals-per-shard", type=int, default=40)
    ap.add_argument("--seed-base", type=int, default=50_000_000)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    n = a.deals_per_shard
    tasks = [(a.seed_base + i * n, n) for i in range(a.deals // n)]
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a.base, a.tuned),
                                      maxtasksperchild=4) as pool:
        parts = list(pool.imap_unordered(_shard, tasks))
    rows = np.concatenate([p[0] for p in parts])
    gain = np.concatenate([p[1] for p in parts])
    n_open, deals = sum(p[2] for p in parts), len(tasks) * n
    np.savez(Path(a.out).with_suffix(".npz"), rows=rows, gain=gain)
    res = {"deals": deals, "decisions": n_open, "flips": len(rows), "flip_rate": len(rows) / n_open,
           "flips_per_team_round": len(rows) / deals / 2}

    def cell(m):
        out = {"n": int(m.sum())}
        for j, w in enumerate(("real", "uniform")):
            out[w] = [round(x, 2) for x in clustered(gain[m, j], rows[m, 0])]
        out["real_minus_uniform"] = [round(x, 2) for x in
                                     clustered(gain[m, 0] - gain[m, 1], rows[m, 0])]
        return out

    res["all"] = cell(np.ones(len(rows), bool))
    res["real_sum_per_team_round"] = res["all"]["real"][0] * res["flips_per_team_round"]
    for k, names, col in (("phase", ("open", "mid", "late"), 1),
                          ("live_call", ("none", "self", "partner", "opponent_only"), 2),
                          ("kind", ("card_to_card", "pass_to_card", "card_to_pass"), 3)):
        res[k] = {nm: cell(rows[:, col] == i) for i, nm in enumerate(names) if (rows[:, col] == i).sum() > 1}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
