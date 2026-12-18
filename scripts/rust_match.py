"""Play two exported bots against each other in the Rust engine, seat-swapped.

    python scripts/rust_match.py data/export/A data/export/B --deals 20000

Each export directory holds `policy.pt`, `schupfen.pt`, `tichu_call.pt` and
`grand_tichu_call.pt` (`tichu_training.cli.export_model`). Every deal is played
twice, once with A on each team; the printed mean is A minus B in points per
Round, with a 95% bootstrap interval over deals (`tichu_eval.pairing`) and the
part of it that comes from Tichu and Grand Tichu calls.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from tichu_eval.full_position_pool import generate_full_position_pool
from tichu_eval.pairing import bootstrap_ci
from tichu_eval.rust_match import load_match_nets, play_positions_rust

_FILES = {"checkpoint_path": "policy.pt", "schupfen_path": "schupfen.pt",
          "tichu_call_path": "tichu_call.pt", "grand_call_path": "grand_tichu_call.pt"}


def _nets(directory: str, device: str):
    return load_match_nets(**{k: f"{directory}/{v}" for k, v in _FILES.items()}, device=device)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--deals", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=20261216, help="Pool seed of the first deal")
    ap.add_argument("--skill-decile", type=int, default=9)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--boot", type=int, default=10_000)
    args = ap.parse_args(argv)

    start = time.time()
    positions = generate_full_position_pool(seed=args.seed, n=args.deals)
    totals, bonus = play_positions_rust(_nets(args.a, args.device), _nets(args.b, args.device),
                                        positions, skill_decile=args.skill_decile)
    rng = np.random.default_rng(0)
    mean, lo, hi = bootstrap_ci(totals, args.boot, rng, paired=True)
    call, call_lo, call_hi = bootstrap_ci(bonus, args.boot, rng, paired=True)
    print(json.dumps({
        "a": args.a, "b": args.b, "deals": args.deals, "seed": args.seed,
        "a_minus_b": round(mean, 3), "ci": [round(lo, 3), round(hi, 3)],
        "from_calls": round(call, 3), "from_calls_ci": [round(call_lo, 3), round(call_hi, 3)],
        "seconds": round(time.time() - start, 1),
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
