"""Paired, seat-swapped tournament between two exports of different featurizer
versions (for example a v8 export against a v7 one through the frozen v7
featurizer).

    python scripts/run_featurizer_ab.py \
        --a-export C:\\...\\export\\bc_full_corpus_v8_memmap --a-version v8 --a-name bc_v8 \
        --b-export C:\\...\\export\\bc_v7_warmstart_cotrain_v7_gated --b-version v7 --b-name bc_v7 \
        --pool C:\\...\\data\\full_position_pool_s0_n20000.parquet \
        --policy-only --n-deals 20000 --workers 12

`--policy-only` loads only `policy.pt` on BOTH sides: the Schupfen falls back to
the rule agent and nobody calls Tichu or Grand Tichu. Use it while one side has
no schupfen/call nets, so the comparison is play, wish and Dragon give only.

Positive mean = A out-scores B per round.
"""

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import tichu_inference.ml_agent  # noqa: F401  (registers the `ml` agent, also in workers)
from tichu_eval.full_position_pool import load_full_position_pool
from tichu_eval.tournament import run_full_tournament
from tichu_training.cli.cross_version_tournament import build_versioned_ml_agent


def _paths(export_dir: str, policy_only: bool) -> dict:
    d = Path(export_dir)
    paths = {"checkpoint_path": str(d / "policy.pt")}
    if not policy_only:
        paths.update(
            schupfen_path=str(d / "schupfen.pt"),
            tichu_call_path=str(d / "tichu_call.pt"),
            grand_call_path=str(d / "grand_tichu_call.pt"),
        )
    return paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for side in ("a", "b"):
        ap.add_argument(f"--{side}-export", required=True)
        ap.add_argument(f"--{side}-version", required=True)
        ap.add_argument(f"--{side}-name", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--policy-only", action="store_true")
    ap.add_argument("--n-deals", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skill-decile", type=int, default=9)
    ap.add_argument("--bootstrap-iters", type=int, default=2000)
    ap.add_argument("--out", default=None, help="optional JSON path for the result.")
    args = ap.parse_args(argv)

    a, b = args.a_name, args.b_name
    builders = {
        a: partial(build_versioned_ml_agent, args.a_version, skill_decile=args.skill_decile,
                   **_paths(args.a_export, args.policy_only)),
        b: partial(build_versioned_ml_agent, args.b_version, skill_decile=args.skill_decile,
                   **_paths(args.b_export, args.policy_only)),
    }
    positions = load_full_position_pool(Path(args.pool))[: args.n_deals]
    print(f"{a} ({args.a_version}) vs {b} ({args.b_version}): {len(positions)} deals, "
          f"{args.workers} workers, policy_only={args.policy_only}", flush=True)

    r = run_full_tournament(builders, positions, bootstrap_iters=args.bootstrap_iters,
                            seed=args.seed, workers=args.workers, progress=None)
    out = {
        "a": a, "b": b, "n": int(r.n(a, b)), "policy_only": args.policy_only,
        "mean": float(r.mean(a, b)), "ci": [float(x) for x in r.ci(a, b)],
        "play_mean": float(r.play_mean(a, b)), "play_ci": [float(x) for x in r.play_ci(a, b)],
        "call_bonus_ci": [float(x) for x in r.call_bonus_ci(a, b)],
        "win_rate": float(r.win_rate(a, b)), "tie_rate": float(r.tie_rate(a, b)),
    }
    print(json.dumps(out, indent=2), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
