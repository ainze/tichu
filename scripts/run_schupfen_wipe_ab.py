"""Size the pre-82793b8 Tichu-call schupfen wipe (review note 2026-12-05, S1).

Paired, seat-swapped tournament of ONE export against itself. Side `fixed` sees
the state as serving does; side `wiped` sees what every co-train / gate / A/B
decision saw before 82793b8: once any seat has called (small) Tichu, its
`schupfen_received` and `schupfen_given` are all None. Grand calls never wiped
(they were injected before the exchange).

    python scripts/run_schupfen_wipe_ab.py \
        --export C:\\...\\export\\cotrain_v8_reanchor_all_iter12160 --version v8 \
        --pool C:\\...\\pool_heldout_20000.parquet --n-deals 20000 --workers 10 \
        --out C:\\...\\result.json

Positive mean = the fixed (serving-like) view out-scores the wiped one: the
strength the champion loses at serve time from never having seen post-call
schupfen features is NOT measured here (that needs retraining); this measures
how much the champion's decisions depend on those features after a call.
"""

import argparse
import json
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path

import tichu_inference.ml_agent  # noqa: F401  (registers the `ml` agent, also in workers)
from tichu_eval.full_position_pool import load_full_position_pool
from tichu_eval.tournament import run_full_tournament
from tichu_ml.agent import Agent
from tichu_training.cli.cross_version_tournament import build_versioned_ml_agent

_NONE3 = (None, None, None)


def wiped_view(private_state):
    """The PrivateState the old call injection produced after a Tichu call."""
    if not private_state.public.tichu_callers:
        return private_state
    return replace(private_state, schupfen_received=_NONE3, schupfen_given=_NONE3)


class WipeAfterTichu(Agent):
    """Wraps an agent so it decides on the pre-fix wiped view."""

    def __init__(self, inner) -> None:
        self._inner = inner

    def act(self, private_state):
        return self._inner.act(wiped_view(private_state))

    def should_call(self, private_state, kind: str) -> bool:
        return bool(self._inner.should_call(wiped_view(private_state), kind))


def build_wiped_agent(version: str, **kwargs):
    """Top-level (spawn-safe) builder for the wiped side."""
    return WipeAfterTichu(build_versioned_ml_agent(version, **kwargs))


def _paths(export_dir: str) -> dict:
    d = Path(export_dir)
    return {
        "checkpoint_path": str(d / "policy.pt"),
        "schupfen_path": str(d / "schupfen.pt"),
        "tichu_call_path": str(d / "tichu_call.pt"),
        "grand_call_path": str(d / "grand_tichu_call.pt"),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--export", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--n-deals", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skill-decile", type=int, default=9)
    ap.add_argument("--bootstrap-iters", type=int, default=2000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    kw = dict(skill_decile=args.skill_decile, **_paths(args.export))
    builders = {
        "fixed": partial(build_versioned_ml_agent, args.version, **kw),
        "wiped": partial(build_wiped_agent, args.version, **kw),
    }
    positions = load_full_position_pool(Path(args.pool))[: args.n_deals]
    print(f"fixed vs wiped ({args.export}): {len(positions)} deals, "
          f"{args.workers} workers", flush=True)
    r = run_full_tournament(builders, positions, bootstrap_iters=args.bootstrap_iters,
                            seed=args.seed, workers=args.workers, progress=None)
    out = {
        "a": "fixed", "b": "wiped", "export": args.export, "n": int(r.n("fixed", "wiped")),
        "mean": float(r.mean("fixed", "wiped")), "ci": [float(x) for x in r.ci("fixed", "wiped")],
        "play_mean": float(r.play_mean("fixed", "wiped")),
        "play_ci": [float(x) for x in r.play_ci("fixed", "wiped")],
        "call_bonus_ci": [float(x) for x in r.call_bonus_ci("fixed", "wiped")],
        "win_rate": float(r.win_rate("fixed", "wiped")),
        "tie_rate": float(r.tie_rate("fixed", "wiped")),
    }
    print(json.dumps(out, indent=2), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
