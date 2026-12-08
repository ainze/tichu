"""Train/serve parity check (review note 2026-12-05, Step 2). See `tichu_eval.parity`.

Two modes:

  # Co-train rollout vs a shadow engine and vs serving, over many rounds
  # (tiny random nets: the check is about inputs, not play strength).
  py -3.15 scripts/check_parity.py --rounds 200

  # Wire bodies a client sent: a live decision tape (`replay:` lines) or JSONL
  # of /act or /call request bodies.
  py -3.15 scripts/check_parity.py --wire data/live_tape.txt

Exit code 1 on any mismatch or finding.
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import torch


def _policy(seed: int):
    from tichu_training.awr.value_baseline import ValueBaseline
    from tichu_training.bc.call_model import GrandTichuCallNetwork, TichuCallNetwork
    from tichu_training.bc.heads import BCModel
    from tichu_training.bc.schupfen_model import SchupfenNetwork
    from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM as d
    from tichu_training.perfect_info import PERFECT_INFO_DIM
    from tichu_training.ppo.cotrain import BatchedCoTrainPolicy

    torch.manual_seed(seed)
    return BatchedCoTrainPolicy(
        BCModel(d, skill_dim=8, trunk_hidden=32, trunk_depth=1, trunk_out_dim=16,
                head_hidden=16, use_legal_mask=True),
        SchupfenNetwork(d, skill_dim=8, hidden=16),
        TichuCallNetwork(d, skill_dim=8, hidden=16),
        GrandTichuCallNetwork(d, skill_dim=8, hidden=16),
        ValueBaseline(PERFECT_INFO_DIM, hidden=16),
        skill_decile=9, perfect_info=True,
        generator=torch.Generator().manual_seed(seed + 1),
        train_wish=True, train_dragon=True,
    )


def _rollout(args) -> bool:
    from tichu_eval.full_position_pool import generate_full_position_pool
    from tichu_eval.parity import ParityReport, run_rollout_parity, with_start_scores

    total = ParityReport()
    for i in range(args.rounds):
        pos = with_start_scores(
            generate_full_position_pool(seed=args.seed + i, n=1), tuple(args.start_scores))
        total.extend(run_rollout_parity(pos, _policy(args.seed + i)))
        if (i + 1) % 25 == 0:
            print(f"{i + 1} rounds: {len(total.mismatches)} mismatches", flush=True)
    print(total.summary())
    return total.ok


def _wire_bodies(path: Path):
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("replay: "):
            line = line[len("replay: "):]
        if line.startswith("{"):
            yield json.loads(line)


def _wire(args) -> bool:
    from tichu_eval.parity import check_wire_body

    n, flagged, kinds = 0, 0, Counter()
    for body in _wire_bodies(Path(args.wire)):
        n += 1
        findings = check_wire_body(body, strict=not args.lenient)
        flagged += bool(findings)
        for f in findings:
            kinds[re.sub(r"\d+", "N", f)[:110]] += 1
    print(f"{n} bodies, {flagged} with findings")
    for k, c in kinds.most_common():
        print(f"  {c:5d}  {k}")
    return flagged == 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rounds", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start-scores", type=int, nargs=2, default=(350, 520))
    ap.add_argument("--wire", help="tape or JSONL of request bodies")
    ap.add_argument("--lenient", action="store_true", help="wire: skip the strict decode")
    args = ap.parse_args()
    if not args.rounds and not args.wire:
        ap.error("give --rounds and/or --wire")
    ok = True
    if args.rounds:
        ok &= _rollout(args)
    if args.wire:
        ok &= _wire(args)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
