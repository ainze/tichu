"""Size the Bomb Window trunk-mask skew (review note 2026-12-05, S2).

Before the S2 fix the co-train rollout fed the trunk {bombs + Pass} at a Bomb
Window; BC, the gate (MLAgent) and serving feed {bombs}. Play full rounds with four copies of an
export (served mask), and at every Bomb Window decision re-run the same seat with
the Pass bit added to the trunk mask. Report how often the bomb-or-Pass decision
flips and how far P(Pass) moves.

    python scripts/probe_window_pass_bit.py --export C:\\...\\cotrain_v8_reanchor_all_iter12160 \
        --version v8 --pool C:\\...\\pool_heldout_20000.parquet --n-deals 1500
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

import tichu_inference.ml_agent as ml
from tichu_engine.legality import Pass
from tichu_eval.full_position_pool import load_full_position_pool
from tichu_eval.play_full import play_full_round
from tichu_training.action_space import play_intent_index
from tichu_training.cli.cross_version_tournament import build_versioned_ml_agent

_PASS_IDX = play_intent_index(Pass())
_served_mask = ml._trunk_legal_mask


def _mask_with_pass(private_state, *, is_play_decision):
    m = _served_mask(private_state, is_play_decision=is_play_decision)
    if is_play_decision:
        m = m.clone()
        m[0, _PASS_IDX] = 1.0
    return m


def _p_pass(agent, ps):
    agent._forward_memo = None
    scores = agent.play_action_scores(ps)
    return sum(p for a, p in scores if isinstance(a, Pass))


class Probe:
    def __init__(self, agent, rows):
        self.agent, self.rows = agent, rows

    def act(self, ps):
        pub = ps.public
        if pub.pending_decision is None and ps.player != pub.current_player:
            p_served = _p_pass(self.agent, ps)
            ml._trunk_legal_mask = _mask_with_pass
            try:
                p_train = _p_pass(self.agent, ps)
            finally:
                ml._trunk_legal_mask = _served_mask
                self.agent._forward_memo = None
            self.rows.append((p_served, p_train))
        return self.agent.act(ps)

    def should_call(self, ps, kind):
        return self.agent.should_call(ps, kind)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--n-deals", type=int, default=1500)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    d = Path(args.export)
    agent = build_versioned_ml_agent(
        args.version, skill_decile=9, checkpoint_path=str(d / "policy.pt"),
        schupfen_path=str(d / "schupfen.pt"), tichu_call_path=str(d / "tichu_call.pt"),
        grand_call_path=str(d / "grand_tichu_call.pt"))
    rows: list = []
    probe = Probe(agent, rows)
    torch.set_grad_enabled(False)
    for pos in load_full_position_pool(Path(args.pool))[: args.n_deals]:
        play_full_round((probe,) * 4, pos.state, pos.grand_prefixes)
    a = np.array(rows) if rows else np.zeros((0, 2))
    served_bomb = a[:, 0] < 0.5
    train_bomb = a[:, 1] < 0.5
    out = {
        "export": args.export, "deals": args.n_deals, "windows": int(len(a)),
        "bomb_rate_served_mask": float(served_bomb.mean()) if len(a) else None,
        "bomb_rate_pass_bit_mask": float(train_bomb.mean()) if len(a) else None,
        "flip_rate": float((served_bomb != train_bomb).mean()) if len(a) else None,
        "mean_abs_dp_pass": float(np.abs(a[:, 0] - a[:, 1]).mean()) if len(a) else None,
        "p90_abs_dp_pass": float(np.quantile(np.abs(a[:, 0] - a[:, 1]), 0.9)) if len(a) else None,
    }
    print(json.dumps(out, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
