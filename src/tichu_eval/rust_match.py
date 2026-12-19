"""Seat-swapped matches played by the Rust engine, nets forwarded in batches on
one device (ADR-0050 phase 3).

`play_positions_rust` plays greedy v8 exports against each other and returns
`(totals, call_bonuses)`, two entries per Position. Rust plays every Round
(`tichu_rs.Table`) and decides from the logits (`rust/core/src/bot.rs`); Python
only runs the four nets of each agent on all waiting Decisions at once.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from tichu_training.cards.slots import card_slot


@dataclass
class MatchNets:
    """One agent's four exported nets, on one device."""
    policy: torch.nn.Module
    schupfen: torch.nn.Module
    tichu: torch.nn.Module
    grand: torch.nn.Module
    device: torch.device


def load_match_nets(checkpoint_path, schupfen_path, tichu_call_path, grand_call_path,
                    *, device: str = "cpu", **_ignored) -> MatchNets:
    """Load an export with its version checks (the featurizer and, for the policy,
    the action space); takes the gate's agent kwargs. Only v8 exports that take the legal mask are supported."""
    from tichu_export.torchscript import exported_uses_legal_mask, load_exported
    from tichu_training.action_space import ACTION_SPACE_VERSION
    from tichu_training.featurizer import FEATURIZER_VERSION

    def load_policy_module(p):
        return load_exported(p, expected_featurizer_version=FEATURIZER_VERSION,
                             expected_action_space_version=ACTION_SPACE_VERSION)

    def load_standalone_net(p):
        return load_exported(p, expected_featurizer_version=FEATURIZER_VERSION)

    if not exported_uses_legal_mask(checkpoint_path):
        raise ValueError(f"{checkpoint_path}: the Rust match needs a policy that takes the legal mask")
    dev = torch.device(device)
    nets = [load_policy_module(checkpoint_path)] + [
        load_standalone_net(p) for p in (schupfen_path, tichu_call_path, grand_call_path)]
    nets = [n.to(dev).eval() for n in nets]
    return MatchNets(*nets, device=dev)


def _bits(cards) -> int:
    out = 0
    for c in cards:
        out |= 1 << card_slot(c)
    return out


def _table_inputs(positions):
    hands, prefixes, scores, agents = [], [], [], []
    for pos in positions:
        h = [_bits(x) for x in pos.hands]
        p = [_bits(x) for x in pos.grand_prefixes]
        s = tuple(pos.scores)
        for seating in ((0, 1, 0, 1), (1, 0, 1, 0)):
            hands.append(h)
            prefixes.append(p)
            scores.append(s)
            agents.append(seating)
    return hands, prefixes, scores, agents


@torch.inference_mode()
def _forward(nets: MatchNets, net: str, x: np.ndarray, mask, skill_decile: int):
    dev = nets.device
    features = torch.from_numpy(x).to(dev, non_blocking=True)
    skill = torch.full((x.shape[0],), int(skill_decile), dtype=torch.long, device=dev)
    if net == "policy":
        out = nets.policy(features, skill, torch.from_numpy(mask).to(dev, non_blocking=True))
        return tuple(out[k].float().cpu().numpy() for k in ("play", "wish", "dragon_assignment"))
    if net == "schupfen":
        heads = nets.schupfen(features, skill)
        return torch.cat([h.float() for h in heads], dim=1).cpu().numpy()
    module = nets.tichu if net == "tichu" else nets.grand
    return module(features, skill).float().cpu().numpy()


def play_tables(agents_nets, hands, prefixes, scores, agents, *, skill_decile: int = 9,
                progress=None) -> np.ndarray:
    """Play the Rounds; `agents[i][seat]` indexes `agents_nets`. Returns per Round
    [total team 0, total team 1, call bonus team 0, call bonus team 1]."""
    import tichu_rust

    rs = tichu_rust.load()
    table = rs.Table(hands, prefixes, scores, agents)
    left = len(hands)
    while True:
        asks = table.asks()
        if not asks:
            break
        table.answer([_forward(agents_nets[agent], net, x, mask, skill_decile)
                      for net, agent, _rounds, x, mask in asks])
        if progress is not None:
            now = table.unfinished()
            if now != left:
                progress(left - now)
                left = now
    return table.outcomes()


def play_positions_rust(nets_a: MatchNets, nets_b: MatchNets, positions, *,
                        skill_decile: int = 9, chunk: int = 4096, progress=None):
    """Seat-swapped A-minus-B `(totals, call_bonuses)`, 2 entries per Position in
    Position order: arrangement 1 has A on team 0, arrangement 2 on team 1."""
    totals, bonuses = [], []
    for lo in range(0, len(positions), chunk):
        out = play_tables((nets_a, nets_b), *_table_inputs(positions[lo:lo + chunk]),
                          skill_decile=skill_decile, progress=progress)
        sign = np.tile([1, -1], len(out) // 2)  # A's team is 0, then 1
        totals.append(sign * (out[:, 0] - out[:, 1]))
        bonuses.append(sign * (out[:, 2] - out[:, 3]))
    return (np.concatenate(totals).astype(np.float64) if totals else np.zeros(0),
            np.concatenate(bonuses).astype(np.float64) if bonuses else np.zeros(0))
