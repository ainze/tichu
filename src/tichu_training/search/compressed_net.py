"""The policy net with int8 weights, for search play-outs only.

About half of a search on CPU is the policy forward. Dynamic int8 quantisation
makes a batch of 12 to 96 rows about three times faster. It picks the same move
94% of the time, which is too coarse to play with but not to play worlds out:
over 4,000 Decisions at 16 worlds, search with it chose the same move 98.6% of
the time, and repeated 62% of the overrides where the full net on freshly drawn
worlds repeats 47%.
"""

from __future__ import annotations

import copy
import warnings

import torch

from tichu_training.action_space import ACTION_SPACE_SIZE
from tichu_training.bc.heads import BCModel


def rebuild_policy(policy_module, *, use_legal_mask: bool) -> BCModel:
    """The `BCModel` behind an exported policy. A traced module cannot be
    quantised, so its architecture is read back from the weight shapes."""
    weights = policy_module.state_dict()
    buckets, skill_dim = weights["skill.embedding.weight"].shape
    hidden, width = weights["trunk.input_proj.weight"].shape
    model = BCModel(
        feature_dim=width - skill_dim - (ACTION_SPACE_SIZE if use_legal_mask else 0),
        skill_buckets=buckets - 1, skill_dim=skill_dim, trunk_hidden=hidden,
        trunk_depth=len({k.split(".")[2] for k in weights if k.startswith("trunk.blocks.")}),
        trunk_out_dim=weights["trunk.output_proj.weight"].shape[0],
        head_hidden=weights["heads.play.net.0.weight"].shape[0],
        use_legal_mask=use_legal_mask)
    model.load_state_dict(weights)
    return model.eval().requires_grad_(False)


def compressed_agent(agent):
    """A copy of an `MLAgent` whose policy net is int8. The small nets (calls,
    Schupfen) are shared with the original."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # torch.ao deprecation notices
        net = torch.ao.quantization.quantize_dynamic(
            rebuild_policy(agent._module, use_legal_mask=agent._uses_legal_mask),
            {torch.nn.Linear}, dtype=torch.qint8)
    fast = copy.copy(agent)
    fast._module = net
    fast._forward_memo = fast._schupfen_memo = None
    return fast
