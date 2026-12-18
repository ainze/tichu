"""Play-policy helpers for PPO (ADR-0029): the served play-trunk mask and the
legal-masked sampler. The Rust rollout samples the same distribution
(`rust_rollout._sample`)."""

from typing import NamedTuple

import torch

from tichu_training.action_space import Pass, encode

_PASS_IDX = encode(Pass())


def trunk_play_masks(legal_masks: torch.Tensor, bomb_window: torch.Tensor) -> torch.Tensor:
    """The play-trunk input mask for rows whose SAMPLING mask is `legal_masks`.

    At a Bomb Window (`bomb_window` True) the seat samples over Pass + its bombs,
    but BC, the promotion gate and serving all feed the trunk the bombs-only
    legal mask. Dropping the Pass bit here keeps the
    rollout, the PPO re-forward and the KL anchor on the served input (review
    note 2026-12-05, S2). On-turn rows are unchanged.
    """
    if not bool(bomb_window.any()):
        return legal_masks
    trunk = legal_masks.clone()
    trunk[bomb_window, _PASS_IDX] = False
    return trunk


class SampledBatch(NamedTuple):
    indices: torch.Tensor   # (B,) sampled Intent index per row
    logprobs: torch.Tensor  # (B,) log-prob of the sampled Intent (legal-masked)
    values: torch.Tensor    # (B,) critic value estimate per row


def sample_masked(
    logits: torch.Tensor,
    legal_masks: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample one Intent per row from `logits`, restricted to `legal_masks`.

    `logits` and `legal_masks` are both `(B, action_dim)`; the mask is boolean
    (True == legal). Returns `(indices, logprobs)`, each shape `(B,)`: the
    sampled Intent index and its log-probability under the legal-masked softmax.
    Illegal Intents are given zero probability mass, so a sampled index is
    always legal.
    """
    masked_logits = logits.masked_fill(~legal_masks, float("-inf"))
    logp = torch.log_softmax(masked_logits, dim=-1)
    indices = torch.multinomial(logp.exp(), num_samples=1, generator=generator).squeeze(-1)
    chosen_logp = logp.gather(-1, indices.unsqueeze(-1)).squeeze(-1)
    return indices, chosen_logp
