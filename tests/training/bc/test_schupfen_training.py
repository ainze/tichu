"""Schupfen training dataset + loop behaviour.

Q3/Q4 of the schupfen design pass: structured 3-tuple target, hand-masked.
The archive rows come from the Rust replay (frozen in tests/rust/test_goldens.py).
The synthetic dataset is the smoke-path equivalent of `SyntheticCallDataset`
— deterministic, no archive, no parquet — and is the source the CLI smoke
config trains against.
"""

import numpy as np
import torch

from tichu_training.bc.schupfen_model import SchupfenNetwork
from tichu_training.bc.schupfen_training import (
    SchupfenExample,
    SyntheticSchupfenDataset,
    train_one_schupfen_epoch,
)


def test_synthetic_examples_have_three_distinct_target_slots_in_the_hand_mask():
    ds = SyntheticSchupfenDataset(seed=0, n_examples=32, feature_dim=32, skill_buckets=10)
    examples = list(ds)
    assert len(examples) == 32
    for ex in examples:
        assert isinstance(ex, SchupfenExample)
        # target is a 3-tuple (to_next, to_partner, to_previous) of slot ids
        assert ex.target.shape == (3,)
        assert ex.target.dtype.kind == "i"
        assert len(set(int(s) for s in ex.target)) == 3, "schupfen sends 3 distinct cards"
        # hand_mask is a length-56 multi-hot; every targeted slot must be in the hand
        assert ex.hand_mask.shape == (56,)
        for slot in ex.target:
            assert ex.hand_mask[int(slot)] == 1.0, (
                f"target slot {int(slot)} not in hand_mask — unlearnable example"
            )


def test_train_one_schupfen_epoch_reduces_loss_on_synthetic_data(tmp_path):
    """One pass of train_one_schupfen_epoch over a fixed-seed synthetic
    set should drive the loss meaningfully down — proving the 3-head
    masked-CE loss + optimizer wiring actually trains the network."""
    torch.manual_seed(0)
    examples = list(SyntheticSchupfenDataset(seed=0, n_examples=64, feature_dim=32))
    net = SchupfenNetwork(feature_dim=32, skill_buckets=10, skill_dim=4, hidden=32)
    optimizer = torch.optim.Adam(net.parameters(), lr=5e-3)
    log_path = tmp_path / "schupfen_step.csv"

    initial_loss = train_one_schupfen_epoch(
        net, examples, optimizer, batch_size=16, log_path=log_path,
    )
    for _ in range(19):
        final_loss = train_one_schupfen_epoch(
            net, examples, optimizer, batch_size=16, log_path=log_path,
        )
    assert final_loss < initial_loss * 0.5, (
        f"loss did not converge: initial={initial_loss:.3f} final={final_loss:.3f}"
    )
