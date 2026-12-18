"""Full-strength Starting-Position Pool: pre-Schupfen deal-time positions with
order-preserving hands so the Grand-Tichu Prefix is reconstructible. See ADR-0025.
"""
import hashlib

from tichu_eval.full_position_pool import (
    generate_full_position_pool,
    load_full_position_pool,
    save_full_position_pool,
)
from tichu_training.cards.slots import card_slot


def _digest(pool) -> str:
    h = hashlib.sha1()
    for pos in pool:
        for seat in range(4):
            h.update(bytes(sorted(card_slot(c) for c in pos.hands[seat])))
            h.update(bytes(sorted(card_slot(c) for c in pos.grand_prefixes[seat])))
    return h.hexdigest()[:16]


def test_positions_deal_four_disjoint_hands_of_fourteen_at_zero_score():
    for pos in generate_full_position_pool(seed=0, n=3):
        assert [len(h) for h in pos.hands] == [14] * 4
        assert len(frozenset().union(*pos.hands)) == 56
        assert pos.scores == (0, 0)


def test_the_deals_are_the_ones_the_python_engine_dealt():
    # Frozen before the Python engine was retired (ADR-0050 phase 6): the pool must
    # keep dealing the same cards, or every earlier A/B and gate pool changes.
    assert _digest(generate_full_position_pool(seed=0, n=50)) == "2f73536ff797cf9a"


def test_grand_prefix_is_eight_cards_subset_of_hand():
    for pos in generate_full_position_pool(seed=7, n=5):
        for seat in range(4):
            prefix = pos.grand_prefixes[seat]
            assert len(prefix) == 8
            assert prefix <= pos.hands[seat]


def test_generate_is_deterministic_for_seed_n():
    a = generate_full_position_pool(seed=0, n=4)
    b = generate_full_position_pool(seed=0, n=4)
    for x, y in zip(a, b):
        assert x.hands == y.hands
        assert x.grand_prefixes == y.grand_prefixes


def test_save_load_round_trips_hands_and_prefixes(tmp_path):
    pool = generate_full_position_pool(seed=0, n=3)
    path = tmp_path / "full_pool.parquet"
    save_full_position_pool(pool, path)
    loaded = load_full_position_pool(path)
    assert len(loaded) == len(pool)
    for a, b in zip(pool, loaded):
        assert a.hands == b.hands
        assert a.grand_prefixes == b.grand_prefixes
