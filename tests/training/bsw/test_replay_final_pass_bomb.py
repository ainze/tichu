"""Regression (review note 2026-12-05, E1; ADR-0047): a BSW bomb logged right
after the pass that closed a trick is the rulebook's final-pass bomb ("any player
may bomb before the trick is considered over"). The replay used to apply it to the
already-resolved trick as an empty-trick pre-empt: the trick went to the pre-bomb
winner (or, for a Dragon, to a synthesised give) and the round score came out
wrong. It is now stepped on the closing state, so the bomber wins the trick.
"""

from pathlib import Path

from tichu_engine.legality import BombInterrupt
from tichu_training.bsw.parser import parse_tch
from tichu_training.bsw.replay import replay_game

_ROOT = Path(__file__).resolve().parents[3]
_FILES = sorted((_ROOT / "sample").glob("*.tch")) + sorted(
    (Path(__file__).parent / "data").glob("*.tch"))


def _bombs(res):
    return [st for (_pa, act), st in zip(res.decisions, res.pre_decision_states)
            if isinstance(act, BombInterrupt) and st is not None]


def test_no_replayed_bomb_lands_on_an_empty_trick_and_scores_match():
    rounds = bombs = 0
    for f in _FILES:
        game = parse_tch(f.read_text(encoding="utf-8"), game_id=f.stem)
        for rnd, start, res in replay_game(game):
            if res.illegal_action is not None:
                continue
            rounds += 1
            for st in _bombs(res):
                bombs += 1
                assert st.public.trick.top_combination is not None, (f.name, rnd.round_index)
            fs = res.final_state.public.scores
            assert (fs[0] - start[0], fs[1] - start[1]) == tuple(rnd.ergebnis), (
                f.name, rnd.round_index)
    assert rounds > 0


def test_a_final_pass_bomb_from_the_archive_wins_its_trick():
    """A real BSW round (fixture) where a bomb follows the closing pass."""
    f = Path(__file__).parent / "data" / "final_pass_bomb.tch"
    game = parse_tch(f.read_text(encoding="utf-8"), game_id=f.stem)
    found = 0
    for rnd, start, res in replay_game(game):
        assert res.illegal_action is None
        for st in _bombs(res):
            if st.public.trick.passes and st.public.current_player == st.public.trick.leader:
                found += 1  # the closing state: everyone else passed, turn with the owner
        fs = res.final_state.public.scores
        assert (fs[0] - start[0], fs[1] - start[1]) == tuple(rnd.ergebnis), rnd.round_index
    assert found > 0
