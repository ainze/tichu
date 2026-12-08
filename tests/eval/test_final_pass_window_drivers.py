"""Every round driver offers the final-pass Bomb Window (ADR-0047) and agrees on
the result: `play_full_round` (gate / A/Bs), `play_round`, and the co-train
rollout play the same scripted round to the same score.

Seat 0 leads the 10; seats 1, 2 and 3 pass on turn. Seat 3, the final passer
and an opponent, holds a bomb and bombs only in the closing window, so team 1
wins the 10 (10 points) plus the four 5s (20 points). Without the window the 10
would stay with seat 0's team.
"""

from dataclasses import dataclass

from tichu_engine.cards import Card, Suit
from tichu_engine.combinations import Single
from tichu_engine.legality import PASS, Pass, legal_actions_for
from tichu_engine.state import GameState, PublicState, Trick
from tichu_eval.play import play_round
from tichu_eval.play_full import play_full_round
from tichu_ml.agent import Agent
from tichu_training.ppo.rollout import PlayChoice, collect_rollout


def _c(suit, rank):
    return Card(suit=suit, rank=rank)


def _start() -> GameState:
    hands = (
        frozenset({_c(Suit.SWORD, 10), _c(Suit.JADE, 2)}),
        frozenset({_c(Suit.JADE, 3), _c(Suit.JADE, 4)}),
        frozenset({_c(Suit.JADE, 8), _c(Suit.JADE, 7)}),
        frozenset({_c(s, 5) for s in Suit} | {_c(Suit.JADE, 6)}),
    )
    return GameState(hands=hands, public=PublicState(
        current_player=0, hand_sizes=tuple(len(h) for h in hands),
        scores=(0, 0), trick=Trick.empty()))


class ClosingBomber(Agent):
    """Leads its highest single, passes when following, and bombs only in the
    closing window (the turn back with the trick's owner)."""

    def act(self, ps):
        pub = ps.public
        legal = legal_actions_for(ps)
        if ps.player != pub.current_player:  # a Bomb Window
            closing = pub.current_player == pub.trick.leader
            bombs = [a for a in legal if not isinstance(a, Pass)]
            return bombs[0] if closing and bombs else PASS
        if PASS in legal:
            return PASS
        singles = [a for a in legal if isinstance(a, Single)]
        return max(singles, key=lambda a: a.card.rank) if singles else next(iter(legal))

    def should_call(self, ps, kind):
        return False


class _AsPolicy:
    def __init__(self, agent):
        self._a = agent

    def act_play_batch(self, decisions):
        return [PlayChoice(concrete_action=self._a.act(ps)) for _s, ps, _g in decisions]


@dataclass
class _Pos:
    state: object
    grand_prefixes: tuple


def test_play_full_offers_the_closing_window_and_the_bomber_wins_the_trick():
    seen = []
    res = play_full_round((ClosingBomber(),) * 4, _start(), (frozenset(),) * 4,
                          decision_observer=lambda seat, kind, st, a: seen.append((seat, kind, a)))
    assert any(seat == 3 and kind == "bomb_window" and not isinstance(a, Pass)
               for seat, kind, a in seen)
    # Seat 3 (team 1) took the 10 and its bomb: team 1 is ahead.
    assert res.total[1] - res.total[0] > 0


def test_all_drivers_score_the_round_the_same():
    full = play_full_round((ClosingBomber(),) * 4, _start(), (frozenset(),) * 4).total
    plain = play_round((ClosingBomber(),) * 4, _start())
    policy = _AsPolicy(ClosingBomber())
    [traj, *_] = collect_rollout([_Pos(_start(), (frozenset(),) * 4)], policy,
                                 opponent_policy=policy, learner_team=0,
                                 seat_agents=(ClosingBomber(),) * 4)
    assert full == plain
    assert traj.reward == full[0] - full[1]
