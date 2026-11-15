"""MLAgent — exported TS model + version assertion + fallback."""

import logging
from pathlib import Path

import numpy as np
import pytest
import torch

from tichu_engine.legality import legal_actions_for
from tichu_engine.state import deal_initial_state

from tichu_export.torchscript import export_torchscript
from tichu_inference.ml_agent import MLAgent, VersionMismatchError as MLVersionMismatch


# Track the live module constants so the fixture stays current across
# featurizer / action-space version bumps. Hard-coding "v1" here used
# to silently work because MLAgent's expected-version pin also tracked
# the live constants — both halves moved together. Now we keep the
# fixture explicit about that contract.
from tichu_training.action_space import ACTION_SPACE_VERSION as _ACTION_SPACE_VERSION
from tichu_training.featurizer import FEATURIZER_VERSION as _FEATURIZER_VERSION


class _DummyPolicy(torch.nn.Module):
    """Bare-minimum BCModel-shaped module — uses real featurizer output dim."""

    def __init__(self, feature_dim: int, action_space_size: int) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(feature_dim, action_space_size)
        self.pass_card_head = torch.nn.Linear(feature_dim, 3)
        self.wish_head = torch.nn.Linear(feature_dim, 14)
        self.dragon_head = torch.nn.Linear(feature_dim, 2)

    def forward(self, features, skill_decile):
        return {
            "play": self.fc(features),
            "schupfen": self.pass_card_head(features),
            "wish": self.wish_head(features),
            "dragon_assignment": self.dragon_head(features),
        }


def _export_dummy(tmp_path: Path, *, feature_dim: int, action_space_size: int,
                  featurizer_version: str = _FEATURIZER_VERSION,
                  action_space_version: str = _ACTION_SPACE_VERSION) -> Path:
    torch.manual_seed(0)
    model = _DummyPolicy(feature_dim, action_space_size)
    out = tmp_path / "policy.pt"
    export_torchscript(
        model,
        example_inputs=(torch.randn(1, feature_dim), torch.tensor([0], dtype=torch.long)),
        featurizer_version=featurizer_version,
        action_space_version=action_space_version,
        output_path=out,
    )
    return out


def test_act_returns_legal_action_on_deal_initial(tmp_path):
    from tichu_training.action_space import ACTION_SPACE_SIZE
    from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM
    artifact = _export_dummy(tmp_path,
                             feature_dim=FEATURIZER_OUTPUT_DIM,
                             action_space_size=ACTION_SPACE_SIZE)
    agent = MLAgent(artifact)
    state = deal_initial_state(seed=0)
    ps = state.private_view(state.public.current_player)
    action = agent.act(ps)
    assert action in legal_actions_for(ps)


def test_version_mismatch_raises_at_construction(tmp_path):
    from tichu_training.action_space import ACTION_SPACE_SIZE
    from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM
    bad = _export_dummy(tmp_path,
                        feature_dim=FEATURIZER_OUTPUT_DIM,
                        action_space_size=ACTION_SPACE_SIZE,
                        featurizer_version="v999")
    with pytest.raises(MLVersionMismatch):
        MLAgent(bad)


def test_fallback_fires_on_model_exception(tmp_path, caplog):
    from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM
    # Broken artifact — wrong output dim breaks the action-space lookup.
    artifact = _export_dummy(tmp_path, feature_dim=FEATURIZER_OUTPUT_DIM, action_space_size=42)
    # Bypass version check to load it: stamp matching versions then deliberately
    # poke the agent's internal module to raise.
    agent = MLAgent(artifact)
    # Monkey-patch the loaded module to always raise.
    def boom(*_a, **_k):
        raise RuntimeError("synthetic failure")
    agent._module = type("Broken", (), {"__call__": boom})()
    state = deal_initial_state(seed=0)
    ps = state.private_view(state.public.current_player)
    with caplog.at_level(logging.ERROR, logger="tichu_inference.ml_agent"):
        action = agent.act(ps)
    assert action in legal_actions_for(ps)
    assert agent.last_fallback_used is True
    assert any("synthetic failure" in r.getMessage() or "fallback" in r.getMessage().lower()
               for r in caplog.records)


def test_fallback_fires_on_nan_logits(tmp_path):
    from tichu_training.action_space import ACTION_SPACE_SIZE
    from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM
    artifact = _export_dummy(tmp_path,
                             feature_dim=FEATURIZER_OUTPUT_DIM,
                             action_space_size=ACTION_SPACE_SIZE)
    agent = MLAgent(artifact)

    nan_size = ACTION_SPACE_SIZE
    class NanModel:
        def __call__(self, features, skill_decile):
            n = features.shape[0]
            return {
                "play": torch.full((n, nan_size), float("nan")),
                "schupfen": torch.zeros(n, 3),
                "wish": torch.zeros(n, 14),
                "dragon_assignment": torch.zeros(n, 2),
            }
    agent._module = NanModel()

    state = deal_initial_state(seed=0)
    ps = state.private_view(state.public.current_player)
    action = agent.act(ps)
    assert action in legal_actions_for(ps)
    assert agent.last_fallback_used is True


class _FixedCall:
    """Call module returning a constant P(call) via logits [0, logit(p)]."""
    def __init__(self, p_call: float) -> None:
        import math
        self._call_logit = math.log(p_call / (1.0 - p_call))

    def __call__(self, features, skill):
        n = features.shape[0]
        return torch.tensor([[0.0, self._call_logit]]).repeat(n, 1)


def _bomb_state(*, leader):
    """Seat 0 follows a King single holding only a 4x5 bomb.
    `leader` is who holds the trick top: 2 = partner, 1 = opponent."""
    from tichu_engine.cards import Card, Suit
    from tichu_engine.combinations import FourOfAKindBomb, Single
    from tichu_engine.legality import _cards_in
    from tichu_engine.state import Play, PrivateState, PublicState, Trick

    bomb = FourOfAKindBomb(Card(suit=Suit.JADE, rank=5), Card(suit=Suit.SWORD, rank=5),
                           Card(suit=Suit.PAGODA, rank=5), Card(suit=Suit.STAR, rank=5))
    top = Single(Card(suit=Suit.SWORD, rank=13))
    hand = frozenset(_cards_in(bomb))
    trick = Trick(plays=(Play(player=leader, combination=top),), leader=leader)
    pub = PublicState(
        current_player=0, hand_sizes=(len(hand), 5, 5, 5), scores=(0, 0), trick=trick,
    )
    return PrivateState(player=0, hand=hand, public=pub), bomb


def _lead_state(hand):
    """Seat 0 on lead (empty trick) holding `hand`."""
    from tichu_engine.state import PrivateState, PublicState, Trick
    pub = PublicState(
        current_player=0, hand_sizes=(len(hand), 5, 5, 5), scores=(0, 0),
        trick=Trick(plays=(), leader=0),
    )
    return PrivateState(player=0, hand=hand, public=pub)


def _peaked_at(index):
    """Policy module putting all its mass on one play Intent."""
    from tichu_training.action_space import ACTION_SPACE_SIZE

    class _Peaked:
        def __call__(self, features, skill_decile):
            n = features.shape[0]
            play = torch.full((n, ACTION_SPACE_SIZE), -10.0)
            play[:, index] = 10.0
            return {
                "play": play,
                "schupfen": torch.zeros(n, 3),
                "wish": torch.zeros(n, 14),
                "dragon_assignment": torch.zeros(n, 2),
            }
    return _Peaked()


def _sf_bomb_plus_offsuit_fives():
    """jade 3-7 is a straight-flush bomb; the two off-suit 5s let a pair of 5s
    be realised three ways, only one of which spares the bomb."""
    from tichu_engine.cards import Card, Suit
    jade_run = {Card(suit=Suit.JADE, rank=r) for r in range(3, 8)}
    return frozenset(jade_run | {Card(suit=Suit.SWORD, rank=5),
                                 Card(suit=Suit.STAR, rank=5)})


def _worst_variant_first(monkeypatch, avoid):
    """Force the legal-action list to hand the resolver the bomb-breaking variant
    first. Without this the frozenset happens to iterate favourably and the test
    passes whether or not a resolver exists."""
    import tichu_inference.ml_agent as ml
    from tichu_engine.legality import _cards_in
    real = ml.legal_actions_for

    def ordered(private_state):
        return sorted(real(private_state),
                      key=lambda a: 0 if avoid in _cards_in(a) else 1)

    monkeypatch.setattr(ml, "legal_actions_for", ordered)


def test_rank_actions_realises_the_intent_without_spending_the_bomb(tmp_path, monkeypatch):
    # The three concrete pairs of 5s share one logit — the network cannot choose
    # between them. The resolver must, and must not spend the jade 5.
    from tichu_engine.cards import Card, Suit
    from tichu_engine.combinations import Pair
    from tichu_engine.legality import _cards_in, legal_actions_for
    from tichu_training.action_space import ACTION_SPACE_SIZE, play_intent_index
    from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM

    artifact = _export_dummy(tmp_path, feature_dim=FEATURIZER_OUTPUT_DIM,
                             action_space_size=ACTION_SPACE_SIZE)
    hand = _sf_bomb_plus_offsuit_fives()
    pv = _lead_state(hand)
    _worst_variant_first(monkeypatch, Card(suit=Suit.JADE, rank=5))

    pair_of_fives = play_intent_index(
        Pair(Card(suit=Suit.SWORD, rank=5), Card(suit=Suit.STAR, rank=5))
    )
    agent = MLAgent(artifact)
    agent._module = _peaked_at(pair_of_fives)

    ranked = agent.rank_actions(pv)

    assert play_intent_index(ranked[0]) == pair_of_fives  # intent unchanged
    assert Card(suit=Suit.JADE, rank=5) not in _cards_in(ranked[0])
    assert len(ranked) == len(legal_actions_for(pv))  # full ranking preserved


def test_act_resolves_to_the_sparing_variant_and_the_flag_disables_it(tmp_path, monkeypatch):
    from tichu_engine.cards import Card, Suit
    from tichu_engine.combinations import Pair
    from tichu_engine.legality import _cards_in
    from tichu_training.action_space import ACTION_SPACE_SIZE, play_intent_index
    from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM

    artifact = _export_dummy(tmp_path, feature_dim=FEATURIZER_OUTPUT_DIM,
                             action_space_size=ACTION_SPACE_SIZE)
    jade_five = Card(suit=Suit.JADE, rank=5)
    pv = _lead_state(_sf_bomb_plus_offsuit_fives())
    _worst_variant_first(monkeypatch, jade_five)
    pair_of_fives = play_intent_index(
        Pair(Card(suit=Suit.SWORD, rank=5), Card(suit=Suit.STAR, rank=5))
    )

    on = MLAgent(artifact)
    on._module = _peaked_at(pair_of_fives)
    assert jade_five not in _cards_in(on.act(pv))

    # Flag off: back to enumeration order, which here leads with the variant
    # that shreds the bomb — the behaviour this resolver exists to replace.
    off = MLAgent(artifact, bomb_preserving_resolver=False)
    off._module = _peaked_at(pair_of_fives)
    assert jade_five in _cards_in(off.act(pv))


def test_resolver_never_overrides_the_networks_intent_choice(tmp_path, monkeypatch):
    # Peak the logits on a single that necessarily spends the jade 5 and so
    # destroys the bomb. The resolver must not rescue it: it orders within a tie
    # group only, and a higher logit always wins first.
    from tichu_engine.cards import Card, Suit
    from tichu_engine.combinations import Single
    from tichu_training.action_space import ACTION_SPACE_SIZE, play_intent_index
    from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM

    artifact = _export_dummy(tmp_path, feature_dim=FEATURIZER_OUTPUT_DIM,
                             action_space_size=ACTION_SPACE_SIZE)
    jade_five = Card(suit=Suit.JADE, rank=5)
    pv = _lead_state(_sf_bomb_plus_offsuit_fives())
    _worst_variant_first(monkeypatch, jade_five)

    agent = MLAgent(artifact)
    agent._module = _peaked_at(play_intent_index(Single(jade_five)))

    assert agent.rank_actions(pv)[0] == Single(jade_five)


def test_act_plays_a_top_ranked_bomb_over_partners_trick(tmp_path, monkeypatch):
    # The served partner-trick guard is retired (2026-09-27, v7 A/B +0.04/Round):
    # act() returns the network's top choice even when it bombs the partner.
    import tichu_inference.ml_agent as ml
    from tichu_training.action_space import ACTION_SPACE_SIZE
    from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM

    artifact = _export_dummy(tmp_path, feature_dim=FEATURIZER_OUTPUT_DIM,
                             action_space_size=ACTION_SPACE_SIZE)
    pv, bomb = _bomb_state(leader=2)

    def bomb_first(legal, logits, cost=None):
        return sorted(legal, key=lambda a: 0 if a == bomb else 1)
    monkeypatch.setattr(ml, "_rank_legal_by_logits", bomb_first)

    assert MLAgent(artifact).act(pv) == bomb


def test_call_threshold_controls_should_call(tmp_path):
    from tichu_training.action_space import ACTION_SPACE_SIZE
    from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM
    artifact = _export_dummy(tmp_path, feature_dim=FEATURIZER_OUTPUT_DIM,
                             action_space_size=ACTION_SPACE_SIZE)
    state = deal_initial_state(seed=0)
    ps = state.private_view(state.public.current_player)

    # P(call) = 0.30: call when threshold <= 0.30, decline above.
    a_low = MLAgent(artifact, tichu_threshold=0.25)
    a_low._tichu_call = _FixedCall(0.30)
    assert a_low.should_call(ps, "tichu") is True

    a_hi = MLAgent(artifact, tichu_threshold=0.35)
    a_hi._tichu_call = _FixedCall(0.30)
    assert a_hi.should_call(ps, "tichu") is False

    # Default threshold 0.5 reproduces argmax: P(call)=0.30 -> decline.
    a_def = MLAgent(artifact)
    a_def._tichu_call = _FixedCall(0.30)
    assert a_def.should_call(ps, "tichu") is False


def test_never_calls_grand_over_a_partners_grand(tmp_path):
    """Grand calls are asked in turn, so a seat can see its partner already
    called. A second same-team grand only adds a -200 unless THIS seat goes out
    first, and the grand network ignores the caller list (trained on an empty
    one), so the decline is a rule. Opponents' grands do not block a call."""
    from dataclasses import replace

    from tichu_engine.state import GameState
    from tichu_training.action_space import ACTION_SPACE_SIZE
    from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM
    artifact = _export_dummy(tmp_path, feature_dim=FEATURIZER_OUTPUT_DIM,
                             action_space_size=ACTION_SPACE_SIZE)
    agent = MLAgent(artifact)
    agent._grand_call = _FixedCall(0.99)
    state = deal_initial_state(seed=0)

    def view(seat, callers):
        public = replace(state.public, grand_tichu_callers=frozenset(callers))
        return GameState(hands=state.hands, public=public).private_view(seat)

    assert agent.should_call(view(0, ()), "grand") is True
    assert agent.should_call(view(0, {2}), "grand") is False
    assert agent.should_call(view(3, {1}), "grand") is False
    assert agent.should_call(view(0, {1, 3}), "grand") is True


def test_call_threshold_out_of_range_raises(tmp_path):
    from tichu_training.action_space import ACTION_SPACE_SIZE
    from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM
    artifact = _export_dummy(tmp_path, feature_dim=FEATURIZER_OUTPUT_DIM,
                             action_space_size=ACTION_SPACE_SIZE)
    with pytest.raises(ValueError):
        MLAgent(artifact, tichu_threshold=0.0)
    with pytest.raises(ValueError):
        MLAgent(artifact, grand_threshold=1.0)


def test_wish_action_scores_softmax_on_mahjong_state(tmp_path):
    from tichu_training.action_space import ACTION_SPACE_SIZE
    from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM
    from tichu_engine.cards import MAHJONG
    from tichu_engine.combinations import Single
    from tichu_engine.engine import step
    from tichu_engine.state import MahjongWishPending

    artifact = _export_dummy(tmp_path, feature_dim=FEATURIZER_OUTPUT_DIM,
                             action_space_size=ACTION_SPACE_SIZE)
    agent = MLAgent(artifact)
    state = deal_initial_state(seed=0)
    # The Mahjong holder leads; playing it triggers the Wish pending decision.
    state2, _, _, _ = step(state, Single(MAHJONG))
    ps = state2.private_view(state2.public.current_player)
    assert isinstance(ps.public.pending_decision, MahjongWishPending)

    scores = agent.wish_action_scores(ps)
    assert scores, "expected legal wish ranks"
    assert all(0.0 <= p <= 1.0 for _, p in scores)
    assert abs(sum(p for _, p in scores) - 1.0) < 1e-5      # a softmax
    assert scores == sorted(scores, key=lambda t: -t[1])    # sorted desc


def test_rank_actions_returns_legal_actions(tmp_path):
    from tichu_training.action_space import ACTION_SPACE_SIZE
    from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM
    artifact = _export_dummy(tmp_path,
                             feature_dim=FEATURIZER_OUTPUT_DIM,
                             action_space_size=ACTION_SPACE_SIZE)
    agent = MLAgent(artifact)
    state = deal_initial_state(seed=0)
    ps = state.private_view(state.public.current_player)
    ranked = agent.rank_actions(ps)
    assert ranked is not None and len(ranked) > 0
    legal = legal_actions_for(ps)
    for a in ranked:
        assert a in legal


# --- team_scores: game score for v8, round-local override for pre-v8 --------
# Pre-v8 nets trained on round-local scores (every round started at 0; trick
# points accrue to both `scores` and `round_points_by_player`), so MLAgent
# overwrites `scores` with the round-local team score for them. A v8 net
# (#104, ADR-0046) trained on the round-start GAME score and must see the
# state's score untouched: its featurizer strips the round's banked points.

def _play_state_with(scores, round_points):
    """A real post-schupfen play state with the given team scores + per-player
    round points (only those two public fields vary)."""
    import dataclasses
    state = deal_initial_state(seed=0)
    pub = dataclasses.replace(
        state.public, scores=scores, round_points_by_player=round_points,
    )
    return dataclasses.replace(state, public=pub).private_view(pub.current_player)


def _build_dummy_agent(tmp_path, featurizer=None):
    from tichu_training import featurizer as live
    fz = live if featurizer is None else featurizer
    from tichu_training.action_space import ACTION_SPACE_SIZE
    artifact = _export_dummy(tmp_path, feature_dim=fz.FEATURIZER_OUTPUT_DIM,
                             action_space_size=ACTION_SPACE_SIZE,
                             featurizer_version=fz.FEATURIZER_VERSION)
    return MLAgent(artifact, featurizer=fz)


def _fed_team_scores(agent, ps, fz):
    feats, _ = agent._inputs(ps)
    off = fz.SECTION_OFFSETS["team_scores"]
    return feats[0, off:off + 2].tolist()


def test_v8_agent_feeds_the_round_start_game_score(tmp_path):
    """Engine state 900/50 with this round's banked points (10, 5, 20, 5):
    round start = (900-30, 50-10) = (870, 40). The v8 agent feeds exactly
    that, (mine, theirs) — no round-local override."""
    agent = _build_dummy_agent(tmp_path)
    ps = _play_state_with((900, 50), (10, 5, 20, 5))
    team0, team1 = 0.870, 0.040
    expected = [team0, team1] if ps.player % 2 == 0 else [team1, team0]
    from tichu_training import featurizer as live
    assert _fed_team_scores(agent, ps, live) == pytest.approx(expected)


def test_v8_agent_decisions_depend_on_the_game_score(tmp_path):
    agent = _build_dummy_agent(tmp_path)
    rp = (10, 5, 20, 5)
    early = _play_state_with((30, 10), rp)
    late = _play_state_with((930, 410), rp)
    assert agent.play_action_scores(early) != agent.play_action_scores(late)


def test_v7_agent_still_feeds_round_local_team_scores(tmp_path):
    """Pre-v8 path unchanged: the frozen v7 featurizer sees the round-local
    team score (team-summed round_points), absolute team order."""
    from tichu_training import featurizer_v7_frozen as fz7
    agent = _build_dummy_agent(tmp_path, featurizer=fz7)
    ps = _play_state_with((900, 50), (10, 5, 20, 5))  # round-local (30, 10)
    assert _fed_team_scores(agent, ps, fz7) == pytest.approx([0.030, 0.010])


def test_v7_agent_decisions_invariant_to_cumulative_score_offset(tmp_path):
    from tichu_training import featurizer_v7_frozen as fz7
    agent = _build_dummy_agent(tmp_path, featurizer=fz7)
    rp = (10, 5, 20, 5)
    round_local = _play_state_with((30, 10), rp)
    cumulative = _play_state_with((630, 410), rp)
    assert agent.play_action_scores(round_local) == agent.play_action_scores(cumulative)


def test_round_local_team_scores_pairs_teams_0_2_and_1_3():
    # Pure arithmetic + team pairing (seats {0,2} vs {1,3}); independent of scores.
    from tichu_inference.ml_agent import round_local_team_scores
    from tichu_engine.state import deal_initial_state
    import dataclasses
    pub = dataclasses.replace(
        deal_initial_state(seed=0).public,
        scores=(777, 0),  # cumulative — must be ignored
        round_points_by_player=(10, 5, 20, 7),
    )
    assert round_local_team_scores(pub) == (30, 12)


# ---------------------------------------------------------------------------
# Forced Play Decisions (|legal| == 1) must not run the network.
# ~38-39% of Play Decisions are forced (almost all forced Passes); the
# 2026-07-31 diagnose measured the full act() at ~2.0 ms against ~17 us for
# the legality enumeration that alone determines the answer.
# ---------------------------------------------------------------------------


def _forced_pass_state(agent):
    """The first Play Decision in a real self-played round where the acting
    seat's only legal action is a Pass."""
    from tichu_engine.engine import step
    from tichu_engine.legality import legal_actions

    for seed in range(50):
        state = deal_initial_state(seed=seed)
        done = False
        for _ in range(400):
            if done:
                break
            if state.public.pending_decision is None and len(legal_actions(state)) == 1:
                return state.private_view(state.public.current_player)
            cur = state.public.current_player
            state, _, done, _ = step(state, agent.act(state.private_view(cur)))
    raise AssertionError("no forced Play Decision found in 50 deals")


class _CountingModule:
    """Wraps a loaded policy module, counting forward calls."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.calls = 0

    def __call__(self, features, skill):
        self.calls += 1
        return self.inner(features, skill)


def test_forced_play_decision_skips_the_policy_forward(tmp_path):
    agent = _build_dummy_agent(tmp_path)
    forced = _forced_pass_state(agent)
    legal = legal_actions_for(forced)
    assert len(legal) == 1  # fixture precondition

    counting = _CountingModule(agent._module)
    agent._module = counting
    action = agent.act(forced)

    assert action == next(iter(legal))
    assert counting.calls == 0, "forced Play Decision still ran the policy forward"


def test_free_play_decision_still_runs_the_policy_forward(tmp_path):
    agent = _build_dummy_agent(tmp_path)
    state = deal_initial_state(seed=0)
    free = state.private_view(state.public.current_player)
    assert len(legal_actions_for(free)) > 1  # fixture precondition

    counting = _CountingModule(agent._module)
    agent._module = counting
    agent.act(free)

    assert counting.calls == 1
