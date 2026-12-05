"""Batched play-policy sampler for PPO Refine (ADR-0029).

The sampler runs the policy forward once over a batch, masks illegal Intents,
samples, and reports the action log-probs (and critic values) PPO needs.
"""

import copy
import math

import torch

from tichu_eval.full_position_pool import generate_full_position_pool
from tichu_training.awr.value_baseline import ValueBaseline
from tichu_training.bc.heads import HEAD_LOGIT_DIMS, BCModel
from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM
from tichu_training.ppo.policy import BatchedPolicy, sample_masked
from tichu_training.ppo.rollout import collect_rollout
from tichu_training.ppo.update import build_batch, ppo_update


def _tiny_policy() -> BatchedPolicy:
    model = BCModel(
        FEATURIZER_OUTPUT_DIM,
        skill_dim=8,
        trunk_hidden=32,
        trunk_depth=1,
        trunk_out_dim=16,
        head_hidden=16,
    )
    critic = ValueBaseline(FEATURIZER_OUTPUT_DIM, hidden=16)
    return BatchedPolicy(model, critic, skill_decile=9)


def test_batched_policy_drives_a_full_round_with_only_legal_actions():
    torch.manual_seed(0)
    pos = generate_full_position_pool(seed=0, n=1)[0]

    trajs = collect_rollout([pos], _tiny_policy(), learner_team=0)

    # A Round that completes proves every sampled Intent resolved to a legal
    # action (the engine raises ValueError on an illegal step), and the learner
    # recorded real PPO bookkeeping at each of its Play Decisions.
    assert {t.seat for t in trajs} == {0, 2}
    for t in trajs:
        assert len(t.steps) > 0
        for s in t.steps:
            assert isinstance(s.intent_index, int)
            assert s.logprob is not None and s.value is not None


def test_real_policy_records_features_and_mask_for_the_update():
    torch.manual_seed(0)
    pos = generate_full_position_pool(seed=0, n=1)[0]

    trajs = collect_rollout([pos], _tiny_policy(), learner_team=0)

    # PPO's update re-runs the forward at each visited state, so every learner
    # step must carry the featurized state and its legal-Intent mask.
    for t in trajs:
        for s in t.steps:
            assert s.features is not None
            assert tuple(s.features.shape) == (FEATURIZER_OUTPUT_DIM,)
            assert s.legal_mask is not None
            assert tuple(s.legal_mask.shape) == (HEAD_LOGIT_DIMS["play"],)
            # the recorded action is legal under the recorded mask
            assert bool(s.legal_mask[s.intent_index])


def test_full_training_step_rollout_build_batch_then_ppo_update():
    torch.manual_seed(0)
    positions = generate_full_position_pool(seed=0, n=4)

    model = BCModel(
        FEATURIZER_OUTPUT_DIM, skill_dim=8, trunk_hidden=32, trunk_depth=1,
        trunk_out_dim=16, head_hidden=16,
    )
    critic = ValueBaseline(FEATURIZER_OUTPUT_DIM, hidden=16)
    bc_model = copy.deepcopy(model)  # frozen anchor reference
    policy = BatchedPolicy(model, critic, skill_decile=9)

    trajs = collect_rollout(positions, policy, learner_team=0)
    batch = build_batch(trajs, skill_decile=9, gamma=1.0, lam=0.95)

    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(critic.parameters()), lr=1e-4
    )
    stats = ppo_update(
        model, critic, bc_model, optimizer, batch,
        clip_eps=0.1, vf_coef=0.5, ent_coef=0.01, kl_coef=0.5, epochs=2,
    )

    # The whole pipeline runs and produces finite, sane training stats.
    assert set(stats) == {"loss", "policy_loss", "value_loss", "entropy", "kl_to_bc"}
    assert all(math.isfinite(v) for v in stats.values())
    assert stats["kl_to_bc"] >= -1e-6  # KL divergence is non-negative
    assert stats["entropy"] >= 0.0


def test_sample_masked_respects_legal_mask_and_reports_logprobs():
    action_dim = 8
    logits = torch.zeros(2, action_dim)
    logits[0] = torch.tensor([5.0, 9.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0])
    logits[1] = torch.arange(action_dim, dtype=torch.float) * 0.1

    masks = torch.zeros(2, action_dim, dtype=torch.bool)
    masks[0, 3] = True            # row 0: a single legal Intent
    masks[1, [1, 4, 7]] = True    # row 1: several legal Intents

    gen = torch.Generator().manual_seed(7)
    idx, logp = sample_masked(logits, masks, generator=gen)

    assert idx.shape == (2,)
    # Row 0 has one legal action -> it must be chosen, with log-prob 0 (p=1),
    # even though index 1 has the highest raw logit.
    assert idx[0].item() == 3
    assert torch.allclose(logp[0], torch.tensor(0.0), atol=1e-6)

    # Row 1: the sampled index is legal, and its log-prob equals the masked
    # log-softmax (illegal Intents carry zero probability mass).
    assert bool(masks[1, idx[1]])
    expected = torch.log_softmax(
        logits[1].masked_fill(~masks[1], float("-inf")), dim=-1
    )
    assert torch.allclose(logp[1], expected[idx[1]], atol=1e-6)


def test_batched_policy_returns_actions_logprobs_and_critic_values():
    torch.manual_seed(0)
    feature_dim = 16
    model = BCModel(
        feature_dim,
        skill_dim=8,
        trunk_hidden=32,
        trunk_depth=1,
        trunk_out_dim=16,
        head_hidden=16,
    )
    critic = ValueBaseline(feature_dim, hidden=16)
    policy = BatchedPolicy(model, critic)

    batch = 5
    features = torch.randn(batch, feature_dim)
    skill = torch.full((batch,), 9, dtype=torch.long)  # decile-9 (ADR-0029)
    masks = torch.zeros(batch, HEAD_LOGIT_DIMS["play"], dtype=torch.bool)
    masks[:, :3] = True  # first three Intents legal in every row

    out = policy.sample(features, skill, masks, generator=torch.Generator().manual_seed(1))

    assert out.indices.shape == (batch,)
    assert out.logprobs.shape == (batch,)
    assert out.values.shape == (batch,)
    # A sampled Intent is always legal.
    assert bool(masks[torch.arange(batch), out.indices].all())
    # The value is the separate critic's estimate on these features.
    with torch.no_grad():
        assert torch.allclose(out.values, critic(features))


def test_sample_masked_is_deterministic_under_a_seed():
    torch.manual_seed(0)
    logits = torch.randn(16, 12)
    masks = torch.zeros(16, 12, dtype=torch.bool)
    masks[:, :5] = True  # first five Intents legal in every row

    a_idx, a_logp = sample_masked(logits, masks, generator=torch.Generator().manual_seed(99))
    b_idx, b_logp = sample_masked(logits, masks, generator=torch.Generator().manual_seed(99))

    assert torch.equal(a_idx, b_idx)
    assert torch.allclose(a_logp, b_logp)


def _lead_state_with_bomb():
    """Seat 0 on lead: jade 3-7 is a straight-flush bomb, and the two off-suit
    5s make a pair of 5s realisable three ways — one Intent, three concretes."""
    from tichu_engine.cards import Card, Suit
    from tichu_engine.state import PrivateState, PublicState, Trick

    hand = frozenset(
        {Card(suit=Suit.JADE, rank=r) for r in range(3, 8)}
        | {Card(suit=Suit.SWORD, rank=5), Card(suit=Suit.STAR, rank=5)}
    )
    pub = PublicState(
        current_player=0, hand_sizes=(len(hand), 5, 5, 5), scores=(0, 0),
        trick=Trick(plays=(), leader=0),
    )
    return PrivateState(player=0, hand=hand, public=pub)


def test_rollout_resolves_the_sampled_intent_without_spending_the_bomb(monkeypatch):
    # The rollout resolver is separate from serving's: a sampled Intent index has
    # to be turned back into concrete cards here too. It must make the same
    # bomb-sparing choice, or the policy trains against a world that plays its
    # own hand worse than the served agent does.
    from tichu_engine.cards import Card, Suit
    from tichu_engine.combinations import Pair
    from tichu_engine.legality import _cards_in
    import tichu_training.ppo.policy as pol
    from tichu_training.action_space import play_intent_index

    jade_five = Card(suit=Suit.JADE, rank=5)
    pv = _lead_state_with_bomb()
    pair_of_fives = play_intent_index(
        Pair(Card(suit=Suit.SWORD, rank=5), Card(suit=Suit.STAR, rank=5))
    )

    # Hand the resolver the bomb-breaking variant first; otherwise the frozenset
    # iterates favourably and this passes with or without a resolver.
    real = pol.legal_actions_for
    monkeypatch.setattr(
        pol, "legal_actions_for",
        lambda ps: sorted(real(ps), key=lambda a: 0 if jade_five in _cards_in(a) else 1),
    )

    class _Peaked:
        def __call__(self, features, skill):
            play = torch.full((features.shape[0], HEAD_LOGIT_DIMS["play"]), -10.0)
            play[:, pair_of_fives] = 10.0
            return {"play": play}

    class _ZeroCritic:
        def __call__(self, features):
            return torch.zeros(features.shape[0])

    [choice] = BatchedPolicy(_Peaked(), _ZeroCritic()).act_play_batch([(0, pv, None)])

    assert choice.intent_index == pair_of_fives
    assert jade_five not in _cards_in(choice.concrete_action)


def _tiny_policy_with_mask() -> BatchedPolicy:
    """The v7 arch: a play trunk that CONSUMES the legal mask (ADR-0044)."""
    model = BCModel(
        FEATURIZER_OUTPUT_DIM, skill_dim=8, trunk_hidden=32, trunk_depth=1,
        trunk_out_dim=16, head_hidden=16, use_legal_mask=True,
    )
    critic = ValueBaseline(FEATURIZER_OUTPUT_DIM, hidden=16)
    return BatchedPolicy(model, critic, skill_decile=9)


def test_a_mask_consuming_policy_drives_a_rollout_and_updates():
    """Regression: every PPO forward of the play BCModel must supply the mask.

    `BCModel(use_legal_mask=True)` RAISES on a missing mask rather than
    zero-filling, so a missed call site is a hard crash — which is what happened
    on the first v7 co-train launch. The forwards live in five places (rollout
    sampling, the PPO re-forward, the KL-anchor forward, the wish head, vine) and
    every PPO test until now used a mask-LESS model, so none of them covered it.

    This drives a real round and then a real update, so all of the hot-path
    forwards run.
    """
    torch.manual_seed(0)
    policy = _tiny_policy_with_mask()
    positions = generate_full_position_pool(seed=2, n=1)

    trajs = collect_rollout(positions, policy, opponent_policy=policy,
                            learner_team=0)
    batch = build_batch(trajs, skill_decile=9, gamma=1.0, lam=1.0)
    assert batch.features.shape[0] > 0

    bc_model = copy.deepcopy(policy._model).eval()
    for p in bc_model.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.Adam(
        list(policy._model.parameters()) + list(policy._critic.parameters()),
        lr=1e-4,
    )
    out = ppo_update(
        policy._model, policy._critic, bc_model, optimizer, batch,
        clip_eps=0.1, vf_coef=0.5, ent_coef=0.01, kl_coef=1.0, epochs=1,
    )
    assert all(math.isfinite(float(v)) for v in out.values())


def test_the_real_policy_answers_bomb_windows_with_pass_or_a_bomb():
    # Bomb Windows (ADR-0045): the learner's play head is asked out of turn. Its
    # mask must be Pass + the seat's beating bombs, and every answer must be one
    # the engine accepts (a Round that completes proves it).
    from tichu_engine.legality import PASS
    from tichu_training.action_space import play_intent_index

    torch.manual_seed(0)
    policy = _tiny_policy_with_mask()
    pass_idx = play_intent_index(PASS)
    windows = 0
    for pos in generate_full_position_pool(seed=0, n=40):
        trajs = collect_rollout([pos], policy, opponent_policy=policy, learner_team=0)
        for s in (s for t in trajs for s in t.steps if s.bomb_window):
            windows += 1
            assert bool(s.legal_mask[pass_idx])
            assert int(s.legal_mask.sum()) >= 2  # Pass + at least one bomb
    assert windows > 0, "the learner was never offered a Bomb Window in 40 rounds"


def test_rollout_trunk_mask_matches_serving_at_every_play_decision(monkeypatch):
    """Review 2026-12-05 S2: the play trunk must see the SERVED mask.

    BC, the promotion gate (MLAgent) and serving feed the trunk the bombs-only
    mask at a Bomb Window; the rollout used to feed {bombs + Pass}, so the
    learner's window steps used an input the shipped model never meets. Sampling
    still ranges over Pass + bombs; only the trunk input must match serving.
    """
    import tichu_training.ppo.policy as pol
    from tichu_inference.ml_agent import _trunk_legal_mask

    torch.manual_seed(0)
    policy = _tiny_policy_with_mask()
    real_fwd, real_act = pol.forward_play_model, pol.BatchedPolicy.act_play_batch
    forwarded: list = []
    pairs: list = []

    def recording_fwd(model, features, skill, legal_masks=None):
        forwarded.append(legal_masks.clone())
        return real_fwd(model, features, skill, legal_masks)

    def recording_act(self, decisions):
        out = real_act(self, decisions)
        pairs.extend(zip(decisions, forwarded.pop()))
        return out

    monkeypatch.setattr(pol, "forward_play_model", recording_fwd)
    monkeypatch.setattr(pol.BatchedPolicy, "act_play_batch", recording_act)
    for pos in generate_full_position_pool(seed=0, n=40):
        collect_rollout([pos], policy, opponent_policy=policy, learner_team=0)

    windows = closing = 0
    for (seat, private_state, _gs), trunk in pairs:
        if seat != private_state.public.current_player:
            windows += 1
            # ADR-0047 closing-Pass window: the turn is back with the trick's owner.
            closing += private_state.public.current_player == private_state.public.trick.leader
        served = _trunk_legal_mask(private_state, is_play_decision=True)[0].bool()
        assert torch.equal(trunk.bool(), served), (seat, private_state.public.trick)
    assert windows > 0, "no Bomb Window decision in 40 rounds"
    assert closing > 0, "no closing-Pass Bomb Window in 40 rounds"


def test_build_batch_feeds_the_trunk_the_served_mask_at_bomb_windows():
    from tichu_engine.legality import PASS
    from tichu_training.action_space import play_intent_index

    torch.manual_seed(0)
    policy = _tiny_policy_with_mask()
    pass_idx = play_intent_index(PASS)
    trajs = []
    for pos in generate_full_position_pool(seed=0, n=40):
        trajs += collect_rollout([pos], policy, opponent_policy=policy, learner_team=0)
    batch = build_batch(trajs, skill_decile=9, gamma=1.0, lam=1.0)
    window = torch.tensor([s.bomb_window for t in trajs for s in t.steps])
    assert window.any()
    # Sampling (and so the ratio / KL / entropy) keeps Pass; the trunk input drops it.
    assert batch.legal_masks[window, pass_idx].all()
    assert not batch.trunk_masks[window, pass_idx].any()
    assert torch.equal(batch.trunk_masks[~window], batch.legal_masks[~window])
