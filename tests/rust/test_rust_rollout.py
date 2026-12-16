"""The co-train rollout on the Rust engine (ADR-0050 phase 4) records what the
Python rollout records: same step kinds, shapes and masks, legal choices, and a
reward per Round. Distribution checks against the Python rollout run separately
(they need thousands of Rounds)."""
import pytest
import torch

import tichu_rust

try:
    tichu_rust.load()
except ImportError as e:
    pytest.skip(f"tichu_rs unavailable: {e}", allow_module_level=True)

from tichu_eval.full_position_pool import generate_full_position_pool  # noqa: E402
from tichu_training.awr.value_baseline import ValueBaseline  # noqa: E402
from tichu_training.bc.call_model import GrandTichuCallNetwork, TichuCallNetwork  # noqa: E402
from tichu_training.bc.heads import BCModel  # noqa: E402
from tichu_training.bc.schupfen_model import SchupfenNetwork  # noqa: E402
from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM  # noqa: E402
from tichu_training.perfect_info import PERFECT_INFO_DIM, featurize_perfect_info  # noqa: E402
from tichu_training.ppo.cotrain import BatchedCoTrainPolicy  # noqa: E402
from tichu_training.ppo.rollout import collect_rollout  # noqa: E402
from tichu_training.ppo.rust_rollout import _critic_input, collect_rollout_rust  # noqa: E402


def _policy(seed=0):
    torch.manual_seed(seed)
    d = FEATURIZER_OUTPUT_DIM
    return BatchedCoTrainPolicy(
        BCModel(d, skill_dim=8, trunk_hidden=32, trunk_depth=1, trunk_out_dim=16,
                head_hidden=16, use_legal_mask=True),
        SchupfenNetwork(d, skill_dim=8, hidden=16),
        TichuCallNetwork(d, skill_dim=8, hidden=16),
        GrandTichuCallNetwork(d, skill_dim=8, hidden=16),
        ValueBaseline(PERFECT_INFO_DIM, hidden=16),
        skill_decile=9, perfect_info=True, generator=torch.Generator().manual_seed(1),
        train_wish=True, train_dragon=True,
    )


def test_steps_have_the_python_rollouts_shape():
    pos = generate_full_position_pool(seed=5, n=24)
    rust = collect_rollout_rust(pos, _policy(), learner_team=1)
    py = collect_rollout(pos, _policy(), learner_team=1)
    assert len(rust) == len(py) == 48
    kinds = {s.decision_type for t in rust for s in t.steps}
    assert {"grand", "schupfen", "play"} <= kinds
    for t_r in rust:
        assert t_r.team == 1 and t_r.seat in (1, 3)
        for s in t_r.steps:
            assert s.features.shape == (FEATURIZER_OUTPUT_DIM,)
            assert s.critic_features.shape == (PERFECT_INFO_DIM,)
            assert s.logprob <= 0
            if s.decision_type == "play":
                assert s.legal_mask.dtype == torch.bool and bool(s.legal_mask[s.intent_index])
            elif s.decision_type == "schupfen":
                assert s.legal_mask.sum() == 14 and all(s.legal_mask[int(i)] for i in s.intent_index)
            else:
                assert s.legal_mask is None
    # Zero-sum within a seat-swapped pair is not given; each Round's reward is shared
    # by its two learner seats.
    for a, b in zip(rust[::2], rust[1::2]):
        assert a.reward == b.reward


def test_the_critic_grid_is_featurize_perfect_info():
    from tichu_engine.card_slots import card_slot
    pos = generate_full_position_pool(seed=9, n=1)[0]
    gs, seat = pos.state, 2
    from tichu_training.featurizer import featurize
    obs = featurize(gs.private_view(seat))
    hands = [[sum(1 << card_slot(c) for c in h) for h in gs.hands]]
    import numpy as np
    got = _critic_input(torch.from_numpy(obs[None]), np.array(hands, dtype=np.uint64),
                        np.array([seat]))
    assert torch.equal(got[0], torch.from_numpy(featurize_perfect_info(gs, seat)))


def _replay_against_steps(log, pos, by_seat, learner_team):
    """Replay a Table log in the Python engine and check, at every learner
    Decision, that the recorded step is the one the Python rollout would record
    there and that the move Rust applied is the recorded choice. Returns the
    learner team's score difference."""
    import sys
    from dataclasses import replace

    import numpy as np
    import tichu_rust
    from tichu_engine.bomb_windows import BombWindows
    from tichu_engine.card_slots import card_slot, slot_to_card
    from tichu_engine.legality import Pass, SchupfenPass, legal_actions, legal_actions_for
    from tichu_engine.state import (DragonGivePending, MahjongWishPending, SchupfenPending,
                                    grand_tichu_decision_state)
    from tichu_training.action_space import play_intent_index
    from tichu_training.concrete_resolver import resolution_cost_fn
    from tichu_training.featurizer import featurize
    from tichu_training.ppo.cotrain import _dragon_give_for_index, _wish_rank_for_index
    sys.path.insert(0, str(tichu_rust.RUST_DIR / "parity"))
    import trace

    steps = {s: list(t.steps) for s, t in by_seat.items()}
    learner = lambda seat: seat % 2 == learner_team  # noqa: E731

    def take(seat, kind, gs, private, window=False):
        step = steps[seat].pop(0)
        assert step.decision_type == kind
        assert bool(step.bomb_window) == window
        np.testing.assert_array_equal(step.features.numpy(), featurize(private))
        np.testing.assert_array_equal(step.critic_features.numpy(),
                                      featurize_perfect_info(gs, seat))
        return step

    called_tichu = {e[0]: e[2] for e in log if len(e) == 3 and e[1] == "tichu"}
    grand = set()
    for seat, _kind, called in (e for e in log if len(e) == 3 and e[1] == "grand"):
        if learner(seat):
            gs = grand_tichu_decision_state(pos.grand_prefixes, seat,
                                            grand_tichu_callers=frozenset(grand),
                                            start_scores=pos.state.public.scores_at_round_start)
            assert take(seat, "grand", gs, gs.private_view(seat)).intent_index == int(called)
        if called:
            grand.add(seat)
    state = replace(pos.state, public=replace(pos.state.public, grand_tichu_callers=frozenset(grand)))
    windows, asked, done = BombWindows(), set(), False
    for entry in (e for e in log if len(e) == 2):
        seat, code = entry
        actor, window = windows.next_actor(state)
        assert actor == seat and not done
        private = state.private_view(actor)
        pending = state.public.pending_decision
        if isinstance(pending, SchupfenPending):
            action = SchupfenPass(*(slot_to_card(c) for c in code[1:4]))
            if learner(seat):
                step = take(seat, "schupfen", state, private)
                assert [int(i) for i in step.intent_index] == list(code[1:4])
                assert step.legal_mask.tolist() == [any(card_slot(c) == k for c in private.hand)
                                                     for k in range(56)]
            state, done, _ = windows.apply(state, action, actor, window)
            continue
        by_code = {trace.encode(a): a for a in legal_actions_for(private)}
        assert code in by_code
        action = by_code[code]
        if isinstance(pending, MahjongWishPending):
            if learner(seat):
                step = take(seat, "wish", state, private)
                assert _wish_rank_for_index(step.intent_index) == action.rank
        elif isinstance(pending, DragonGivePending):
            if learner(seat):
                step = take(seat, "dragon", state, private)
                assert _dragon_give_for_index(step.intent_index, pending.winner) == action
        else:
            forced = not window and len(legal_actions(state)) == 1
            if learner(seat) and not forced:
                step = take(seat, "play", state, private, window)
                legal = {}
                for a in legal_actions_for(private):
                    try:  # as `act_play_batch`: shapes outside Action Space v1 are skipped
                        legal.setdefault(play_intent_index(a), []).append(a)
                    except ValueError:
                        pass
                assert sorted(np.nonzero(step.legal_mask.numpy())[0].tolist()) == sorted(legal)
                assert play_intent_index(action) == step.intent_index
                cost = resolution_cost_fn(private.hand)
                assert cost(action) == min(cost(a) for a in legal[step.intent_index])
            if (not isinstance(action, Pass) and seat not in asked):
                asked.add(seat)
                if seat not in grand:
                    called = called_tichu[seat]
                    if learner(seat):
                        assert take(seat, "tichu", state, private).intent_index == int(called)
                    if called:
                        callers = frozenset(state.public.tichu_callers | {seat})
                        state = replace(state, public=replace(state.public, tichu_callers=callers))
        state, done, _ = windows.apply(state, action, actor, window)
    assert done
    assert all(not s for s in steps.values()), "steps Rust recorded that Python would not"
    start, end = pos.state.public.scores, state.public.scores
    return (end[learner_team] - start[learner_team]) - (end[1 - learner_team] - start[1 - learner_team])


@pytest.mark.parametrize("team", [0, 1])
def test_every_recorded_step_is_the_move_rust_played(team):
    pos = generate_full_position_pool(seed=40 + team, n=150)
    keep = []
    trajs = collect_rollout_rust(pos, _policy(team), opponent_policy=_policy(7),
                                 learner_team=team, keep_table=keep)
    by_round = [dict() for _ in pos]
    for k, t in enumerate(trajs):
        by_round[k // 2][t.seat] = t
    kinds = set()
    for i, p in enumerate(pos):
        kinds |= {s.decision_type for t in by_round[i].values() for s in t.steps}
        diff = _replay_against_steps(keep[0].log(i), p, by_round[i], team)
        assert all(t.reward == diff for t in by_round[i].values())
    assert kinds == {"grand", "schupfen", "tichu", "play", "wish", "dragon"}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_nets_on_the_gpu_sample_there_and_still_record_rust_moves():
    from tichu_training.ppo.on_device import OnDevice
    pol = _policy(3)
    for name in ("play_model", "schupfen_model", "critic"):
        setattr(pol, name, OnDevice(getattr(pol, name), "cuda"))
    pol.call_models = {k: OnDevice(m, "cuda") for k, m in pol.call_models.items()}
    pos = generate_full_position_pool(seed=77, n=60)
    keep = []
    trajs = collect_rollout_rust(pos, pol, learner_team=0, keep_table=keep)
    by_round = [dict() for _ in pos]
    for k, t in enumerate(trajs):
        by_round[k // 2][t.seat] = t
    for i, p in enumerate(pos):
        diff = _replay_against_steps(keep[0].log(i), p, by_round[i], 0)
        assert all(t.reward == diff for t in by_round[i].values())
