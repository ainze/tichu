"""Train/serve parity harness (review note 2026-12-05, Step 2).

Every train/serve mismatch found so far (the S1 Schupfen wipe, the S2 Pass bit,
`team_scores`, the Schupfen `current_player` pin, starter-as-leader) had the same
shape: two code paths built the model's input for the same game moment, and
nothing compared them. This module compares them at every decision of seeded
rounds.

Two checks per decision:

1. **Driver state vs a shadow engine.** The driver's decision stream (who was
   asked what, and what they answered) is replayed with engine primitives only
   (`step`, `final_pass_window`, `bomb_window_queue`, `grand_tichu_decision_state`)
   and the rules this module writes out itself: who is asked next, when the Tichu
   call is asked, how a call is recorded. The state the driver handed the
   decision must equal the shadow's. This is what catches a driver that rebuilds
   its state wrongly (S1), asks the wrong seat, or skips a moment.
2. **Training input vs served input.** The tensors the training nets were fed
   (captured by forward pre-hooks) must equal what `MLAgent` feeds the same nets
   for the shadow state after a JSON wire round trip through the strict codec.
   This catches skews in featurization, trunk masks (S2), server-side seat pins
   (S6), the wire's score convention and the trick encoding.

The wire leg here exercises the PYTHON codec only. Website-produced bodies are
checked by `check_wire_body`, which needs no engine.

`run_rollout_parity` drives the co-train rollout (`collect_rollout`);
`check_driver_events` takes any driver's event stream, e.g. `play_full_round`'s
`decision_observer`.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Sequence

import torch

from tichu_engine.engine import final_pass_window, step
from tichu_engine.legality import (
    PASS, BombInterrupt, Pass, bomb_window_queue, is_bomb_window_seat, legal_actions_for,
)
from tichu_engine.state import (
    DragonGivePending,
    GameState,
    MahjongWishPending,
    SchupfenPending,
    grand_tichu_decision_state,
)
from tichu_inference.codec import private_state_from_json, private_state_to_json

# Decision kinds, as `play_full.DECISION_KINDS` names them, plus the split of
# Bomb Windows into the two ADR moments.
KINDS = ("grand", "schupfen", "tichu", "play", "bomb_window", "wish", "dragon")


@dataclass
class Event:
    """One decision a driver asked for. `answer` is the action, or the call bool."""

    kind: str
    seat: int
    state: GameState
    answer: Any
    # Tensors fed to the training net for this decision: (net, features, skill,
    # mask-or-None), rows already sliced to this decision. None for drivers that
    # do not run training nets (play_full).
    net_input: tuple | None = None


@dataclass
class Mismatch:
    category: str      # "actor", "driver_state", "net_input", "wire", "stream"
    event_index: int
    kind: str
    seat: int
    detail: str

    def __str__(self) -> str:
        return (f"[{self.category}] event {self.event_index} {self.kind} "
                f"seat {self.seat}: {self.detail}")


@dataclass
class ParityReport:
    mismatches: list[Mismatch] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)  # decisions checked per kind
    closing_windows: int = 0

    def extend(self, other: "ParityReport") -> None:
        self.mismatches += other.mismatches
        self.counts.update(other.counts)
        self.closing_windows += other.closing_windows

    @property
    def ok(self) -> bool:
        return not self.mismatches

    def categories(self) -> Counter:
        return Counter(m.category for m in self.mismatches)

    def summary(self) -> str:
        lines = [f"decisions checked: {dict(self.counts)}; closing windows: "
                 f"{self.closing_windows}; mismatches: {len(self.mismatches)} "
                 f"{dict(self.categories())}"]
        lines += [f"  {m}" for m in self.mismatches[:20]]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 1. Shadow engine
# ---------------------------------------------------------------------------

def _state_diff(got: GameState, want: GameState) -> str:
    if got.hands != want.hands:
        return "hands differ"
    if got.schupfen_received != want.schupfen_received:
        return f"schupfen_received {got.schupfen_received} != {want.schupfen_received}"
    for name in want.public.__dataclass_fields__:
        a, b = getattr(got.public, name), getattr(want.public, name)
        if a != b:
            return f"public.{name}: {a!r} != {b!r}"[:400]
    return "states differ (non-public field)"


def check_driver_events(
    start: GameState, grand_prefixes: Sequence[frozenset], events: Sequence[Event],
) -> tuple[ParityReport, list[GameState]]:
    """Replay a driver's `events` for one round from `start` (the post-deal,
    pre-Schupfen state) on a shadow engine, and report every place the driver
    asked a different seat, or handed the decision a different state.

    Returns the report and, per event, the shadow's state for it (the reference
    the serving leg featurizes). Stops at the first actor or state mismatch:
    after one, the streams no longer line up."""
    report = ParityReport()
    expected_states: list[GameState] = []
    start_scores = start.public.scores_at_round_start
    i = 0

    def bad(category, ev, detail):
        report.mismatches.append(Mismatch(category, i, ev.kind, ev.seat, detail))

    # Grand Tichu: seats in order, each seeing the callers before it. A seat whose
    # partner already called may be skipped (the rollout) or asked (play_full,
    # the website); asked, it must decline (`MLAgent.should_call` refuses).
    callers: set[int] = set()
    for seat in range(4):
        if (seat + 2) % 4 in callers:
            if i < len(events) and events[i].kind == "grand" and events[i].seat == seat:
                if events[i].answer:
                    bad("stream", events[i], "called Grand over the partner's Grand")
                    return report, expected_states
                expected_states.append(events[i].state)
                i += 1
            continue
        if i >= len(events) or events[i].kind != "grand":
            ev = events[i] if i < len(events) else Event("end", -1, start, None)
            bad("actor", ev, f"expected the Grand Tichu ask of seat {seat}")
            return report, expected_states
        ev = events[i]
        want = grand_tichu_decision_state(
            grand_prefixes, seat, grand_tichu_callers=frozenset(callers),
            start_scores=start_scores)
        if ev.seat != seat:
            bad("actor", ev, f"expected seat {seat}")
            return report, expected_states
        if ev.state != want:
            bad("driver_state", ev, _state_diff(ev.state, want))
            return report, expected_states
        expected_states.append(want)
        report.counts["grand"] += 1
        if ev.answer:
            callers.add(seat)
        i += 1

    state = replace(start, public=replace(start.public, grand_tichu_callers=frozenset(callers)))
    asked_tichu: set[int] = set()
    queue: list[int] = []          # window seats still to ask, in order
    resume: GameState | None = None  # the state to step a declined closing Pass on
    done = False

    def apply_play(state, action, actor):
        state, _, done, _ = step(state, action)
        return state, done, ([] if done else list(bomb_window_queue(state, action, actor)))

    while i < len(events):
        ev = events[i]
        if done:
            bad("stream", ev, "decision after the round ended")
            return report, expected_states
        pending = state.public.pending_decision
        in_window = bool(queue)
        want_seat = queue[0] if in_window else state.public.current_player
        if in_window:
            want_kind = "bomb_window"
        elif pending is None:
            want_kind = "play"
        elif isinstance(pending, SchupfenPending):
            want_kind = "schupfen"
        elif isinstance(pending, MahjongWishPending):
            want_kind = "wish"
        elif isinstance(pending, DragonGivePending):
            want_kind = "dragon"
        else:
            want_kind = type(pending).__name__
        if ev.kind != want_kind or ev.seat != want_seat:
            bad("actor", ev, f"expected {want_kind} by seat {want_seat}")
            return report, expected_states
        if ev.state != state:
            bad("driver_state", ev, _state_diff(ev.state, state))
            return report, expected_states
        expected_states.append(state)
        report.counts[ev.kind] += 1
        if in_window and resume is not None:
            report.closing_windows += 1
        action = ev.answer
        i += 1

        # Tichu: asked once per seat, after it chose its first non-Pass Play and
        # before that Play is applied (ADR-0018); never of a Grand caller.
        if (ev.kind in ("play", "bomb_window") and not isinstance(action, Pass)
                and ev.seat not in asked_tichu):
            asked_tichu.add(ev.seat)
            if ev.seat not in state.public.grand_tichu_callers:
                if i >= len(events) or events[i].kind != "tichu" or events[i].seat != ev.seat:
                    nxt = events[i] if i < len(events) else Event("end", -1, state, None)
                    bad("actor", nxt, f"expected the Tichu ask of seat {ev.seat}")
                    return report, expected_states
                tev = events[i]
                if tev.state != state:
                    bad("driver_state", tev, _state_diff(tev.state, state))
                    return report, expected_states
                expected_states.append(state)
                report.counts["tichu"] += 1
                if tev.answer:
                    state = replace(state, public=replace(
                        state.public,
                        tichu_callers=frozenset(state.public.tichu_callers | {ev.seat})))
                i += 1

        if in_window:
            queue.pop(0)
            if isinstance(action, Pass):
                if not queue and resume is not None:  # every seat declined
                    state, done, queue = apply_play(resume, PASS, resume.public.current_player)
                    queue, resume = [], None
                continue
            if not isinstance(action, BombInterrupt):
                bad("stream", ev, f"window answer {action!r} is neither Pass nor a bomb")
                return report, expected_states
            resume = None
            state, done, queue = apply_play(state, action, ev.seat)
            continue
        if isinstance(action, Pass) and pending is None:
            window = final_pass_window(state)
            if window is not None:  # ADR-0047: ask before the closing Pass resolves
                resume, (state, seats) = state, window
                queue = list(seats)
                continue
        state, done, queue = apply_play(state, action, ev.seat)

    if not done:
        report.mismatches.append(Mismatch(
            "stream", i, "end", -1, "event stream ended before the round did"))
    return report, expected_states


# ---------------------------------------------------------------------------
# 2. Served input, through the wire
# ---------------------------------------------------------------------------

class _InputSpy:
    """Forward pre-hooks recording every input tensor tuple fed to the nets."""

    def __init__(self, nets: dict[str, torch.nn.Module]) -> None:
        self.calls: list[tuple[str, tuple]] = []
        self._handles = [
            net.register_forward_pre_hook(self._hook(name)) for name, net in nets.items()
        ]

    def _hook(self, name):
        def hook(_module, args):
            self.calls.append((name, tuple(a.detach().clone() for a in args)))
        return hook

    def take(self) -> list[tuple[str, tuple]]:
        calls, self.calls = self.calls, []
        return calls

    def close(self) -> None:
        for h in self._handles:
            h.remove()


def wire_round_trip(private_state):
    """Encode, serialise, parse and strictly decode, as `/act` and `/call` do."""
    body = json.loads(json.dumps(private_state_to_json(private_state)))
    return private_state_from_json(body, require_v7=True, require_v8=True)


def _served_input(agent, spy: _InputSpy, kind: str, private_state):
    spy.take()
    if kind in ("grand", "tichu"):
        agent.should_call(private_state, kind)
    else:
        agent.act(private_state)
    calls = spy.take()
    return calls[0] if calls else None


def compare_net_inputs(
    events: Sequence[Event], shadow_states: Sequence[GameState], agent, spy: _InputSpy,
    report: ParityReport, *, offset: int = 0,
) -> None:
    """For each event with a captured training input, compute the served input on
    the shadow state's private view after the wire round trip and compare."""
    for k, (ev, shadow) in enumerate(zip(events, shadow_states)):
        if ev.net_input is None:
            continue
        idx = offset + k
        try:
            ps = wire_round_trip(shadow.private_view(ev.seat))
        except (ValueError, KeyError) as exc:
            report.mismatches.append(Mismatch("wire", idx, ev.kind, ev.seat, str(exc)[:300]))
            continue
        served = _served_input(agent, spy, ev.kind, ps)
        net, *train = ev.net_input
        if served is None and ev.kind == "play" and len(legal_actions_for(ps)) == 1:
            report.counts["forced_play_skipped"] += 1  # serving answers it without the net
            continue
        if served is None:
            report.mismatches.append(Mismatch(
                "net_input", idx, ev.kind, ev.seat, f"serving ran no net (training ran {net})"))
            continue
        s_net, s_args = served
        if s_net != net:
            report.mismatches.append(Mismatch(
                "net_input", idx, ev.kind, ev.seat, f"serving ran {s_net}, training ran {net}"))
            continue
        for name, t, s in zip(("features", "skill", "mask"), train, list(s_args) + [None] * 3):
            if t is None and s is None:
                continue
            if t is None or s is None or t.shape != s[0].shape or not torch.equal(
                    t.to(s.dtype), s[0]):
                if t is not None and s is not None and t.shape == s[0].shape:
                    diff = (t.to(s.dtype) != s[0]).nonzero().flatten().tolist()
                    detail = f"{name} differ at {len(diff)} dims, first {diff[:8]}"
                else:
                    detail = f"{name}: training {None if t is None else tuple(t.shape)}, " \
                             f"served {None if s is None else tuple(s[0].shape)}"
                report.mismatches.append(Mismatch("net_input", idx, ev.kind, ev.seat, detail))
                break


# ---------------------------------------------------------------------------
# The co-train rollout leg
# ---------------------------------------------------------------------------

class _RecordingPolicy:
    """Wraps a `BatchedCoTrainPolicy`, recording each decision it is asked with
    the tensors its nets were fed. Rows of a batched forward map 1:1 to the
    batch's decisions."""

    def __init__(self, inner, spy: _InputSpy) -> None:
        self._inner = inner
        self._spy = spy
        self.events: list[Event] = []
        for name in ("act_schupfen_batch", "act_wish_batch", "act_dragon_batch"):
            if getattr(inner, name, None) is None:
                raise ValueError(f"parity needs a policy with {name} (train_wish/train_dragon on)")

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def _record(self, kind_of, net_name, decisions, choices, answer_of):
        calls = [c for c in self._spy.take() if c[0] == net_name]
        if len(calls) != 1:
            raise RuntimeError(f"expected one {net_name} forward, saw {len(calls)}")
        args = calls[0][1]
        for row, ((seat, _ps, gs), choice) in enumerate(zip(decisions, choices)):
            tensors = tuple(a[row] for a in args) + (None,) * (3 - len(args))
            self.events.append(Event(kind_of(seat, gs), seat, gs, answer_of(choice),
                                     (net_name, *tensors)))
        return choices

    def act_play_batch(self, decisions):
        self._spy.take()
        choices = self._inner.act_play_batch(decisions)
        return self._record(
            lambda seat, gs: "bomb_window" if is_bomb_window_seat(gs.public, seat) else "play",
            "play", decisions, choices, lambda c: c.concrete_action)

    def act_schupfen_batch(self, decisions):
        self._spy.take()
        return self._record(lambda s, g: "schupfen", "schupfen", decisions,
                            self._inner.act_schupfen_batch(decisions),
                            lambda c: c.concrete_action)

    def act_wish_batch(self, decisions):
        self._spy.take()
        return self._record(lambda s, g: "wish", "play", decisions,
                            self._inner.act_wish_batch(decisions),
                            lambda c: c.concrete_action)

    def act_dragon_batch(self, decisions):
        self._spy.take()
        return self._record(lambda s, g: "dragon", "play", decisions,
                            self._inner.act_dragon_batch(decisions),
                            lambda c: c.concrete_action)

    def act_call_batch(self, kind, decisions):
        self._spy.take()
        return self._record(lambda s, g: kind, kind, decisions,
                            self._inner.act_call_batch(kind, decisions),
                            lambda c: bool(c.called))


def run_rollout_parity(positions, policy) -> ParityReport:
    """Play each Full Starting Position through `collect_rollout` with `policy`
    on all four seats, and check every decision on both legs.

    `policy` must be a `BatchedCoTrainPolicy` with wish and dragon on, so no
    decision falls through to an inline agent the harness cannot see. Forced
    plays are not skipped, so the stream is complete."""
    from tichu_inference.ml_agent import MLAgent
    from tichu_training.ppo.rollout import collect_rollout

    nets = {"play": policy.play_model, "schupfen": policy.schupfen_model,
            "tichu": policy.call_models["tichu"], "grand": policy.call_models["grand"]}
    spy = _InputSpy(nets)
    agent = MLAgent.from_loaded(
        policy.play_model, schupfen=policy.schupfen_model,
        tichu_call=policy.call_models["tichu"], grand_call=policy.call_models["grand"],
        uses_legal_mask=bool(getattr(policy.play_model, "use_legal_mask", False)),
        skill_decile=policy._skill,
    )
    report = ParityReport()
    try:
        for pos in positions:
            rec = _RecordingPolicy(policy, spy)
            collect_rollout([pos], rec, opponent_policy=rec, learner_team=0,
                            skip_forced_play=False)
            sub, shadow_states = check_driver_events(pos.state, pos.grand_prefixes, rec.events)
            compare_net_inputs(rec.events, shadow_states, agent, spy, sub)
            report.extend(sub)
    finally:
        spy.close()
    return report


def with_start_scores(positions, scores: tuple[int, int]):
    """The positions with a non-zero game score at round start, so the wire's
    round-start `scores` convention is exercised (at (0, 0) it is invisible)."""
    return [replace(p, state=replace(p.state, public=replace(p.state.public, scores=scores)))
            for p in positions]


# ---------------------------------------------------------------------------
# Wire bodies produced by a client (no engine needed)
# ---------------------------------------------------------------------------

def check_wire_body(body: dict, *, strict: bool = True) -> list[str]:
    """Findings for one `/act` or `/call` request body a client sent: strict
    decode, and invariants any honest encoder keeps. Empty list = clean."""
    findings: list[str] = []
    ps_blob = body.get("private_state", body)
    try:
        ps = private_state_from_json(ps_blob, require_v7=strict, require_v8=strict)
    except (ValueError, KeyError) as exc:
        findings.append(f"decode: {str(exc)[:160]}")
        try:
            ps = private_state_from_json(ps_blob)
        except (ValueError, KeyError) as exc2:
            return findings + [f"lenient decode: {exc2}"]
    pub = ps.public
    trick = pub.trick
    if trick.plays:
        if trick.leader != trick.plays[-1].player:
            findings.append(f"trick.leader {trick.leader} is not the last player "
                            f"{trick.plays[-1].player} (starter-as-leader)")
    elif trick.leader is not None or trick.passes:
        findings.append("empty trick with a leader or passes")
    if trick.leader is not None and trick.leader in trick.passes:
        findings.append("the trick's winner is listed as having passed")
    if len(ps.hand) != pub.hand_sizes[ps.player]:
        findings.append(f"hand has {len(ps.hand)} cards, hand_sizes says "
                        f"{pub.hand_sizes[ps.player]}")
    played = frozenset().union(*pub.played_cards_by_player)
    if ps.hand & played:
        findings.append("cards in hand are also listed as played")
    for p in trick.plays:
        cards = _combo_cards(p.combination)
        if not cards <= pub.played_cards_by_player[p.player]:
            findings.append(f"trick cards of seat {p.player} missing from played_cards_by_player")
            break
    order = pub.rich_history.card_play_order
    if any(order) or played:
        from tichu_engine.card_slots import card_slot
        stamped = {i for i, v in enumerate(order) if v}
        if stamped != {card_slot(c) for c in played}:
            findings.append("rich_history.card_play_order disagrees with played_cards_by_player")
    if pub.mahjong_wish is not None and not 2 <= pub.mahjong_wish <= 14:
        findings.append(f"mahjong_wish {pub.mahjong_wish} out of range")
    if any(n != 8 for n in pub.hand_sizes) and sum(pub.hand_sizes) + len(played) != 56:
        findings.append(f"hand_sizes + played = {sum(pub.hand_sizes) + len(played)}, not 56")
    return findings


def _combo_cards(combo) -> frozenset:
    from tichu_engine.combinations import FullHouse, PairStep
    if isinstance(combo, FullHouse):
        return _combo_cards(combo.triple) | _combo_cards(combo.pair)
    if isinstance(combo, PairStep):
        return frozenset().union(*(_combo_cards(p) for p in combo.pairs))
    if hasattr(combo, "cards"):
        return frozenset(combo.cards)
    if hasattr(combo, "card"):
        return frozenset({combo.card})
    return frozenset(getattr(combo, n) for n in ("a", "b", "c", "d") if hasattr(combo, n))
