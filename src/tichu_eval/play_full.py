"""Full-strength single-Round runner.

Drives one Round through the complete product stack — Grand-Tichu Call ->
Schupfen -> Tichu Call -> Play -> Wish -> Dragon — from a pre-Schupfen
deal-time `GameState`, and reports the team score deltas plus the Call-bonus
component. See ADR-0025.

The engine does not drive the two Call Decisions (it only reads
`tichu_callers` / `grand_tichu_callers` at `_finalise_round`), so this runner
orchestrates them out-of-band and injects the callers into the state. Agents
without a `should_call` method (the Baseline Agents) decline every Call, the
same convention the inference service uses.
"""

from dataclasses import replace
from typing import NamedTuple, Sequence

from tichu_engine.combinations import FourOfAKindBomb, StraightFlushBomb
from tichu_engine.engine import step
from tichu_engine.legality import (
    BombInterrupt, Pass, _cards_in, bomb_window_queue, legal_actions,
)
from tichu_engine.state import (
    DragonGivePending,
    GameState,
    MahjongWishPending,
    PublicState,
    SchupfenPending,
    Trick,
)
from tichu_ml.agent import Agent


_MAX_STEPS = 10_000  # safety net against an infinite-loop bug.

_BOMB_TYPES = (FourOfAKindBomb, StraightFlushBomb)


class RoundTelemetry(NamedTuple):
    """Per-seat behavioral record for one Full-strength Round (see ADR-0025).

    All four-tuples are indexed by absolute seat 0..3. Rates / success flags are
    not pre-computed here — the aggregator derives them from these raw counts so
    the round record stays a pure observation. Captured only when
    `play_full_round(..., collect_telemetry=True)`; the Tournament hot path leaves
    it off and pays nothing.
    """

    grand_called: tuple[bool, bool, bool, bool]
    tichu_called: tuple[bool, bool, bool, bool]
    first_out: int | None
    out_order: tuple[int, ...]            # full order, captured before finalise resets it
    bombs_played: tuple[int, int, int, int]
    bomb_legal_decisions: tuple[int, int, int, int]   # Play decisions where a bomb was legal
    tricks_won: tuple[int, int, int, int]
    tricks_total: int                     # total tricks resolved this Round (denominator)
    # Caller passivity: a Tichu/Grand-Tichu caller, following an OPPONENT's top,
    # with a legal beating play available. `_opps` counts those situations;
    # `_passes` counts how many it ceded by Passing. High ratio = a caller that
    # fails to press its lead (jeopardising the call). See decision-tape flag.
    caller_pass_opportunities: tuple[int, int, int, int]
    caller_pass_events: tuple[int, int, int, int]
    # Sharpest, least-ambiguous subset: caller passivity where a BOMB was legal
    # (almost never a reason to cede). Defaulted so older constructions still build.
    caller_pass_bomb_opportunities: tuple[int, int, int, int] = (0, 0, 0, 0)
    caller_pass_bomb_events: tuple[int, int, int, int] = (0, 0, 0, 0)
    # Partner steal: this seat is following its own PARTNER's top (same team, the
    # partner currently holds the Trick — recall `Trick.leader` IS the current
    # winner) with a legal beating play available. `_opportunities` counts those
    # situations; `_events` counts how many it OVERTOOK (played a non-Pass beat)
    # rather than ceding to let the partner win. The `_caller_` subset restricts to
    # partner having called Tichu/Grand — the near-pure blunder of stealing a
    # calling partner's winning Trick.
    partner_steal_opportunities: tuple[int, int, int, int] = (0, 0, 0, 0)
    partner_steal_events: tuple[int, int, int, int] = (0, 0, 0, 0)
    partner_steal_caller_opportunities: tuple[int, int, int, int] = (0, 0, 0, 0)
    partner_steal_caller_events: tuple[int, int, int, int] = (0, 0, 0, 0)


class FullRoundResult(NamedTuple):
    total: tuple[int, int]
    call_bonus: tuple[int, int]
    telemetry: RoundTelemetry | None = None


def play_full_round(
    agents: Sequence[Agent],
    start_state: GameState,
    grand_prefixes: Sequence[frozenset],
    *,
    collect_telemetry: bool = False,
    observer=None,
    state_observer=None,
    decision_observer=None,
) -> FullRoundResult:
    """`observer`, if given, is called `observer(seat, private_state, action)` at
    every Play Decision (pending_decision is None) right after the agent chooses,
    before the engine steps — the hook decision-tape tooling uses to record the
    agent's ranked alternatives. Pure side-channel; does not affect play.

    `state_observer`, if given, is called `state_observer(seat, game_state, action)`
    at the same point with the full **GameState** (all four hands) — the
    perfect-information hook the Perfect-Info Critic collector needs (ADR-0033).
    `game_state.private_view(seat)` reproduces what `observer` sees.

    `decision_observer`, if given, is called `decision_observer(seat, kind,
    game_state, action)` for **every one of the 6 Decisions** — `kind` is one of
    `DECISION_KINDS` — with the full GameState the Decision was taken in and the
    chosen Action (a bool for the two Calls). The Grand-Tichu Call reports the
    synthetic `(8,8,8,8)` state it is asked on; the Tichu Call reports the state of
    the Play it is attached to. The Behavioral Drift Benchmark's recorder hook;
    pure side-channel."""
    if len(agents) != 4:
        raise ValueError(f"expected 4 agents (one per seat), got {len(agents)}")
    initial_scores = start_state.public.scores

    grand_callers = _ask_grand(agents, grand_prefixes, decision_observer)
    tichu_callers: set[int] = set()
    state = _with_callers(start_state, grand=grand_callers)

    # Telemetry accumulators — touched only when `collect_telemetry`. Kept as
    # plain lists so the no-telemetry path adds nothing but four unused refs.
    bombs_played = [0, 0, 0, 0]
    bomb_legal_decisions = [0, 0, 0, 0]
    tricks_won = [0, 0, 0, 0]
    tricks_total = 0
    caller_pass_opportunities = [0, 0, 0, 0]
    caller_pass_events = [0, 0, 0, 0]
    caller_pass_bomb_opportunities = [0, 0, 0, 0]
    caller_pass_bomb_events = [0, 0, 0, 0]
    partner_steal_opportunities = [0, 0, 0, 0]
    partner_steal_events = [0, 0, 0, 0]
    partner_steal_caller_opportunities = [0, 0, 0, 0]
    partner_steal_caller_events = [0, 0, 0, 0]
    last_out_order: tuple[int, ...] = ()

    asked_tichu: set[int] = set()
    round_started: set[int] = set()
    first_out: int | None = None
    done = False
    window_queue: list[int] = []
    for _ in range(_MAX_STEPS):
        if done:
            break
        # A queued Bomb Window seat (ADR-0045) is asked before the seat on turn.
        in_window = bool(window_queue)
        actor = window_queue.pop(0) if in_window else state.public.current_player
        private = state.private_view(actor)
        # Run-time policy adaptation hook (ADR-0036): fire `on_round_start` once
        # per seat, at its first Play Decision, before it acts. Duck-typed and
        # off by default — agents without the method (every existing Agent) are
        # untouched, so the eval path stays byte-identical.
        if state.public.pending_decision is None and not in_window and actor not in round_started:
            round_started.add(actor)
            # Oracle variant (diagnostic, ADR-0036) gets the full GameState; the
            # normal hook gets only the seat's info-set. Oracle takes precedence.
            oracle = getattr(agents[actor], "on_round_start_oracle", None)
            if oracle is not None:
                oracle(state)
            else:
                hook = getattr(agents[actor], "on_round_start", None)
                if hook is not None:
                    hook(private)
        # Telemetry probes computed before the agent acts (one legal_actions scan
        # shared by both). Only on a normal Play decision (no pending).
        passivity_opp = False
        passivity_bomb = False
        steal_opp = False
        steal_caller = False
        if collect_telemetry and state.public.pending_decision is None and not in_window:
            legal = legal_actions(state)
            has_bomb = any(isinstance(a, _BOMB_TYPES) for a in legal)
            if has_bomb:
                bomb_legal_decisions[actor] += 1
            has_beat = any(not isinstance(a, Pass) for a in legal)
            # `Trick.leader` IS the current winner (reassigned on every play), so
            # `leader` below is whoever currently holds the Trick.
            leader = state.public.trick.leader
            following = leader is not None and leader != actor
            # Caller passivity: this seat called Tichu/Grand, is FOLLOWING an
            # opponent's top (different team), and has a legal beating play.
            if (
                (actor in grand_callers or actor in tichu_callers)
                and following
                and (leader % 2) != (actor % 2)
                and has_beat
            ):
                caller_pass_opportunities[actor] += 1
                passivity_opp = True
                if has_bomb:
                    caller_pass_bomb_opportunities[actor] += 1
                    passivity_bomb = True
            # Partner steal (mirror): following the PARTNER's top (same team) with
            # a legal beat — the chance to wrongly overtake a winning partner.
            if following and (leader % 2) == (actor % 2) and has_beat:
                partner_steal_opportunities[actor] += 1
                steal_opp = True
                if leader in grand_callers or leader in tichu_callers:
                    partner_steal_caller_opportunities[actor] += 1
                    steal_caller = True
        action = agents[actor].act(private)
        if collect_telemetry:
            if isinstance(action, _BOMB_TYPES):
                bombs_played[actor] += 1
            if isinstance(action, Pass):
                if passivity_opp:
                    caller_pass_events[actor] += 1
                if passivity_bomb:
                    caller_pass_bomb_events[actor] += 1
            else:  # a non-Pass beat == overtaking whoever currently holds the Trick
                if steal_opp:
                    partner_steal_events[actor] += 1
                if steal_caller:
                    partner_steal_caller_events[actor] += 1
        if decision_observer is not None:
            kind = "bomb_window" if in_window else _decision_kind(state.public.pending_decision)
            decision_observer(actor, kind, state, action)
        # `observer` / `state_observer` see on-turn Play Decisions only.
        if observer is not None and state.public.pending_decision is None and not in_window:
            observer(actor, private, action)
        if state_observer is not None and state.public.pending_decision is None and not in_window:
            state_observer(actor, state, action)
        # Tichu Call: asked once per seat, at its first non-Pass Play state
        # (ADR-0018). Skipped for Grand-Tichu callers (grand supersedes tichu).
        if (
            state.public.pending_decision is None
            and not isinstance(action, Pass)
            and actor not in asked_tichu
            and actor not in grand_callers
        ):
            asked_tichu.add(actor)
            called = _calls(agents[actor], private, "tichu")
            if decision_observer is not None:
                decision_observer(actor, "tichu", state, called)
            if called:
                tichu_callers.add(actor)
                state = _with_callers(state, tichu=frozenset(tichu_callers))
        if in_window and isinstance(action, Pass):
            continue  # a declined Bomb Window changes nothing
        # Does this Play empty the actor's Hand? Needed because the step that
        # ends the Round also runs `_finalise_round`, which resets `out_order` —
        # so the Round-ending finisher never appears in any post-step state.
        goes_out = (
            collect_telemetry
            and state.public.pending_decision is None
            and not isinstance(action, Pass)
            and len(state.hands[actor]) == len(
                _cards_in(action.bomb if isinstance(action, BombInterrupt) else action))
        )
        state, _, done, info = step(state, action)
        if not done:
            window_queue = list(bomb_window_queue(state, action, actor))
        if first_out is None and state.public.out_order:
            first_out = state.public.out_order[0]
        if collect_telemetry:
            if "trick_winner" in info:
                tricks_won[info["trick_winner"]] += 1
                tricks_total += 1
            # out_order is reset to () by _finalise_round; keep the last
            # non-empty value, and append the finisher whose Play ended the
            # Round (absent from every post-step state), so a Slam records both
            # partners and a played-out Round all three finishers.
            if state.public.out_order:
                last_out_order = state.public.out_order
            elif goes_out and actor not in last_out_order:
                last_out_order = last_out_order + (actor,)
    else:
        raise RuntimeError(
            f"play_full_round exceeded {_MAX_STEPS} steps without resolving — "
            "likely an infinite loop in agent or engine."
        )

    final = state.public.scores
    total = (final[0] - initial_scores[0], final[1] - initial_scores[1])
    call_bonus = _call_bonus(grand_callers, frozenset(tichu_callers), first_out)
    telemetry = None
    if collect_telemetry:
        telemetry = RoundTelemetry(
            grand_called=tuple(s in grand_callers for s in range(4)),  # type: ignore[arg-type]
            tichu_called=tuple(s in tichu_callers for s in range(4)),  # type: ignore[arg-type]
            first_out=first_out,
            out_order=last_out_order,
            bombs_played=tuple(bombs_played),  # type: ignore[arg-type]
            bomb_legal_decisions=tuple(bomb_legal_decisions),  # type: ignore[arg-type]
            tricks_won=tuple(tricks_won),  # type: ignore[arg-type]
            tricks_total=tricks_total,
            caller_pass_opportunities=tuple(caller_pass_opportunities),  # type: ignore[arg-type]
            caller_pass_events=tuple(caller_pass_events),  # type: ignore[arg-type]
            caller_pass_bomb_opportunities=tuple(caller_pass_bomb_opportunities),  # type: ignore[arg-type]
            caller_pass_bomb_events=tuple(caller_pass_bomb_events),  # type: ignore[arg-type]
            partner_steal_opportunities=tuple(partner_steal_opportunities),  # type: ignore[arg-type]
            partner_steal_events=tuple(partner_steal_events),  # type: ignore[arg-type]
            partner_steal_caller_opportunities=tuple(partner_steal_caller_opportunities),  # type: ignore[arg-type]
            partner_steal_caller_events=tuple(partner_steal_caller_events),  # type: ignore[arg-type]
        )
    return FullRoundResult(total=total, call_bonus=call_bonus, telemetry=telemetry)


def _ask_grand(
    agents: Sequence[Agent], grand_prefixes: Sequence[frozenset], decision_observer=None
) -> frozenset[int]:
    """Ask each seat for a Grand-Tichu Call on its synthetic (8,8,8,8) deal-time
    state, in seat order, each seeing the Grand callers asked before it — as the
    live client does. That is what lets MLAgent decline a grand over its
    partner's. `current_player` is the asked seat: at v8 the Seat To Act at the
    Grand Tichu decision is "me" (ADR-0046 point 2)."""
    hands = tuple(frozenset(p) for p in grand_prefixes)
    base = PublicState(
        current_player=0,
        hand_sizes=tuple(len(h) for h in hands),
        scores=(0, 0),
        trick=Trick.empty(),
    )
    callers: set[int] = set()
    for seat in range(4):
        grand_state = GameState(
            hands=hands,
            public=replace(base, current_player=seat,
                           grand_tichu_callers=frozenset(callers)),
        )
        called = _calls(agents[seat], grand_state.private_view(seat), "grand")
        if decision_observer is not None:
            decision_observer(seat, "grand", grand_state, called)
        if called:
            callers.add(seat)
    return frozenset(callers)


# The 6 Decisions, as `decision_observer` names them.
# "bomb_window": an out-of-turn chance to bomb (ADR-0045) — its own Decision, not a
# "play" (a bomb on one's own turn is a Play), though the play head answers it.
DECISION_KINDS = ("grand", "schupfen", "tichu", "play", "bomb_window", "wish", "dragon")


def _decision_kind(pending) -> str:
    """Which Decision an `act` call answers, from the pending decision it faced."""
    if pending is None:
        return "play"
    if isinstance(pending, SchupfenPending):
        return "schupfen"
    if isinstance(pending, MahjongWishPending):
        return "wish"
    if isinstance(pending, DragonGivePending):
        return "dragon"
    raise TypeError(f"unknown pending decision {pending!r}")


def _calls(agent: Agent, private_state, kind: str) -> bool:
    should_call = getattr(agent, "should_call", None)
    return bool(should_call(private_state, kind)) if should_call else False


def _with_callers(state: GameState, *, grand=None, tichu=None) -> GameState:
    kw: dict = {}
    if grand is not None:
        kw["grand_tichu_callers"] = frozenset(grand)
    if tichu is not None:
        kw["tichu_callers"] = frozenset(tichu)
    return GameState(hands=state.hands, public=replace(state.public, **kw))


def _call_bonus(
    grand_callers: frozenset[int], tichu_callers: frozenset[int], first_out: int | None
) -> tuple[int, int]:
    """The +/-100 (Tichu) and +/-200 (Grand-Tichu) effect on each team — exactly
    `_finalise_round`'s caller loop, computed from the first-out player."""
    bonus = [0, 0]
    for caller in tichu_callers:
        bonus[caller % 2] += 100 if caller == first_out else -100
    for caller in grand_callers:
        bonus[caller % 2] += 200 if caller == first_out else -200
    return (bonus[0], bonus[1])
