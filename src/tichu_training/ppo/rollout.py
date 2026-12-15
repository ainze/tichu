"""Self-play rollout driver for PPO Refine (ADR-0029).

Drives self-play Rounds through the rules engine under an injected play-policy
and emits one `Trajectory` per learner-team seat, each carrying the terminal
`round_outcome` reward (team-relative, call-bonus-inclusive — the bonus is
folded into `scores` by `_finalise_round` when callers are set on the state).

Every Decision a policy implements is routed to it: Play (and Bomb Windows)
always; Schupfen, Calls, the Mahjong Wish and the Dragon give when the policy
exposes `act_schupfen_batch` / `act_call_batch` / `act_wish_batch` /
`act_dragon_batch`. Anything a policy lacks falls back to the frozen per-seat
agent (RuleAgent by default). The driver records steps only for the two
learner-team seats (parameter-shared partner: both are on-policy for the
shared policy; opponents are environment dynamics).

This module is single-game for now; vectorized many-game stepping is a later
slice that preserves this public interface.
"""

from dataclasses import dataclass, field, replace
from typing import NamedTuple, Protocol, Sequence

from tichu_engine.engine import step
from tichu_engine.bomb_windows import BombWindows
from tichu_engine.legality import ConcreteAction, Pass, legal_actions
from tichu_engine.state import (
    DragonGivePending, GameState, MahjongWishPending, SchupfenPending,
    grand_tichu_decision_state,
)
from tichu_ml.agent import Agent
from tichu_ml.rule_agent import RuleAgent

_NUM_PLAYERS = 4
_MAX_STEPS = 10_000  # safety net against an infinite-loop bug.


class PlayChoice(NamedTuple):
    """A play-policy's decision at one Play Decision.

    `concrete_action` is what the engine steps. The remaining fields are the
    PPO bookkeeping the learner records for its own seats; a non-learning policy
    (e.g. a frozen opponent or a deterministic fake) leaves them `None`.
    """

    concrete_action: ConcreteAction
    intent_index: int | None = None
    logprob: float | None = None
    value: float | None = None
    features: object | None = None    # observable featurized state (policy re-forward)
    legal_mask: object | None = None  # legal-Intent mask at this decision
    critic_features: object | None = None  # perfect-info features (asymmetric critic;
    #                                        None => symmetric, value uses `features`)


class SchupfenChoice(NamedTuple):
    """A schupfen-policy's decision at one Schupfen Decision (ADR-0034).

    `concrete_action` is the `SchupfenPass` the engine steps. The rest is the PPO
    bookkeeping recorded for a learner seat: `card_indices` is the sampled
    `(to_next, to_partner, to_previous)` card-slot triple (the without-replacement
    action encoding), `legal_masks` the per-head hand masks. A non-learning policy
    leaves the bookkeeping `None`.
    """

    concrete_action: ConcreteAction
    card_indices: tuple[int, int, int] | None = None
    logprob: float | None = None
    value: float | None = None
    features: object | None = None
    legal_masks: object | None = None
    critic_features: object | None = None


class WishChoice(NamedTuple):
    """A wish-policy's decision at one Mahjong-Wish Decision (ADR-0034 addendum).

    `concrete_action` is the `MahjongWish` the engine steps. The rest is the PPO
    bookkeeping recorded for a learner seat: `intent_index` is the wish-head index
    (0 == decline, 1..13 == ranks 2..14), the action the 14-way wish head emits.
    There is no legal mask — every wish slot is legal during `MahjongWishPending`.
    A non-learning policy leaves the bookkeeping `None`. The wish head lives on the
    play net's trunk (option (a)); the collector treats it as its own decision type."""

    concrete_action: ConcreteAction
    intent_index: int | None = None
    logprob: float | None = None
    value: float | None = None
    features: object | None = None
    critic_features: object | None = None


class DragonChoice(NamedTuple):
    """A policy's decision at one Dragon-give Decision.

    `concrete_action` is the `DragonGive` the engine steps; `intent_index` is the
    2-way `dragon_assignment` head index (0 == the winner's left opponent, 1 ==
    right). No legal mask: both slots are always legal. The head lives on the
    play net's trunk; the collector treats it as its own decision type."""

    concrete_action: ConcreteAction
    intent_index: int | None = None
    logprob: float | None = None
    value: float | None = None
    features: object | None = None
    critic_features: object | None = None


class CallChoice(NamedTuple):
    """A call-policy's decision at one Tichu / Grand-Tichu Call Decision (ADR-0034).

    Calls are injected into the state (the engine does not step them — it reads
    `tichu_callers` / `grand_tichu_callers` at `_finalise_round`), so there is no
    `concrete_action`: `called` is the binary action. The rest is the PPO
    bookkeeping recorded for a learner seat (`called` doubles as the action index:
    1 == call, 0 == skip)."""

    called: bool
    logprob: float | None = None
    value: float | None = None
    features: object | None = None
    critic_features: object | None = None


class RolloutPolicy(Protocol):
    """The policy bundle injected into the driver.

    `act_play_batch` receives all Play Decisions live across the concurrent
    games at one tick — a list of `(seat, private_state, game_state)` — and
    returns one `PlayChoice` per decision, in the same order. The `game_state`
    carries all four hands for an asymmetric Perfect-Info Critic (ADR-0033);
    symmetric policies ignore it. Batching the forward over many games at once
    is the throughput design of ADR-0029.

    A full-stack co-training policy (ADR-0034) MAY additionally implement
    `act_schupfen_batch` (same `(seat, private, game_state)` batch shape,
    returning `SchupfenChoice`s) so its Schupfen Network is driven + recorded;
    a play-only policy omits it and Schupfen falls back to the frozen seat agent.
    """

    def act_play_batch(
        self, decisions: list[tuple[int, object, object]]
    ) -> list[PlayChoice]: ...


class TrajectoryStep(NamedTuple):
    # `intent_index` is an int for Play / Call decisions, or the
    # `(to_next, to_partner, to_previous)` card-slot triple for Schupfen.
    # `decision_type` routes the step to its net + frozen-BC anchor in the update
    # (ADR-0034); it defaults to "play" so existing play records are unchanged.
    intent_index: object | None
    logprob: float | None
    value: float | None
    features: object | None = None
    legal_mask: object | None = None
    critic_features: object | None = None
    decision_type: str = "play"
    # True for a Bomb Window decision (ADR-0045). The update uses it to give the
    # play trunk the bombs-only (served) mask (`policy.trunk_play_masks`).
    bomb_window: bool = False


@dataclass
class Trajectory:
    """One learner-team seat's recorded experience for a single Round."""

    seat: int
    team: int
    reward: float = 0.0
    steps: list[TrajectoryStep] = field(default_factory=list)


@dataclass
class _PlayGroup:
    """One serving model's batched Play Decisions for a single tick."""

    batch: list[tuple[int, object, object]] = field(default_factory=list)  # (seat, private, game_state)
    meta: list = field(default_factory=list)                               # (run, seat) parallel to batch


@dataclass
class _GameRun:
    """Mutable per-game state threaded through the vectorized drive loop."""

    state: GameState
    seat_agents: Sequence[Agent]
    learner_team: int
    initial_scores: tuple[int, int]
    trajs: dict[int, Trajectory]
    done: bool = False
    asked_tichu: set[int] = field(default_factory=set)  # seats already solicited for Tichu
    # Seats still to be offered a Bomb Window (ADR-0045), in ask order; refilled
    # by `_advance` after every action.
    # Pending Bomb Window (ADR-0045 after a Play, ADR-0047 at the closing Pass).
    windows: BombWindows = field(default_factory=BombWindows)


def collect_rollout(
    positions: Sequence,
    policy: RolloutPolicy,
    *,
    opponent_policy: RolloutPolicy | None = None,
    learner_team: int = 0,
    seat_agents: Sequence[Agent] | None = None,
    skip_forced_play: bool = True,
) -> list[Trajectory]:
    """Roll out the Starting Positions concurrently under `policy`, returning one
    Trajectory per learner-team seat per Round.

    The games advance in lockstep: at each tick every live game contributes its
    current Decision. Play Decisions are split by team and batched into one
    `act_play_batch` call per serving model — the learner-team seats go to
    `policy`, the opposing seats to `opponent_policy` (the league / frozen-BC
    opponent; defaults to `policy` for pure self-play). Schupfen / Wish / Dragon
    give / Calls go to the serving model when it implements that decision, else
    inline to the four frozen per-seat `seat_agents` (default: four RuleAgents,
    which decline every call).

    `skip_forced_play` (DEFAULT ON) resolves Play Decisions with exactly one
    legal action (~38% of them, almost all Passes) straight through the engine:
    no policy forward, no recorded step. Those rows contribute exactly zero
    policy gradient — the legal-masked log-prob is 0 by construction — so
    nothing is lost from the objective, while the trajectory gets shorter, which
    at `lam < 1` restores credit assignment the forced steps were attenuating
    (~21% of the terminal-reward weight at lam=0.95). It is not a pure no-op:
    the surviving rows' advantage-normalisation stats shift either way, so under
    a SAMPLING policy a run is statistically equivalent, not bit-identical.
    Pass False to reproduce a pre-2026-08-01 run exactly.

    Forced Plays still solicit the seat's Tichu Call (ADR-0018): ~8% of forced
    actions are plays, not Passes, and one of them can be a seat's first
    non-Pass Play.
    """
    if opponent_policy is None:
        opponent_policy = policy
    if seat_agents is None:
        seat_agents = [RuleAgent() for _ in range(_NUM_PLAYERS)]
    if len(seat_agents) != _NUM_PLAYERS:
        raise ValueError(f"expected {_NUM_PLAYERS} seat_agents, got {len(seat_agents)}")
    learner_seats = [s for s in range(_NUM_PLAYERS) if s % 2 == learner_team]

    runs: list[_GameRun] = []
    grand_prefixes: list = []
    for pos in positions:
        runs.append(
            _GameRun(
                state=pos.state,
                seat_agents=seat_agents,
                learner_team=learner_team,
                initial_scores=pos.state.public.scores,
                trajs={
                    seat: Trajectory(seat=seat, team=learner_team)
                    for seat in learner_seats
                },
            )
        )
        grand_prefixes.append(pos.grand_prefixes)

    # Grand-Tichu is decided at deal time on the synthetic (8,8,8,8) prefix state.
    # A call-capable model decides + records it through `act_call_batch`; a play-only
    # model falls back to the frozen seat agent's `should_call` (ADR-0029 behavior).
    _solicit_grand(runs, grand_prefixes, policy, opponent_policy, learner_team)

    _drive(
        runs, policy, opponent_policy, learner_team,
        skip_forced_play=skip_forced_play,
    )

    out: list[Trajectory] = []
    for run in runs:
        out.extend(run.trajs.values())
    return out


def _drive(
    runs: list[_GameRun],
    policy: RolloutPolicy,
    opponent_policy: RolloutPolicy,
    learner_team: int,
    skip_forced_play: bool = True,
) -> None:
    # Each live game advances exactly one Decision per tick, so the longest game
    # bounds the tick count.
    for _ in range(_MAX_STEPS):
        if all(run.done for run in runs):
            break
        # Play Decisions are grouped by serving model so each model runs a single
        # batched forward per tick (ADR-0029). learner-team seats -> `policy`,
        # opposing seats -> `opponent_policy`.
        groups: dict[RolloutPolicy, _PlayGroup] = {
            policy: _PlayGroup(), opponent_policy: _PlayGroup(),
        }
        # Schupfen Decisions are batched per serving model too (ADR-0034). A model
        # without `act_schupfen_batch` (a play-only policy) leaves Schupfen on the
        # frozen inline seat agent — the ADR-0029 behavior.
        schupfen_groups: dict[RolloutPolicy, _PlayGroup] = {
            policy: _PlayGroup(), opponent_policy: _PlayGroup(),
        }
        # Mahjong-Wish Decisions are batched per serving model too (ADR-0034 addendum).
        # A model without `act_wish_batch` leaves the wish on the frozen inline seat
        # agent (which declines) — the ADR-0029 behavior.
        wish_groups: dict[RolloutPolicy, _PlayGroup] = {
            policy: _PlayGroup(), opponent_policy: _PlayGroup(),
        }
        # Dragon-give Decisions likewise. A model without `act_dragon_batch` leaves
        # the give on the frozen inline seat agent.
        dragon_groups: dict[RolloutPolicy, _PlayGroup] = {
            policy: _PlayGroup(), opponent_policy: _PlayGroup(),
        }
        # This tick's Plays, stepped together after their Tichu Calls are asked in
        # one batch per model (each game appears once per tick, so order is free).
        plays: list[_PendingPlay] = []
        for run in runs:
            if run.done:
                continue
            if run.windows.queue:  # a Bomb Window is this game's Decision this tick
                seat, _ = run.windows.next_actor(run.state)
                group = groups[policy if seat % 2 == learner_team else opponent_policy]
                group.meta.append((run, seat, True, None))
                group.batch.append((seat, run.state.private_view(seat), run.state))
                continue
            current = run.state.public.current_player
            private = run.state.private_view(current)
            model = policy if current % 2 == learner_team else opponent_policy
            pending = run.state.public.pending_decision
            if pending is None:  # a Play Decision
                legal = None
                if skip_forced_play:
                    # Kept for `step`, which would otherwise re-run the beat filter
                    # on this same state to validate the chosen action. Still exact
                    # if a Tichu Call swaps in a copy of the state first: legality
                    # never reads `tichu_callers`.
                    legal = legal_actions(run.state)
                    if len(legal) == 1:
                        forced = next(iter(legal))
                        plays.append(_PendingPlay(run, current, forced, model, legal, False))
                        continue
                group = groups[model]
                group.meta.append((run, current, False, legal))
                # (seat, private_state, game_state): the GameState carries all four
                # hands for an asymmetric Perfect-Info Critic (ADR-0033); symmetric
                # policies ignore it.
                group.batch.append((current, private, run.state))
            elif isinstance(pending, SchupfenPending) and _supports_schupfen(model):
                group = schupfen_groups[model]
                group.meta.append((run, current))
                group.batch.append((current, private, run.state))
            elif isinstance(pending, MahjongWishPending) and _supports_wish(model):
                group = wish_groups[model]
                group.meta.append((run, current))
                group.batch.append((current, private, run.state))
            elif isinstance(pending, DragonGivePending) and _supports_dragon(model):
                # The engine hands the give to the Dragon's winner, even after it
                # went out; the asked seat is `current`.
                group = dragon_groups[model]
                group.meta.append((run, current))
                group.batch.append((current, private, run.state))
            else:  # a non-Play Decision the model has no head for — inline
                _advance(run, run.seat_agents[current].act(private), current)
        for model, group in groups.items():
            if not group.batch:
                continue
            choices = model.act_play_batch(group.batch)
            for (run, seat, in_window, legal), choice in zip(group.meta, choices):
                if seat in run.trajs:
                    run.trajs[seat].steps.append(
                        TrajectoryStep(
                            choice.intent_index, choice.logprob, choice.value,
                            choice.features, choice.legal_mask, choice.critic_features,
                            bomb_window=in_window,
                        )
                    )
                if in_window and isinstance(choice.concrete_action, Pass):
                    # A declined window changes nothing, except that the last
                    # decline of a closing-Pass window steps the deferred Pass.
                    _advance(run, choice.concrete_action, seat, in_window=True)
                    continue
                plays.append(
                    _PendingPlay(run, seat, choice.concrete_action, model, legal, in_window))
        # Tichu Call: solicited once per seat at its first non-Pass Play (ADR-0018),
        # before the Play is stepped. The +/-100 bonus lands in `round_outcome`.
        _solicit_tichu_batch(plays)
        for p in plays:
            _advance(p.run, p.action, p.seat, legal=p.legal, in_window=p.in_window)
        for model, group in schupfen_groups.items():
            if not group.batch:
                continue
            choices = model.act_schupfen_batch(group.batch)
            for (run, seat), choice in zip(group.meta, choices):
                if seat in run.trajs:
                    run.trajs[seat].steps.append(
                        TrajectoryStep(
                            choice.card_indices, choice.logprob, choice.value,
                            choice.features, choice.legal_masks, choice.critic_features,
                            decision_type="schupfen",
                        )
                    )
                _advance(run, choice.concrete_action, seat)
        for model, group in wish_groups.items():
            if not group.batch:
                continue
            choices = model.act_wish_batch(group.batch)
            for (run, seat), choice in zip(group.meta, choices):
                if seat in run.trajs:
                    run.trajs[seat].steps.append(
                        TrajectoryStep(
                            choice.intent_index, choice.logprob, choice.value,
                            choice.features, None, choice.critic_features,
                            decision_type="wish",
                        )
                    )
                _advance(run, choice.concrete_action, seat)
        for model, group in dragon_groups.items():
            if not group.batch:
                continue
            choices = model.act_dragon_batch(group.batch)
            for (run, seat), choice in zip(group.meta, choices):
                if seat in run.trajs:
                    run.trajs[seat].steps.append(
                        TrajectoryStep(
                            choice.intent_index, choice.logprob, choice.value,
                            choice.features, None, choice.critic_features,
                            decision_type="dragon",
                        )
                    )
                _advance(run, choice.concrete_action, seat)
    else:
        raise RuntimeError(
            f"rollout exceeded {_MAX_STEPS} ticks without resolving — "
            "likely an infinite loop in policy or engine."
        )

    for run in runs:
        final = run.state.public.scores
        other = 1 - run.learner_team
        reward = float(
            (final[run.learner_team] - run.initial_scores[run.learner_team])
            - (final[other] - run.initial_scores[other])
        )
        for traj in run.trajs.values():
            traj.reward = reward


def _forced_action(state: GameState) -> ConcreteAction | None:
    """The single legal action, when the engine leaves the current player exactly
    one — else None. Almost always a Pass the seat cannot beat; sometimes a last
    card or the only wish-fulfilling combination."""
    legal = legal_actions(state)
    if len(legal) != 1:
        return None
    return next(iter(legal))


def _supports_schupfen(model: RolloutPolicy) -> bool:
    return callable(getattr(model, "act_schupfen_batch", None))


def _supports_wish(model: RolloutPolicy) -> bool:
    return callable(getattr(model, "act_wish_batch", None))


def _supports_dragon(model: RolloutPolicy) -> bool:
    return callable(getattr(model, "act_dragon_batch", None))


def _supports_calls(model: RolloutPolicy) -> bool:
    return callable(getattr(model, "act_call_batch", None))


def _solicit_grand(
    runs: list[_GameRun],
    grand_prefixes: list,
    policy: RolloutPolicy,
    opponent_policy: RolloutPolicy,
    learner_team: int,
) -> None:
    """Decide every seat's Grand-Tichu Call on its synthetic deal-time state and
    inject the callers. Seats are asked in order 0->3, each seeing the Grand
    callers before it, and a seat whose partner already called is not asked (no
    decision, nothing recorded) — mirroring `play_full_round` and MLAgent's rule
    never to call Grand over the partner's. Per seat, call-capable models decide
    (and learner seats record) via one batched `act_call_batch("grand", ...)`
    across all games; the rest fall back to the seat agent's `should_call`."""
    callers: dict[int, set[int]] = {id(run): set() for run in runs}
    model_for = {
        seat: (policy if seat % 2 == learner_team else opponent_policy)
        for seat in range(_NUM_PLAYERS)
    }
    for seat in range(_NUM_PLAYERS):
        model = model_for[seat]
        items = []
        for run, prefixes in zip(runs, grand_prefixes):
            seen = callers[id(run)]
            if (seat + 2) % _NUM_PLAYERS in seen:
                continue
            grand_state = grand_tichu_decision_state(
                prefixes, seat, grand_tichu_callers=frozenset(seen),
                start_scores=run.state.public.scores_at_round_start)
            items.append((run, grand_state.private_view(seat), grand_state))
        if not items:
            continue
        if _supports_calls(model):
            choices = model.act_call_batch(
                "grand", [(seat, private, gs) for _run, private, gs in items]
            )
            for (run, _private, _gs), choice in zip(items, choices):
                _record_call(run, seat, choice, "grand")
                if choice.called:
                    callers[id(run)].add(seat)
        else:
            for run, private, _gs in items:
                if _calls(run.seat_agents[seat], private, "grand"):
                    callers[id(run)].add(seat)
    for run in runs:
        run.state = _inject_callers(run.state, grand=frozenset(callers[id(run)]))


def _record_call(run: _GameRun, seat: int, choice, kind: str) -> None:
    """Record a learner seat's binary Call decision as a 1-step trajectory entry
    (the `called` flag is the action index: 1 == call, 0 == skip)."""
    if seat in run.trajs:
        run.trajs[seat].steps.append(
            TrajectoryStep(
                int(choice.called), choice.logprob, choice.value,
                choice.features, None, choice.critic_features, decision_type=kind,
            )
        )


def _advance(
    run: _GameRun, action: ConcreteAction, actor: int, *, legal: frozenset | None = None,
    in_window: bool = False,
) -> None:
    """Apply `actor`'s `action` to `run` through its `BombWindows` (an on-turn Pass
    that closes the trick opens the ADR-0047 window instead of being stepped).
    `legal`, when given, is `legal_actions(run.state)` already computed this tick
    — passed through so `step` does not enumerate it again."""
    run.state, done, _ = run.windows.apply(run.state, action, actor, in_window, legal=legal)
    if done:
        run.done = True


class _PendingPlay(NamedTuple):
    run: "_GameRun"
    seat: int
    action: ConcreteAction
    model: "RolloutPolicy"
    legal: frozenset | None
    in_window: bool


def _solicit_tichu_batch(plays: list[_PendingPlay]) -> None:
    """Ask Tichu Calls for a whole tick (ADR-0018): every seat making its first
    non-Pass Play is asked in one `act_call_batch("tichu", ...)` per call-capable
    model (asking one row at a time cost ~15% of a rollout); play-only models fall
    back to the seat agent's `should_call`. Callers are injected before the Plays
    are stepped."""
    asks: dict[int, tuple] = {}
    for p in plays:
        run, seat = p.run, p.seat
        if isinstance(p.action, Pass) or seat in run.asked_tichu:
            continue
        run.asked_tichu.add(seat)
        if seat in run.state.public.grand_tichu_callers:
            continue
        model = p.model
        if not _supports_calls(model):
            if _calls(run.seat_agents[seat], run.state.private_view(seat), "tichu"):
                _add_tichu_caller(run, seat)
            continue
        asks.setdefault(id(model), (model, []))[1].append(p)
    for model, items in asks.values():
        choices = model.act_call_batch(
            "tichu", [(p.seat, p.run.state.private_view(p.seat), p.run.state) for p in items])
        for p, choice in zip(items, choices):
            _record_call(p.run, p.seat, choice, "tichu")
            if choice.called:
                _add_tichu_caller(p.run, p.seat)


def _add_tichu_caller(run: _GameRun, seat: int) -> None:
    callers = frozenset(run.state.public.tichu_callers | {seat})
    # `replace` keeps every GameState field — notably `schupfen_received`.
    run.state = replace(run.state, public=replace(run.state.public, tichu_callers=callers))


def _calls(agent: Agent, private_state, kind: str) -> bool:
    should_call = getattr(agent, "should_call", None)
    return bool(should_call(private_state, kind)) if should_call else False


def _inject_callers(state: GameState, *, grand: frozenset[int]) -> GameState:
    return replace(state, public=replace(state.public, grand_tichu_callers=grand))
