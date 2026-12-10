"""Full-strength single-Round runner: Grand-Tichu -> Schupfen -> Tichu -> Play.

Drives the complete product stack through one Round and reports the team score
deltas plus the Call-bonus component. See ADR-0025.
"""

from tichu_engine.legality import is_bomb_window_seat
from tichu_engine.state import deal_for_schupfen
from tichu_eval.play_full import play_full_round
from tichu_ml.rule_agent import RuleAgent


def _grand_prefixes(start_state):
    """Each seat's first-8 Grand-Tichu Prefix, derived from its 14-card hand."""
    return tuple(frozenset(list(start_state.hands[p])[:8]) for p in range(4))


class ScriptedCaller(RuleAgent):
    """A RuleAgent (deterministic, identical play) that additionally answers the
    Call Decisions on command. Lets a test hold Play fixed while toggling calls."""

    def __init__(self, *, grand: bool = False, tichu: bool = False):
        super().__init__()
        self._grand = grand
        self._tichu = tichu

    def should_call(self, private_state, kind: str) -> bool:
        return self._grand if kind == "grand" else self._tichu


def test_baselines_play_full_round_and_decline_all_calls():
    start = deal_for_schupfen(seed=0)
    agents = tuple(RuleAgent() for _ in range(4))
    result = play_full_round(agents, start, _grand_prefixes(start))
    assert isinstance(result.total, tuple) and len(result.total) == 2
    assert isinstance(result.total[0], int) and isinstance(result.total[1], int)
    # RuleAgent exposes no `should_call`, so no Tichu / Grand-Tichu is ever made.
    assert result.call_bonus == (0, 0)


def test_grand_caller_bonus_equals_marginal_score_effect():
    start = deal_for_schupfen(seed=3)
    prefixes = _grand_prefixes(start)
    # Seat 0 (team 0) calls Grand-Tichu; everyone plays identically either way.
    calling = (ScriptedCaller(grand=True), RuleAgent(), RuleAgent(), RuleAgent())
    plain = tuple(RuleAgent() for _ in range(4))

    r_call = play_full_round(calling, start, prefixes)
    r_plain = play_full_round(plain, start, prefixes)

    # Calls only change scoring, never play -> the bonus is exactly the delta.
    assert r_plain.call_bonus == (0, 0)
    marginal = (r_call.total[0] - r_plain.total[0], r_call.total[1] - r_plain.total[1])
    assert r_call.call_bonus == marginal
    # One Grand-Tichu on team 0: +/-200 to team 0, nothing to team 1.
    assert abs(r_call.call_bonus[0]) == 200
    assert r_call.call_bonus[1] == 0


def test_tichu_caller_bonus_equals_marginal_score_effect():
    start = deal_for_schupfen(seed=5)
    prefixes = _grand_prefixes(start)
    # Seat 0 (team 0) calls Tichu before its first non-Pass Play; Play unchanged.
    calling = (ScriptedCaller(tichu=True), RuleAgent(), RuleAgent(), RuleAgent())
    plain = tuple(RuleAgent() for _ in range(4))

    r_call = play_full_round(calling, start, prefixes)
    r_plain = play_full_round(plain, start, prefixes)

    marginal = (r_call.total[0] - r_plain.total[0], r_call.total[1] - r_plain.total[1])
    assert r_call.call_bonus == marginal
    # One Tichu on team 0: +/-100 to team 0, nothing to team 1.
    assert abs(r_call.call_bonus[0]) == 100
    assert r_call.call_bonus[1] == 0


class SpyGrand(RuleAgent):
    """Records the hand size it is asked Grand-Tichu on; always declines."""

    def __init__(self):
        super().__init__()
        self.grand_hand_sizes: list[int] = []

    def should_call(self, private_state, kind: str) -> bool:
        if kind == "grand":
            self.grand_hand_sizes.append(len(private_state.hand))
        return False


def test_grand_is_decided_on_an_eight_card_prefix_state():
    start = deal_for_schupfen(seed=1)
    spy = SpyGrand()
    agents = (spy, RuleAgent(), RuleAgent(), RuleAgent())
    play_full_round(agents, start, _grand_prefixes(start))
    assert spy.grand_hand_sizes == [8]


class SeenCallers(RuleAgent):
    """Always calls Grand; records the Grand callers it could see when asked."""

    def __init__(self, log):
        super().__init__()
        self._log = log

    def should_call(self, private_state, kind: str) -> bool:
        if kind == "grand":
            self._log.append((private_state.player, set(private_state.public.grand_tichu_callers)))
            return True
        return False


def test_grand_is_asked_in_seat_order_with_earlier_callers_visible():
    # The live client asks in turn, so a seat sees who already called. The
    # runner must match, or MLAgent's no-grand-over-partner rule never fires.
    start = deal_for_schupfen(seed=2)
    log: list = []
    agents = tuple(SeenCallers(log) for _ in range(4))
    play_full_round(agents, start, _grand_prefixes(start))
    assert log == [(0, set()), (1, {0}), (2, {0, 1}), (3, {0, 1, 2})]


def test_grand_decision_state_has_the_asked_seat_to_act():
    """ADR-0046 point 2: at the Grand Tichu decision the Seat To Act is "me",
    so every seat is asked on a state whose `current_player` is itself (the
    v7-era pin to seat 0 is gone)."""
    seen: list = []

    class SpySeat(RuleAgent):
        def should_call(self, private_state, kind):
            if kind == "grand":
                seen.append((private_state.player, private_state.public.current_player))
            return False

    start = deal_for_schupfen(seed=2)
    play_full_round(tuple(SpySeat() for _ in range(4)), start, _grand_prefixes(start))
    assert seen == [(0, 0), (1, 1), (2, 2), (3, 3)]


def test_grand_caller_is_not_also_charged_for_tichu():
    start = deal_for_schupfen(seed=3)
    prefixes = _grand_prefixes(start)
    # Seat 0 would answer yes to BOTH; grand supersedes tichu, so only +/-200.
    both = (ScriptedCaller(grand=True, tichu=True), RuleAgent(), RuleAgent(), RuleAgent())
    r = play_full_round(both, start, prefixes)
    assert abs(r.call_bonus[0]) == 200  # not 300
    assert r.call_bonus[1] == 0


def test_state_observer_exposes_full_gamestate_per_play_decision():
    # ADR-0033: the Perfect-Info collector needs every seat's hand mid-round.
    start = deal_for_schupfen(seed=2)
    agents = tuple(RuleAgent() for _ in range(4))
    obs_views: list = []
    pi_states: list = []

    def observer(seat, private_state, action):
        obs_views.append((seat, private_state, action))

    def state_observer(seat, game_state, action):
        pi_states.append((seat, game_state, action))

    play_full_round(
        agents, start, _grand_prefixes(start),
        observer=observer, state_observer=state_observer,
    )

    assert len(pi_states) == len(obs_views) > 0
    for (seat, gs, act), (oseat, pv, oact) in zip(pi_states, obs_views):
        assert seat == oseat and act == oact
        # All four hands are visible in the GameState the hook receives.
        assert len(gs.hands) == 4
        # The observable view is reconstructible and matches the plain observer.
        assert gs.private_view(seat) == pv


def test_same_agents_and_position_produce_identical_result():
    start = deal_for_schupfen(seed=9)
    prefixes = _grand_prefixes(start)
    mk = lambda: (ScriptedCaller(grand=True), RuleAgent(), RuleAgent(), RuleAgent())
    assert play_full_round(mk(), start, prefixes) == play_full_round(mk(), start, prefixes)


# ---- Bomb Windows (ADR-0045): out-of-turn bombs are always on ---------------

class AlwaysBombsInWindows(RuleAgent):
    """RuleAgent on its own turn; takes the first bomb offered in any Bomb Window."""

    def act(self, private_state):
        from tichu_engine.legality import BombInterrupt, legal_actions_for

        if private_state.player != private_state.public.current_player:
            bombs = [a for a in legal_actions_for(private_state) if isinstance(a, BombInterrupt)]
            if bombs:
                return bombs[0]
        return super().act(private_state)


def _window_bombs(agents, seeds):
    """(seed, seat, state, action) for every BombInterrupt played, over `seeds`."""
    from tichu_engine.legality import BombInterrupt

    events = []
    for seed in seeds:
        start = deal_for_schupfen(seed=seed)

        def obs(seat, kind, state, action, seed=seed):
            if isinstance(action, BombInterrupt):
                events.append((seed, seat, kind, state, action))

        play_full_round(agents, start, _grand_prefixes(start), decision_observer=obs)
    return events


def test_a_seat_bombs_out_of_turn_in_its_bomb_window():
    agents = tuple(AlwaysBombsInWindows() for _ in range(4))
    events = _window_bombs(agents, range(30))
    assert events, "no Bomb Window bomb in 30 rounds"
    for _, seat, kind, state, action in events:
        assert kind == "bomb_window"
        assert is_bomb_window_seat(state.public, seat)
        assert action.player == seat


def test_every_decision_off_turn_is_reported_as_a_bomb_window_never_a_play():
    from tichu_eval.play_full import DECISION_KINDS

    assert "bomb_window" in DECISION_KINDS
    for seed in range(30):
        start = deal_for_schupfen(seed=seed)
        rows = []
        play_full_round(
            tuple(CountsBombWindows() for _ in range(4)), start, _grand_prefixes(start),
            decision_observer=lambda seat, kind, state, action: rows.append((seat, kind, state)),
        )
        for seat, kind, state in rows:
            if kind in ("play", "bomb_window"):
                # The Dragon's owner at the closing Pass holds the turn (ADR-0048).
                assert (kind == "bomb_window") == is_bomb_window_seat(state.public, seat)


class CountsBombWindows(RuleAgent):
    """RuleAgent (declines every Bomb Window) that counts the windows it is offered."""

    def __init__(self):
        super().__init__()
        self.windows = 0

    def act(self, private_state):
        if private_state.player != private_state.public.current_player:
            self.windows += 1
        return super().act(private_state)


def _on_turn_only_total(seed):
    """The same RuleAgent table played on the bare engine, never offering a window."""
    from tichu_engine.engine import step

    state = deal_for_schupfen(seed=seed)
    initial = state.public.scores
    agent = RuleAgent()
    done = False
    while not done:
        actor = state.public.current_player
        state, _, done, _ = step(state, agent.act(state.private_view(actor)))
    return (state.public.scores[0] - initial[0], state.public.scores[1] - initial[1])


def test_declined_bomb_windows_leave_the_round_unchanged():
    offered = 0
    for seed in range(30):
        start = deal_for_schupfen(seed=seed)
        agents = tuple(CountsBombWindows() for _ in range(4))
        result = play_full_round(agents, start, _grand_prefixes(start))
        offered += sum(a.windows for a in agents)
        assert result.total == _on_turn_only_total(seed), f"seed={seed}"
    assert offered > 0, "no Bomb Window offered in 30 rounds"


def test_a_bomb_window_bomb_as_first_card_play_is_asked_for_tichu():
    from tichu_engine.legality import BombInterrupt, Pass

    checked = 0
    for seed in range(60):
        start = deal_for_schupfen(seed=seed)
        log = []

        def obs(seat, kind, state, action):
            log.append((seat, kind, action))

        agents = tuple(AlwaysBombsInWindows() for _ in range(4))
        play_full_round(agents, start, _grand_prefixes(start), decision_observer=obs)
        has_played: set[int] = set()
        for i, (seat, kind, action) in enumerate(log):
            if kind not in ("play", "bomb_window") or isinstance(action, Pass):
                continue
            if isinstance(action, BombInterrupt) and seat not in has_played:
                assert log[i + 1][:2] == (seat, "tichu"), f"seed={seed}"
                checked += 1
            has_played.add(seat)
    assert checked > 0, "no Bomb Window bomb was a first card play in 60 rounds"


def test_round_is_fully_scored_when_the_third_player_goes_out_with_the_mahjong():
    """#108: seats 0 and 1 are out; seat 2 leads its last card, the Mahjong. The
    wish it owes must still be resolved so the round gets scored: the last
    player's hand and tricks, and its failed Tichu."""
    from dataclasses import replace

    from tichu_engine.cards import Card, MAHJONG, Suit
    from tichu_engine.state import GameState, PublicState, Trick

    hands = (
        frozenset(),
        frozenset(),
        frozenset({MAHJONG}),
        frozenset({Card(Suit.JADE, 13)}),
    )
    public = PublicState(
        current_player=2, hand_sizes=(0, 0, 1, 1), scores=(0, 20), trick=Trick.empty(),
    )
    # Seat 3 called Tichu and has already won 20 points of tricks this round.
    public = replace(
        public, out_order=(0, 1), tichu_callers=frozenset({3}),
        round_points_by_player=(0, 0, 0, 20),
    )
    start = GameState(hands=hands, public=public)

    result = play_full_round(
        tuple(RuleAgent() for _ in range(4)), start, (frozenset(),) * 4
    )

    # Team 0: seat 3's King in hand (10) + seat 3's tricks (20).
    # Team 1: loses those 20 and the failed Tichu (-100).
    assert result.total == (30, -120)


class _RecordingTichuCaller(ScriptedCaller):
    """Calls Tichu when asked and records each Play Decision's exchange provenance."""

    def __init__(self) -> None:
        super().__init__(tichu=True)
        self.seen: list[tuple] = []

    def act(self, private_state):
        if private_state.public.pending_decision is None:
            self.seen.append(
                (private_state.public.tichu_callers,
                 private_state.schupfen_received, private_state.schupfen_given)
            )
        return super().act(private_state)


def test_tichu_call_keeps_every_seats_schupfen_provenance():
    # `_with_callers` must not drop the exchange cards when it injects a call:
    # gate and A/B rounds would otherwise play post-call decisions with the
    # schupfen sections zeroed, unlike serving.
    start = deal_for_schupfen(seed=5)
    agents = tuple(_RecordingTichuCaller() for _ in range(4))
    play_full_round(agents, start, _grand_prefixes(start))
    after_call = [s for a in agents for s in a.seen if s[0]]
    assert after_call, "expected Play Decisions after a Tichu call"
    for _callers, received, given in after_call:
        assert None not in received
        assert None not in given
