"""Bomb Windows for round drivers (ADR-0045, ADR-0047).

Every driver that plays a round (the co-train rollout, `play_full`, `play`, the
search resumes) asks seats out of turn whether to bomb. Two moments:

- **After a Play** (ADR-0045): `bomb_window_queue` lists the seats to ask on the
  state after the Play.
- **At the closing Pass** (ADR-0047): before a Pass that would close the trick is
  stepped, `final_pass_window` gives the still-open closing state and the seats
  to ask. A bomb is stepped there; if all decline, the Pass is stepped as usual.

`BombWindows` holds a driver's pending window so all drivers share one rule:

    win = BombWindows()
    while not done:
        actor, in_window = win.next_actor(state)
        action = agents[actor].act(state.private_view(actor))
        state, done, info = win.apply(state, action, actor, in_window)
"""

from typing import Callable

from tichu_engine.engine import final_pass_window, step
from tichu_engine.legality import PASS, Pass, bomb_window_queue
from tichu_engine.state import GameState


class BombWindows:
    """A round driver's pending Bomb Window. `queue_fn` is the after-Play queue
    (default `bomb_window_queue`; a probe may widen it)."""

    def __init__(self, queue_fn: Callable | None = None) -> None:
        self.queue: list[int] = []
        self._resume: GameState | None = None  # state to step the Pass on if declined
        self._queue_fn = queue_fn

    def next_actor(self, state: GameState) -> tuple[int, bool]:
        """`(seat, in_window)`: the next queued window seat, else the seat on turn."""
        if self.queue:
            return self.queue.pop(0), True
        return state.public.current_player, False

    def apply(
        self, state: GameState, action, actor: int, in_window: bool,
        *, legal: frozenset | None = None,
    ) -> tuple[GameState, bool, dict]:
        """Apply `actor`'s `action`; return `(state, done, step_info)`.

        A declined window changes nothing, except that the last decline of a
        closing window steps the deferred Pass. An on-turn Pass that would close
        the trick opens the closing window instead of being stepped (`legal` is
        only used when the action is stepped on `state`)."""
        if in_window and isinstance(action, Pass):
            if self.queue or self._resume is None:
                return state, False, {}
            resume, self._resume = self._resume, None
            return self._step(resume, PASS, actor=resume.public.current_player)
        if not in_window and isinstance(action, Pass) and state.public.pending_decision is None:
            window = final_pass_window(state)
            if window is not None:
                closing, seats = window
                self._resume = state
                self.queue = list(seats)
                return closing, False, {}
        self._resume = None  # a bomb on the closing state replaces the Pass
        return self._step(state, action, actor=actor, legal=legal)

    def _step(self, state, action, *, actor, legal=None):
        state, _, done, info = step(state, action, legal=legal)
        queue_fn = self._queue_fn or bomb_window_queue
        self.queue = [] if done else list(queue_fn(state, action, actor))
        return state, done, info
