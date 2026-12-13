"""Value Search — multi-world search with a full-state value leaf (test build).

At each Play Decision the agent takes its policy's choice and the policy's top
alternatives, samples Determinized Worlds from its own observation, plays each
candidate in each world, and scores where it lands with the Full-State Value
net (or the exact outcome when the round ends). Every candidate is scored in
the *same* worlds, so the comparison is paired.

It overrides the policy only when an alternative is ahead by a clear margin
that is also statistically solid across worlds. A plain argmax over noisy
per-candidate means is the optimizer's curse that cost piKL 58 points a round
(ADR-0037); the bar here plays the role of the Belief-Optimal Chooser's
deadband (ADR-0041), with a value net in place of full playouts so that many
worlds are affordable.

`depth` is how many further Play Decisions the field (the policy on every
seat) plays in each world before the leaf is scored. 0 scores the state right
after the candidate; `None` plays the round out, which is the exact-playout
reference and needs no value net.
"""

from __future__ import annotations

import json
import os
import pathlib
import random

import numpy as np

from tichu_engine.legality import is_bomb_window_seat, legal_actions_for
from tichu_eval.lockstep import run_lockstep
from tichu_ml.agent import Agent
from tichu_training.search.belief_chooser import asked_tichu_from_public
from tichu_training.search.blunder_miner import candidate_alternatives
from tichu_training.search.determinize import (
    sample_determinized_world,
    sample_uniform_world,
)
from tichu_engine.cards import DRAGON, PHOENIX, Card
from tichu_engine.state import GameState
from tichu_training.search.full_state_value import (
    leaf_features,
    resume_round,
    round_totals,
    team_points,
)


def pick_action(values: np.ndarray, *, delta_threshold: float,
                t_threshold: float) -> int:
    """Index of the candidate to play, given `values[c, w]`: candidate `c`'s
    score in world `w`, with candidate 0 the policy's own choice.

    Returns 0 unless some alternative's paired advantage over candidate 0 has a
    mean of at least `delta_threshold` points and a paired t-statistic of at
    least `t_threshold`; among those that clear both, the largest mean wins.
    """
    values = np.asarray(values, dtype=np.float64)
    n_worlds = values.shape[1]
    best, best_mean = 0, None
    for c in range(1, values.shape[0]):
        deltas = values[c] - values[0]
        mean = float(deltas.mean())
        if mean < delta_threshold:
            continue
        if n_worlds > 1:
            se = float(deltas.std(ddof=1)) / np.sqrt(n_worlds)
            t = mean / se if se > 0 else float("inf")
            if t < t_threshold:
                continue
        if best_mean is None or mean > best_mean:
            best, best_mean = c, mean
    return best


def pick_action_mixed(values: np.ndarray, log_probs, *, tau: float) -> int:
    """Gumbel-AlphaZero-style choice without the noise: the candidate with the
    largest `log pi(a) + mean_value(a) / tau`. `tau` is how many points of value
    buy one nat of policy preference, so a move the policy strongly dislikes
    needs a large value edge, and near-ties in the policy go to the value."""
    values = np.asarray(values, dtype=np.float64)
    score = np.asarray(log_probs, dtype=np.float64) + values.mean(axis=1) / tau
    return int(np.argmax(score))


SAMPLERS = ("legacy", "uniform", "partial", "oracle")


def _revealed_by_partial_oracle(card) -> bool:
    """Dragon, Phoenix and the four Aces: the cards a strong player tracks.
    Bombs are deliberately left hidden (nothing public gives them away).
    Aces are revealed at rank level only (count per seat, not suit)."""
    return card in (DRAGON, PHOENIX) or (isinstance(card, Card) and card.rank == 14)


class ValueSearchAgent(Agent):
    """The policy, with its Play Decisions re-checked by Value Search. Schupfen,
    calls, Wish and Dragon give stay the policy's.

    `round_start_scores` is what a terminal outcome is measured against. The
    tournament starts every round at 0-0; a served agent would have to track it.

    `concurrency` > 1 plays that many candidate/world continuations at once with
    their network forwards batched (about half the time on one core, same values).
    """

    def __init__(self, policy, value, *, field=None, worlds: int = 20, top_k: int = 4,
                 depth: int | None = 0, delta_threshold: float = 10.0,
                 t_threshold: float = 2.5, mix_tau: float | None = None, seed: int = 0,
                 round_start_scores=(0, 0), stats_dir=None,
                 sampler: str = "legacy", concurrency: int = 1) -> None:
        if value is None and depth is not None:
            raise ValueError("a value net is required unless depth is None")
        if sampler not in SAMPLERS:
            raise ValueError(f"sampler must be one of {SAMPLERS}, got {sampler!r}")
        self._sampler = sampler
        self._concurrency = int(concurrency)  # play-outs in flight; 1 = one by one
        self._true_start = None  # oracle: (start hands, schupfen_received)
        self._policy = policy
        self._value = value
        self._field = field if field is not None else [policy] * 4
        self._worlds = int(worlds)
        self._top_k = int(top_k)
        self._depth = depth
        self._delta = float(delta_threshold)
        self._t = float(t_threshold)
        self._tau = mix_tau
        self._rng = random.Random(seed)
        self._start = tuple(round_start_scores)
        self._stats_path = (
            None if stats_dir is None
            else pathlib.Path(stats_dir) / f"stats_{os.getpid()}.json")
        self.decisions = 0
        self.deviations = 0
        self.gain_sum = 0.0

    def should_call(self, private_state, kind: str) -> bool:
        should = getattr(self._policy, "should_call", None)
        return bool(should(private_state, kind)) if should else False

    def rank_actions(self, private_state):
        return self._policy.rank_actions(private_state)

    def act(self, private_state):
        chosen = self._policy.act(private_state)
        if private_state.public.pending_decision is not None:
            return chosen
        if is_bomb_window_seat(private_state.public, private_state.player):
            return chosen  # a Bomb Window offer, not an on-turn Play Decision
        if len(legal_actions_for(private_state)) <= 1:
            return chosen
        alternatives = candidate_alternatives(
            self._policy, private_state, chosen, top_k=self._top_k)
        if not alternatives or self._worlds <= 0:
            return chosen
        candidates = [chosen, *alternatives]
        values = self.candidate_values(private_state, candidates)
        if self._tau is None:
            pick = pick_action(values, delta_threshold=self._delta, t_threshold=self._t)
        else:
            scored = self._policy.play_action_scores(private_state)
            log_probs = [
                np.log(max(next((p for a, p in scored if a == cand), 0.0), 1e-9))
                for cand in candidates]
            pick = pick_action_mixed(values, log_probs, tau=self._tau)
        self.decisions += 1
        if pick != 0:
            self.deviations += 1
            self.gain_sum += float((values[pick] - values[0]).mean())
        if self._stats_path is not None and self.decisions % 100 == 0:
            self._write_stats()
        return candidates[pick]

    def candidate_values(self, private_state, candidates) -> np.ndarray:
        """`values[c, w]` in points for the acting seat's team: each candidate
        played in each of the shared worlds."""
        seat = private_state.player
        asked = asked_tichu_from_public(private_state.public)
        worlds = self._sample_worlds(private_state)
        values = np.zeros((len(candidates), len(worlds)), dtype=np.float64)
        leaves: list[np.ndarray] = []
        where: list[tuple[int, int, int]] = []  # (candidate, world, sign)
        cells = [(c, w) for w in range(len(worlds)) for c in range(len(candidates))]

        def play(c, w):
            return resume_round(
                self._field, worlds[w], forced_action=candidates[c], asked_tichu=asked,
                max_play_decisions=self._depth)

        if self._concurrency > 1:
            outcomes = run_lockstep(
                self._field, [lambda c=c, w=w: play(c, w) for c, w in cells],
                concurrency=self._concurrency)
        else:
            outcomes = (play(c, w) for c, w in cells)
        for (c, w), (state, done) in zip(cells, outcomes):
            if done:
                totals = round_totals(state.public.scores, self._start)
                values[c, w] = team_points(totals, seat)
            else:
                feats, leaf_seat = leaf_features(state)
                leaves.append(feats)
                where.append((c, w, 1 if leaf_seat % 2 == seat % 2 else -1))
        if leaves:
            preds = self._value.predict(np.stack(leaves))
            for (c, w, sign), pred in zip(where, preds):
                values[c, w] = sign * float(pred)
        return values

    def on_round_start_oracle(self, state: GameState) -> None:
        """Tournament hook (`play_full_round`): the true GameState at this seat's
        first Play Decision. Only the oracle sampler uses it. Hands then are
        start hands minus cards already played, so the start hands are
        recovered by adding the played cards back; later decisions subtract
        whatever has been played since."""
        if self._sampler not in ("oracle", "partial"):
            return
        played = state.public.played_cards_by_player
        start = tuple(frozenset(state.hands[s] | played[s]) for s in range(4))
        self._true_start = (start, state.schupfen_received)

    def _sample_worlds(self, private_state) -> list:
        if self._sampler == "legacy":
            return [sample_determinized_world(private_state, None, self._rng)
                    for _ in range(self._worlds)]
        if self._sampler == "uniform":
            return [sample_uniform_world(private_state, self._rng)
                    for _ in range(self._worlds)]
        if self._sampler == "partial":
            true = self._true_world(private_state)
            root = private_state.player
            # Dragon and Phoenix: their true holder. Aces: only how many each
            # seat holds (rank-level, as a human reads it); which suit goes
            # where is re-dealt in every world.
            pins = {c: s for s in range(4) if s != root
                    for c in true.hands[s] if c in (DRAGON, PHOENIX)}
            ace_seats = [s for s in range(4) if s != root for c in true.hands[s]
                         if isinstance(c, Card) and c.rank == 14]
            aces = [c for s in range(4) if s != root for c in true.hands[s]
                    if isinstance(c, Card) and c.rank == 14]
            worlds = []
            for _ in range(self._worlds):
                self._rng.shuffle(aces)
                world_pins = dict(pins)
                world_pins.update(zip(aces, ace_seats))
                worlds.append(sample_uniform_world(private_state, self._rng,
                                                   pins=world_pins))
            return worlds
        return [self._true_world(private_state)]

    def _true_world(self, private_state) -> GameState:
        """The real deal (oracle arm: a cheating ceiling, never servable)."""
        if self._true_start is None:
            raise RuntimeError("oracle sampler needs on_round_start_oracle first")
        start, received = self._true_start
        public = private_state.public
        played = public.played_cards_by_player
        hands = tuple(frozenset(start[s] - played[s]) for s in range(4))
        if hands[private_state.player] != private_state.hand or any(
                len(hands[s]) != public.hand_sizes[s] for s in range(4)):
            raise RuntimeError("oracle world disagrees with the observation "
                               "(stale round start?)")
        return GameState(hands=hands, public=public, schupfen_received=received)

    def _write_stats(self) -> None:
        self._stats_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._stats_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({
            "decisions": self.decisions, "deviations": self.deviations,
            "gain_sum": self.gain_sum}))
        tmp.replace(self._stats_path)


def build_value_search_agent(*, export_dir, value_path=None, skill_decile: int = 9,
                             **hp) -> ValueSearchAgent:
    """Module-level builder (a picklable Pool target): an MLAgent over a
    TorchScript export as the policy and the field, wrapped in Value Search."""
    from tichu_training.ppo.pmcpa import build_export_agent
    from tichu_training.search.full_state_value import load_full_state_value

    policy = build_export_agent(export_dir=export_dir, skill_decile=skill_decile)
    value = None if value_path is None else load_full_state_value(value_path)
    return ValueSearchAgent(policy, value, **hp)
