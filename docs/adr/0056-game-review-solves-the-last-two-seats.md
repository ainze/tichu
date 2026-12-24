# ADR-0056: Game Review scores the last two seats exactly

- **Status:** Proposed 2026-12-23. Built, not deployed.
- **Date:** 2026-12-23
- **Related:** [ADR-0052](0052-grandmaster-solves-the-last-two-seats.md), [ADR-0053](0053-game-review-scores-moves-with-the-value-search.md)

## Context

A player was told that leading a 2 instead of a 3 was a "Big mistake" worth 160 points. One
opponent was left, holding no card between the two. With two seats left the review's 64
imagined deals are all the true one, so each number was a single play-out by the policy, not
an average, and every difference passed the significance test (t is infinite).

The Endgame Solver gives +180 for all 13 leads there: the round was lost whatever was led.
Replayed with the served net, the leads get +180 or +340 depending on whether the policy,
playing the opponent, later errs with a King. Who had played which earlier card was not
known, and changing only that moved the +340 from the 3 to both leads or to neither.

## Decision

1. With two seats left, plays, the Wish, the Dragon gift and bombs are scored by the
   Endgame Solver: a candidate's points are the round's result under best play by both.
2. On turn, a best move takes the last candidate's place if the policy's choices hold none.
3. Past the solver's limit the play-outs answer as before. The answer says which (`exact`).

## Evidence

105 self-play rounds of `cotrain_v8_rulesfix_iter37376_b20m`; at each on-turn Decision with
two seats left, the policy's own move and one of its next three were reviewed both ways.

- 864 of 894 reviews were solved; the slowest took 4.9 s, on a busy desktop at low priority.
- The play-outs called 78 moves a loss of 25 points or more. 10 of them cost nothing.
- Of 71 moves that do cost 25 or more, the play-outs called 5 free.

## Consequences

- A move that loses against best play but could have tempted a weaker opponent is not
  credited: all moves of a lost ending are equal.
- With three or four seats left the play-outs stay, with the same source of error, but
  there the 64 deals differ and average some of it out.
- The website still says "played out in 64 deals"; it should say something else for `exact`.
