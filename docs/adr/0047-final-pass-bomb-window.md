# ADR-0047: The final-pass Bomb Window; no bombs onto an empty trick

- **Status:** Accepted. Built 2026-12-05.
- **Date:** 2026-12-05
- **Amends:** [ADR-0045](0045-interrupt-cotrain-bomb-windows-always-on.md) §2 ("never after a Pass").
- **Related:** `docs/notes/2026-12-05-training-loop-rules-review.md` (findings E1, E3); issue #110 (bomb moments).

## Context

The rulebook FAQ: "When 3 players pass in turn order, any player may bomb before the trick is considered over." The engine resolves a trick inside `step` on the closing Pass, so this moment had no state, no driver offered it, and training could never make the move.

BSW players use it. Of 319 bomb interrupts in 1,500 BSW games, 133 (42%) were replayed onto an empty trick. Every one follows the pass that closed a trick (107 from a seat that passed earlier in the trick, 26 from the final passer, none from the trick's owner; 12 on a Dragon trick). The engine accepted them only through a "BSW parity" rule that let any bomb onto an empty trick, which the rulebook forbids ("on a card combination on the table"). The replay then credited the trick to the pre-bomb winner, or gave a Dragon trick away. Only 84 of the 132 rounds involved replayed to BSW's round score, against 99.5% of other rounds.

## Decision

1. **The closing state.** `engine.final_pass_window(state)` is asked before the current seat's Pass is stepped. If the Pass would close the trick, it returns the **closing state** and the seats to ask. In the closing state the Pass is recorded (passes and the pass accumulators), the trick is still open, and the turn is back with the trick's owner. A bomb is stepped there as an ordinary `BombInterrupt`, so the bomber wins the whole trick and a Dragon trick is not given away. If every seat declines, the driver steps the Pass on the original state, which is identical to the old game.
2. **Who is asked.** Every seat with a bomb that beats the top, in turn order from the passer's left, the passer last. The owner is not asked. It is the seat to act in the closing state, and it would win the trick and can lead its bomb. BSW shows no owner bombs at this moment. The passer stays in: with the passer left out, 26 more BSW rounds become illegal (18 → 44), so final-passer bombs are real, not phantom-pass artefacts of the log.
3. **One driver helper.** `tichu_engine.bomb_windows.BombWindows` runs both the ADR-0045 after-Play windows and this one. The co-train rollout, `play_full_round` (gate, A/Bs), `play_round` and the search resume all use it, so training and evaluation play one game. A window decision on the closing state is an ordinary Bomb Window step (`seat != current_player`), with the bombs-only trunk mask.
4. **No bombs onto an empty trick.** `legal_bomb_interrupts` returns nothing when the trick is empty. An off-turn poll there is answered with Pass.
5. **BSW replay.** A bomb logged after the pass that closed a trick is stepped on that trick's closing state, keeping any Tichu call logged in between. The 1,500-game check: empty-trick bombs 133 → 0, rounds matching the BSW score 14,986 → 15,034 of 15,112 (all 132 affected rounds now match, no other round changed), illegal rounds unchanged at 18.

## Consequences

- **A game change for every lineage.** The paused v8 co-train run, the gate and every A/B now play with this window. Re-baseline the champion after resuming, as with the S1 and S2 fixes.
- **BC has no closing-state rows until the corpus is re-materialised.** Until then the play head has never seen this decision in BC data, and the old corpus still carries the 133 mis-credited bombs.
- **The website does not offer this window yet.** `tichu-nuxt` must poll at the closing Pass (and stop polling into empty tricks) before a model trained with it is served. `/act` already answers an off-turn poll on any state.
- **Issue #110's bomb-moment probe could not see this moment.** Its "no gap" result does not cover it.
- On iter-12160 self-play (400 deals) the served model met 468 closing windows (against 1,123 after-Play windows) and bombed in 39, with no inference fallback. Rollout speed is unchanged (1.78s vs 1.79s per 64 rounds).
- The passer's Pass and the bomb are both recorded when a closing window is taken; a closing window that is declined leaves the game exactly as before.
