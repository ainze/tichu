# ADR-0048: The Dragon's owner may bomb its own Dragon at the closing Pass

- **Status:** Accepted. Built 2026-12-10.
- **Date:** 2026-12-10
- **Amends:** [ADR-0047](0047-final-pass-bomb-window.md) §2 ("The owner is not asked") and §3 (`seat != current_player`).

## Context

A trick won by a single Dragon is given to an opponent, 25 points and all. Under the rules a player may bomb their own trick, and bombing your own Dragon before the trick closes is the standard way to keep those points: the bomb becomes the top, so the trick goes to the bomber's team like any bombed trick, and nothing is given away.

The engine already scored that correctly. Out of turn, `legal_bomb_interrupts` accepted a bomb from the Dragon's owner, and the Dragon give only fires when the top is a single Dragon. But no driver ever asked the owner. The after-Play window leaves out the seat that just played, a Pass opens no after-Play window, and ADR-0047 left the trick's owner out of the closing-Pass window because the owner "would win the trick and can lead its bomb". For a Dragon trick, winning means giving it away, so that reasoning does not hold, and training, the gate and the A/Bs could never make the move.

## Decision

1. **Who is asked.** At the closing-Pass Bomb Window, the owner of a trick topped by a single Dragon is asked too, if it holds a bomb. In turn order from the passer's left it comes first. The owner of any other trick is still not asked.
2. **How it is told apart.** The owner is `current_player` in the closing state, so `seat != current_player` no longer identifies a Bomb Window seat. `legality.is_bomb_window_seat(public, player)` does: any seat but `current_player`, plus the Dragon's owner in the closing state (`is_dragon_owner_at_closing_pass`: on turn, owns the trick, the top is a single Dragon). That state exists only inside `final_pass_window`. Every "is this a Bomb Window?" check uses it: `legal_bomb_interrupts`, `legal_actions_for`, the play `legal_mask`, the rollout's trunk-mask flag, parity's decision kind and the search probes.
3. **What the owner sees.** The same as every window seat: Pass plus its `BombInterrupt`s, with the bombs-only trunk mask. An active Mahjong wish does not force the bomb, as on any Bomb Window. The bomb is stepped as a `BombInterrupt`: the passes clear, the next seat answers the bomb, and an opponent may still over-bomb.

## Consequences

- **A game change for every lineage.** Co-train, the gate and every A/B now offer this move. Runs already in flight keep the old game until restarted; re-baseline the champion when a run picks it up.
- **The owner's Seat To Act reads "me" at this window** (it holds the turn in the closing state), where other window seats read the owner. The bombs-only trunk mask still marks it as a window row. BC has no such rows: the BSW logs show no owner bombs at the closing Pass (ADR-0047).
- **The website must offer it too.** `tichu-nuxt` has to poll the Dragon's owner at the closing Pass before a model trained with this rule is served. `/act` already answers such a poll with Pass or a bomb.
