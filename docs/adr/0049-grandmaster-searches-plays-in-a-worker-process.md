# ADR-0049: Grandmaster searches on-turn plays, in a worker process

- **Status:** Accepted. Built 2026-12-13, not deployed.
- **Date:** 2026-12-13
- **Related:** [ADR-0003](0003-easy-difficulty-is-a-baseline.md), [ADR-0027](0027-docker-serving-decile-mapped-single-bc-checkpoint.md), [search learnability](../notes/2026-12-12-search-learnability-preregistration.md)

## Context

Value Search on top of the policy wins points at play time: at 8 imagined deals, `cotrain_v8_rulesfix_iter37376` with search beat itself without it by +5.20 points a round [+1.92, +8.52] (1,000 held-out deals, seat-swapped). Distilling that gain back into a net failed, so it is only available by searching while serving. A search is hundreds of network forwards plus as much Python, where the other tiers answer in one forward.

## Decision

1. **A fifth, optional Difficulty: `grandmaster`.** The same Checkpoint and Skill Decile as `master`, with a `factory: search` entry in the Difficulty Spec. A spec without it still serves; `/health` `agents` tells the client. Its model id is `<model>+search<worlds>`, so results of different search sizes are credited apart.
2. **Only on-turn Play Decisions with a choice are searched.** Calls, the Wish, the Dragon give, Schupfen and Bomb Windows keep the policy's answer. Measured on real hands over 1,200 deals, search gained nothing clear on calls, the Wish, the Dragon give or Schupfen; on Tichu calls the imagined deals promised +4.3 a round that did not exist. Bomb Windows were not measured.
3. **In a worker process, one search at a time per worker.** The event loop, `/health` and the other tiers keep answering, and the search does not share their interpreter lock.
4. **The policy's move is always ready.** It is computed first and served when the time limit passes (queueing included) or the search fails. The `search` field of the `/act` answer and `tichu_search_total` say which happened; `fallback_used` keeps its meaning (the net itself failed).
5. **Two speed-ups, play-outs only.** Alternatives that no longer lead by the override margin after 4 and 8 deals are dropped. The play-outs use an int8 copy of the net; the candidate moves and the served move always come from the full net.

## Consequences

- Each worker holds its own copy of the nets (about 0.6 GB of process memory) and uses one core while searching.
- The time limit is checked between stages, so a worker can stay busy for part of a stage after its answer was given up on.
- The wire state carries no `played_cards_this_round`; the decoder now rebuilds it from `played_cards_by_player`, which search needs to deal the unseen cards.
- Rust was considered and left for later: it would mainly add capacity (an estimated 2x alone, 5x with the int8 net) at the price of a third copy of the rules.
