# ADR-0049: Grandmaster searches its plays, and the bot service is in Rust

- **Status:** Accepted. Built 2026-12-14 (not deployed on that date). §3 is amended by [ADR-0050](0050-one-rules-engine-in-rust-training-in-python.md): training and evaluation now run on the same Rust engine, and the Python service is deleted. §4 is amended by [ADR-0051](0051-grandmaster-deals-with-a-ranges-net.md): the imagined deals come from a ranges net.
- **Date:** 2026-12-14
- **Related:** [ADR-0003](0003-easy-difficulty-is-a-baseline.md), [ADR-0027](0027-docker-serving-decile-mapped-single-bc-checkpoint.md), [search learnability](../notes/2026-12-12-search-learnability-preregistration.md)

## Context

Value Search on top of the policy wins points at play time, and distilling that gain back into a net failed, so it is only available by searching while serving. A search is hundreds of network forwards plus the rules of as many turns. In Python that took 0.35 s on average and 1.2 s for slow moves (16 imagined deals, 2 cores), one search at a time.

## Decision

1. **A fifth Difficulty: `grandmaster`.** The same net and Skill Decile as `master`, plus search. Its model id is `<model>+search<deals>`, so results of different search sizes are credited apart.
2. **Only on-turn Play Decisions with a choice are searched.** Calls, the Wish, the Dragon give, Schupfen and Bomb Windows keep the policy's answer. Measured on real hands over 1,200 deals, search gained nothing clear on calls, the Wish, the Dragon give or Schupfen; on Tichu calls the imagined deals promised +4.3 a round that did not exist. Bomb Windows were not measured.
3. **The whole service is written in Rust (`rust/`).** Same web API. Training, evaluation and the rules they use stay in Python; the Python service stays for local use, without this Difficulty.
4. **64 imagined deals, stopping early.** The policy's move is compared with its two next choices; a choice that does not lead by 10 points after 4, 8, 16 or 32 deals is dropped. Play-outs use an int8 copy of the net; the candidate moves always come from the full net.
5. **The policy's move is always ready.** It is served when the time limit passes (queueing included) or the search fails. The `search` field of the `/act` answer and `tichu_search_total` say which happened.

Matches with `cotrain_v8_rulesfix_iter37376`, every deal played twice with the teams swapped, points a round:

| Match | Difference (95%) | Deals |
|---|---|---|
| 16 deals against Master | +4.30 [+2.76, +5.84] | 5,000 |
| full net and no early stop against this search, both 16 deals | +0.20 [-2.06, +2.45] | 2,000 |
| 64 deals against 16 | +4.26 [+2.54, +5.97] | 5,000 |
| 128 deals against 64 | +0.63 [-0.73, +2.00] | 5,000 |

## Consequences

- The rules, the featurizer and the action space now exist in Python and in Rust. A change to any of them, or to the shape of a net, needs the same change in `rust/`, followed by the replay checks in `rust/README.md`. The service refuses weights stamped with another featurizer or action-space version.
- The service needs a CPU with AVX2. `scripts/deploy.py` checks the server for it.
- The int8 net and the imagined deals differ from PyTorch's, so Grandmaster can pick another move than a Python search would. Everything else answers the same.
