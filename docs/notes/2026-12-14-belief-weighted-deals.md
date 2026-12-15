# 2026-12-14 — Weighted deals for Grandmaster's search (pre-registration)

Written before any run. Proposal: https://claude.ai/artifact/5bDr3i4xu6XMnbdtphpLY2

**Idea.** Search imagines uniformly random deals. Weigh each deal by how likely the net
finds the on-turn plays and passes, and the Tichu-call answers, that the other seats made
so far if they held those cards (`rust/src/belief.rs`).

    weight = product over past moves of ((1 - 0.01) p + 0.01 / legal moves) ^ softness

A move the rules forbid with those cards gives weight 0. Softness levels: 1, 0.5, 0.25.
Left out: the cards the others passed each other (unknown to the net input, as in today's
play-outs), Grand Tichu calls, and declined out-of-turn bombs.

**Test 1, do enough deals survive?** Searched Decisions of net 37,376 self-play. Effective
deals = (sum w)^2 / sum w^2 at 256, 1,024, 4,096 and 16,384 deals.

- Go on: the median is at least 32 at a number of deals that costs at most 10 s a move.
- Else: no weighing of plain random deals; the trained whole-hand predictor is next.

**Test 2, do the weights find the real hands?** Softness picked on the even deals,
reported on the odd ones.

- a. 20,000 moves changed by the distilled fit of 2026-12-12 (KL 0, epoch 8) on iter26496
  self-play, priced in the real hands, in uniform deals and in weighted deals. Known error
  of uniform deals: 10.5 ± 1.4 points a change.
- b. Weight of the true deal over the mean weight of uniform deals, and the probability
  given to the true holder of each hidden card, in bot rounds and in recorded human rounds.
- Go on: the error of (a) at least halves and (b) beats uniform on human rounds too.

---

# Results (2026-12-14)

Ran on the tower, 8 threads. Check first: with the true hands and exchange, the rebuilt
past views repeat all 5,952 moves and 335 Tichu answers of 100 bot rounds.

**Test 1.** 500 searched Decisions, net 37,376. Median effective deals:

| Deals drawn | Softness 1 | 0.5 | 0.25 | Seconds a move, one tower core |
|---|---|---|---|---|
| 256 | 3 | 9 | 39 | about 0.7 |
| 1,024 | 7 | 23 | 135 | about 2.7 |
| 2,048 | 11 | 46 | 284 | 5.4 mean, 11.3 p95 |
| 4,096 | 21 | 72 | 505 | 10.8 mean, 22.0 p95 |

2,048 was added after Test 2, on the same Decisions. 256 and 1,024 are scaled from 4,096.
16,384 was stopped after 32 Decisions: 42 s a move. The spread is wide: at 2,048 deals and
softness 0.5, a quarter of the Decisions keep fewer than 10.

**Test 2a.** 20,560 changed moves of the distilled fit, 1,024 deals, net 26,496. Points per
changed move; the error is against the real hands, and the last two columns are the odd
deals only.

| | All | Error, even deals | Error, odd deals | Less error than uniform, odd |
|---|---|---|---|---|
| Real hands | -4.4 ± 2.0 | | | |
| Uniform | +4.8 ± 1.0 | +9.2 ± 3.1 | +9.2 ± 3.1 | |
| Softness 1 | -1.7 ± 1.4 | +2.4 ± 3.1 | +3.0 ± 3.1 | 6.2 ± 2.3 |
| Softness 0.5 | -1.5 ± 1.2 | +3.0 ± 3.0 | +2.8 ± 3.0 | 6.3 ± 2.0 |
| Softness 0.25 | +1.3 ± 1.0 | +5.8 ± 2.9 | +5.6 ± 3.0 | 3.5 ± 1.9 |

**Test 2b.** 1,024 deals. Probability given to the true holder, and the median factor by
which the true deal outweighs a uniform one:

| | Hidden cards, bots | Hidden cards, humans | Dragon/Phoenix/Aces, bots | Same, humans | True deal, bots | True deal, humans |
|---|---|---|---|---|---|---|
| Uniform | 0.479 | 0.492 | 0.32 | 0.33 | 1 | 1 |
| Softness 1 | 0.575 | 0.541 | 0.54 | 0.48 | 180x | 1.0x |
| Softness 0.5 | 0.565 | 0.535 | 0.52 | 0.47 | 100x | 3.7x |
| Softness 0.25 | 0.539 | 0.521 | 0.49 | 0.45 | 32x | 4.6x |

**Verdict.**

- The even deals pick softness 1 by a hair (2.4 against 3.0, far inside noise). It misses
  Test 1 at every practical number of deals and says nothing about the true deal of a
  typical human round. Softness 0.5 is used instead. That is a choice made after seeing
  the results, not the registered rule.
- Softness 0.5 with 2,048 deals passes Test 1 (46 effective deals, 5.4 s), Test 2a (error
  down 69% on the odd deals; measured at 1,024 deals) and Test 2b.
- Softness 0.25, the setting that first passed Test 1, fails 2a (error down 39%).
- About 2.8 points of error remain, within noise of zero.

Offline prices are not strength. Next is the registered match: weighted against uniform
Grandmaster. It needs a rule for Decisions where few deals survive.

---

# Step 3: the match (pre-registration, written before any match result)

`match --pools ... --b-stages 4,8,16,32,64`: Grandmaster in weighted deals against
Grandmaster as served (uniform deals, stages 4-8-16-32-64), both net 37,376, card plays
only, every deal played twice with the teams swapped. 5,000 deals, seed 20261215.

**Weighted search** (`belief::search_weighted`):

- Pool of 2,048 uniform deals, weighed. Softness 0.5; when fewer than 32 effective deals
  are left 0.25, then 0.125, then 0.0625, then uniform.
- 64 deals drawn by weight, in random order, in the served stages 4-8-16-32-64. The same
  bar for a change: lead 10, t 2.5. A deal drawn k times counts as one deal of weight k
  in the t-statistic, not as k deals.
- The same deals are weighed faster than in Test 1: a seat's moves depend only on its own
  hand, so each hand is asked once (weights identical, about 2.2 times as fast).

**Shortcut, checked first.** Step one weighs 256 deals and compares in 4, 8 and 16 drawn
ones; only alternatives still 10 points ahead go on to the 2,048. Step two is the full
version with the same seed, so the shortcut can only lose changes. It is used in the match
if it keeps at least 90% of the full version's changes on about 4,000 Decisions. Else the
match runs the full version; the shortcut is not tuned.

**Pilot.** 200 deals on another seed, for time and sanity only; not part of the result.

**Verdict.** Weighted deals are better if the 95% interval of the mean per deal lies above
zero. The interval at 5,000 deals is about ±1.7. If it straddles zero: no claim, and the
share of moves where weighted and uniform search differ says how much there was to gain.
Bots playing bots is the best case: the net that weighs is the net that moves.

**Shortcut result (before the match).** 4,000 Decisions, net 37,376, tower core:

| | Changes the net's move | Same change as full weighing | Seconds a move, mean / p95 |
|---|---|---|---|
| Uniform deals, as served | 141 | 63 of 137 | 0.17 / 0.81 |
| 2,048 weighted deals (full) | 137 | | 2.78 / 6.84 |
| The same, other seed | 145 | 97 of 137 | 2.78 / 6.80 |
| 256 first, then 2,048 | 98 | 98 of 137 (72%) | 0.90 / 4.05 |

72% is under the 90% bar, so the match runs the full version (`--pools 2048`). Weighted
and uniform search pick a different move on 3.7% of the searched Decisions; two weighted
searches with different seeds already differ on 2.1%.

---

# Do ranges hold enough information? (pre-registration, 2026-12-14)

Andries' idea: a small trained net predicts ranges per player (how many aces, a bomb or
not), and deals are dealt to match them, in milliseconds. Before any training: how much of
the gain of weighted deals is left when only the ranges of a deal are kept?

`belief_test ranges`: the moves changed by the distilled fit, as in Test 2a, on fresh deals
(seed 4, net 26,496, half of the changed moves, about 20,000). Per move 8 deals drawn by
weight as the match does (2,048 deals, softened to 32 effective). Each is dealt again at
random within its ranges for all three hands together: 5,000 random exchanges of 1 to 3
cards that keep every range and the hard facts (10 times as many changes nothing). So a
perfect ranges net is assumed, as good as the slow weighing and no better.

| Set | Ranges per hand, each set adds to the one before |
|---|---|
| 0 | none: must price like uniform deals (control) |
| 1 | aces, Dragon, Phoenix, Mahjong, Dog |
| 2 | holds a bomb |
| 3 | longest straight (none, 5-6, 7+), single cards up to the 10 (0 to 4+) |
| 4 | kings, queens, number of pairs, number of triples |

Share kept = (uniform - set) / (uniform - weighted), in points per changed move.

- Pick the smallest set that keeps at least 2/3 on the even deals. Go on to a trained net
  if it keeps at least 2/3 on the odd deals too and at most halves the uniform error there.
- If only set 4 or none does: ranges lose too much; a net would have to predict whole hands.

**First run (20,530 moves, seed 4): not settled, wrong reference.** Points per changed move;
error against the real hands (-5.9 [-7.9, -4.1]):

| Deals | Price | Error | Share kept | Even / odd deals |
|---|---|---|---|---|
| Uniform | +4.4 | +10.3 | | |
| Weighted as in the match | +2.0 | +7.9 | 1 | |
| Set 0 (control) | +4.7 | +10.6 | -0.10 | |
| Set 1 | +3.7 | +9.6 | 0.31 [-0.06, 0.63] | 0.30 / 0.32 |
| Set 2 | +3.2 | +9.1 | 0.51 [0.17, 0.87] | 0.72 / 0.39 |
| Set 3 | +2.6 | +8.5 | 0.76 [0.44, 1.14] | 0.91 / 0.68 |
| Set 4 | +2.2 | +8.2 | 0.90 [0.59, 1.29] | 1.34 / 0.65 |

By the registered rule this fails: set 2 is picked on the even deals and keeps 39% on the
odd ones; nothing halves the uniform error, the weighted deals included.

The softening to 32 effective deals, which the match uses too, gives up most of the gain of
Test 2a: the error falls by 2.4 points, not by the 6.3 at plain softness 0.5. So the match
tests a weaker version than Test 2a did, and the gain here is too small to divide up.

**Second run (registered before it ran).** The same on fresh deals (seed 6), with the sets
dealt from deals drawn at plain softness 0.5, however few count: each such deal is dealt
again within its ranges, so few distinct deals are no problem here. Shares are against that
weighing. The softened weighing is priced alongside, to confirm the point above. Same rule:
smallest set with at least 2/3 on the even deals, confirmed on the odd deals, and at most
half of the uniform error there.

**Result of the second run (20,367 moves): pass, with set 3.** Real hands -5.3 [-7.3, -3.2].

| Deals | Price | Error | Share kept | Even deals | Odd deals |
|---|---|---|---|---|---|
| Uniform | +5.1 | +10.4 | | | |
| Weighted, softness 0.5 | -0.9 | +4.3 | 1 | | |
| Weighted as in the match | +1.7 | +7.0 | 0.56 [0.42, 0.70] | 0.54 | 0.58 |
| Set 0 (control) | +5.2 | +10.5 | -0.02 | -0.04 | 0.01 |
| Set 1 | +2.2 | +7.5 | 0.49 [0.35, 0.63] | 0.40 | 0.59 |
| Set 2 | +2.8 | +8.1 | 0.38 [0.24, 0.52] | 0.31 | 0.46 |
| Set 3 | -0.2 | +5.1 | 0.88 [0.73, 1.05] | 0.70 | 1.08 |
| Set 4 | -0.5 | +4.8 | 0.92 [0.79, 1.07] | 0.90 | 0.94 |

- Set 3 is picked on the even deals (0.70, just over 2/3) and confirmed on the odd ones
  (1.08; error 10.1 to 3.9). Set 4 is the steadier choice, and little harder to predict.
- The top cards and a bomb are not enough. The shape of the hand, straights and loose low
  cards, carries the rest.
- The softening in the running match costs almost half of the gain, as suspected. Dealing
  to ranges needs none.
- This assumes ranges as well predicted as the slow weighing does, for the three hands
  together. Whether a net can do that is the next question.

**Which shape? (registered before it ran).** Third run, fresh deals (seed 8, 14,000 deals,
about 48,000 moves), same method. Each set below adds to set 1 (top cards), except 11:

| Set | Ranges per hand |
|---|---|
| 1, 3, 4 | as before |
| 5 | longest straight (none, 5-6, 7+) |
| 6 | single cards up to the 10 (0 to 4+) |
| 7 | 5 and 6 together: set 3 without the bomb |
| 8 | number of cards 2-6, 7-jack, queen-king |
| 9 | highest pair, highest triple |
| 10 | about the fewest plays to go out: one straight, full houses, the rest rank by rank |
| 11 | number of cards of every rank, suits ignored (with Dragon, Phoenix, Mahjong, Dog) |

Pick the set that keeps the most on the even deals and compare it with the others on the
odd ones, paired. A simpler set that is not worse there (95% interval of the gap holds
zero, and at least 80% kept) is preferred. Set 11 is close to the whole hand, so it shows
what any ranges could reach; whether a net can predict that much is a separate question.

**Result of the third run (47,679 moves).** Share of the gain of plain weighing kept; the
gap is in points per changed move against set 11, odd deals, 95% interval:

| Set | All | Even | Odd | Odd: gap to set 11 |
|---|---|---|---|---|
| Weighted as in the match | 0.56 | 0.56 | 0.57 | |
| 1 top cards | 0.40 | 0.43 | 0.37 | [+2.2, +4.2] |
| 5 + straight | 0.51 | 0.54 | 0.49 | [+1.6, +3.5] |
| 6 + low singles | 0.64 | 0.76 | 0.51 | [+1.5, +3.4] |
| 8 + bands | 0.64 | 0.64 | 0.64 | [+0.9, +2.7] |
| 9 + highest pair, triple | 0.67 | 0.67 | 0.67 | [+0.7, +2.5] |
| 10 + plays to go out | 0.79 | 0.79 | 0.80 | [-0.1, +1.8] |
| 7 + straight, low singles | 0.80 | 0.82 | 0.78 | [+0.0, +1.9] |
| 3 = 7 + bomb | 0.80 | 0.77 | 0.82 | [-0.2, +1.6] |
| 4 = 3 + kings, queens, pairs, triples | 0.91 | 0.85 | 0.98 | [-1.0, +0.7] |
| 11 count of every rank | 0.95 | 0.95 | 0.95 | |

- Set 11 is best on the even deals. On the odd ones sets 3, 4 and 10 are not shown worse
  and keep at least 80%, so by the rule each may replace it. Over all deals sets 3, 7 and
  10 are about 0.9 points worse than set 11 (interval above zero); set 4 is not.
- The bomb adds nothing (3 against 7). Plays to go out, one number, does as well as
  straight and low singles together.
- Recommendation: set 4, or set 11 if a net predicts it as well. Which a net can learn is
  the next test.

**Rank by rank, or each rank alone? (registered before it ran).** A net would deal slot by
slot: Dragon, Phoenix, Mahjong, Dog, then aces down to 2s; per slot it gives a chance to
every split of its unseen cards over the three hands that still fits (hand sizes, passed
cards, wishes), and suits are dealt at random (`belief::deal_by_slots`). Fourth run, fresh
deals (seed 10, 8,000 deals), 8 deals per move each:

- set 11: as before (ranks kept together, from the weighted deals).
- set 13: each slot split as often as in the weighted deals that agree on the slots before:
  a perfect net that sees what was dealt so far. Should match set 11; checks the dealer.
- set 12: each slot split as often as in all weighted deals, whatever was dealt before:
  a perfect net that predicts each rank alone.

Train the simple net (each rank alone) if set 12 keeps at least 80% and the 95% interval
of its gap to set 13 holds zero. Else train the net that sees the slots before.

**Result of the fourth run (27,227 moves).** Share kept of the gain of plain weighing:
set 11 0.99 [0.89, 1.09]; set 13 (rank by rank, sees what was dealt) 1.06 [0.93, 1.22];
set 12 (each rank alone) 0.93 [0.80, 1.10], gap to set 13 [-0.13, +1.54] points. By the
rule: the simple net (each rank alone) is good enough. Both were trained anyway.

# The ranges net (2026-12-15)

`scripts/train_ranges_net.py`, served by `rust/src/ranges.rs` (Rust and PyTorch give the
same NLL to 7 digits). Trunk 965-512-512-512, head per slot 256, 35 splits. 2,000,000 rows
of net 37,376 self-play (8 searched Decisions of 250,000 rounds), 5% of rounds held out.

| | Rank by rank | Each rank alone |
|---|---|---|
| Held-out NLL a position (uniform dealing 15.03) | 10.64 | 11.62 |
| Bot rounds: gain over uniform, nats | 3.52 ± 0.11 | 2.52 ± 0.10 |
| Human rounds (8,752 positions): gain over uniform | 1.86 ± 0.07 | 1.15 ± 0.07 |
| 64 deals, one busy desktop core | 14 ms (p95 20) | 14 ms |

The truth is e^1.86 = 6.4 times as likely under the net as under random dealing in human
rounds (the slow weighing: median 3.7 times, a different measure). Rank by rank is clearly
better at predicting, though the pricing check found little difference.

**Pricing test (registered before it ran).** The flips of Test 2a come from net 26,496, so
a ranges net is trained on 26,496 self-play the same way (2,000,000 rows), both variants.
Fresh deals (seed 12, 3,000 deals). A net passes if it keeps at least 2/3 of the gain of
plain weighing and at most halves the uniform error.

**Pricing test result (9,992 moves, seed 12).** Error against the real hands (-4.7), and
share kept of the gain of plain weighing:

| Deals | Error | Share kept |
|---|---|---|
| Uniform | +9.5 | |
| Softened weighing (the running match) | +6.3 | 0.47 |
| Plain weighing, softness 0.5 | +2.7 | 1 |
| Net 26,496, rank by rank | +0.9 | 1.27 [1.01, 1.63] |
| Net 26,496, each rank alone | +2.4 | 1.05 [0.83, 1.36] |
| Net 37,376, rank by rank (other bot) | +1.5 | 1.17 [0.94, 1.51] |

Passes. The rank-by-rank net beats plain weighing (gap -3.5 to -0.1 points).

**Match (registered before it ran).** `match --ranges net_cond --b-stages 4,8,16,32,64`:
Grandmaster searching in deals of the rank-by-rank ranges net (37,376) against Grandmaster
as served, net 37,376, 5,000 deals, seed 20261216, desktop. Same bar: better if the 95%
interval lies above zero.

**Second match (asked by Andries, registered before it ran).** The same ranges Grandmaster
against Master (the net without search), 5,000 deals, seed 20261217, desktop.

**Result: ranges Grandmaster against Grandmaster as served: +13.08 points a round
[+10.90, +15.25], 5,000 deals.** 3.6% of 187,460 searched moves changed; search 78 ms mean,
390 ms p95 on a busy desktop core (served search: about 60 ms).

**Result: ranges Grandmaster against Master: 5000 deals: +23.43 points a round [+21.64, +25.22], 3.2% of 188605 searched moves changed (4.0% not as in uniform deals), search mean 75 p95 380 ms, 2764 s**

# Against iter15360, the bot Sean has (registered 2026-12-15, before any run)

iter15360 is a v7 net, and the Rust service reads v8 only. So neither bot is ported:
`scripts/bridge_match.py` plays iter15360 in Python, built as `run_featurizer_ab` builds
it, and asks the Rust service (`tichu-service`, net 37,376) for every Decision of the
other team through /act and /call. `TICHU_RANGES` (off by default) makes the service's
Grandmaster search in deals of the ranges net. Deals are seat-swapped, the interval is
the paired bootstrap, rows 20000 on of `full_position_pool_s0_n49152`.

Bridge check, done: Rust Master against Python Master 37,376 on 30 deals gave the same
answer on every call, Schupfen, wish and Dragon (598), and on 3,944 of 3,972 plays; the 28
others were the same move in other suits (Rust breaks such ties in its own order).

Runs, in order:

1. Control: ranges Grandmaster against Python Master 37,376, 1,000 deals (rows 30000 on).
   Its interval should hold +23.4, the desktop match.
2. Control: Rust Master against iter15360, 5,000 deals. The co-train gate read +10.0
   for 37,376's learner; its interval should hold about +10.
3. **Ranges Grandmaster against iter15360, 5,000 deals (same deals as 2).** Better if
   the 95% interval lies above zero.
4. Grandmaster as served (uniform deals) against iter15360, the same 5,000 deals.

If a control misses, the bridge is suspect and 3 is not reported as a result. The ranges
net and the play-outs both assume opponents play like 37,376; iter15360 plays somewhat
differently, so 3 is not expected to equal 23.4 plus the Master gap.

**Results (2026-12-15).** Both controls pass: ranges Grandmaster against Python Master
+21.46 [+17.52, +25.27] (holds +23.4); Rust Master against iter15360 +9.21 [+5.73,
+12.42] (holds +10). **Ranges Grandmaster against iter15360: +28.11 [+24.76, +31.25]**,
play +16.80, calls +11.31. Grandmaster as served against iter15360, same deals: +14.80
[+11.26, +18.11]. The weighing match on the tower ended at +13.28 [+11.36, +15.20]
(5,000 deals), the same as the ranges net at 40 times the cost.

Decision: ADR-0051, ranges on by default in the image.
