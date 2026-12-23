# Distillation retest with ranges-net labels (exploration, 2026-12-17)

Throwaway measurement. Nothing ships. Code: `rust/src/bin/labels.rs`, `rust/src/bin/duel.rs`,
`scripts/distill_retest.py` (this worktree). Runs on `tower` under
`/mnt/user/tichu/jobs/20261217-explore/distill`.

## Rules fixed before any label was looked at

- **Labels.** Net 37,376 self-play (Master, decile 9), up to 6 random searched Decisions a
  deal (on-turn, a choice, not a Bomb Window). Candidates: the net's move, then the next
  two moves with a *distinct* logit (several card choices for one intent share a logit;
  plays without a logit are skipped). Each played out in the same 32 deals of the ranges
  net (`ranges_37376_rank_by_rank`), no early dropping, and once in the real hidden hands.
  Play-outs by net 37,376 on all seats. Seeds: pilot 7301, labels 7302, matches 7303+.
- **Gate (step 2).** Override = the served rule over the 32 deals: best alternative with
  mean lead >= 10 points and paired t >= 2.5. Gain = real-hand play-out of the override
  minus real-hand play-out of the net's move. Deal-clustered 95% interval of the gain per
  override. Interval touching or below 0 -> stop: nothing to distill.
- **Grid (step 3).** Old recipe (`train_search_distill.py`, 10 epochs, batch 1024, clip 3,
  OneCycle, AdamW, objective = candidate-softmax x clipped 32-deal advantage + KL(anchor ||
  new)), lr {1e-4, 3e-4} x KL {0.01, 0.03, 0.1}. Split by deal id: `deal % 10 == 0` select,
  `== 5` sealed, rest train.
- **Choosing.** Primary: the (setting, epoch) with the highest select-half *real-hand* gain
  per Decision (net's pick among the three scored moves; real play-out of it minus that of
  the net's move). "Too noisy to choose by" is fixed now as: the chosen entry's own
  deal-clustered 95% interval on the select half includes 0. In that case choose instead
  by the select-half imagined (32-deal) gain per Decision, and say so. The sealed half is
  scored once, for the chosen fit only.
- **Runner-up.** The best epoch (same criterion) of the grid setting with the same lr and
  a KL weight at least 3x the chosen one (if the chosen has KL 0.1, a KL 0.3 fit at the
  same lr is trained for it).
- **Judge (step 4).** `duel`: tuned net on team A's on-turn plays only (calls, Schupfen,
  wish, Dragon, Bomb Windows stay 37,376), against 37,376, no search, 20,000 fresh deals
  each seat-swapped. Control first: the same file on both sides must give exactly 0 on
  every deal. Positive = 95% interval above 0, negative = below, else no claim.
- **Step 5** only if step 4 is positive: Grandmaster (ranges deals, play-outs by the new
  net) against Grandmaster 37,376, 3,000 deals.

- **Mechanics (added before the pilot ran; the whole chain is one slot job,
  `scripts/distill_pipeline.sh`, because the shared queue starved single jobs for 6 h).**
  Pilot 100 deals twice (seed 7301): full-net and int8 imagined play-outs. Stop unless the
  real-hand play-out of the net's own move repeats the played round on >= 99% of rows and
  the Python `policy.pt` picks the Rust move on >= 98%. Imagined play-outs by the int8 net
  (as served search) if it is >= 1.5x faster, else the full net; real-hand play-outs always
  by the full net. Size: 500k Decisions if one slot hour yields >= 250k, else 120k
  (20,000-odd deals). Duel control 1,000 deals seed 7303; duels seed 7304; Grandmaster
  seed 7305.

## Results

### Pilot (seed 7301, 100 deals, 4 tower threads) — measured

- 598 Decisions (2 skipped: fewer than two distinct logits); 453 with 3 candidates, 145 with 2.
- Real-hand play-out of the net's own move repeats the played round on 598/598.
- Python `policy.pt` (export iter37376) on the Rust-emitted features + mask picks the Rust
  move on 100% of 598 rows.
- Speed: full-net imagined play-outs 2.58 Decisions/s, int8 7.86/s (3.05x) -> int8 by the
  rule; 28k Decisions a slot hour -> target 120k (22,000 deals, about 4.2 h).

Pilot-only preview (598 Decisions, not a result): served-rule override rate 4.7%, real-hand
gain per override +40 [+5, +76] on 28 overrides.


(first pipeline attempt died on a shell quoting bug in the stage after the pilot; fixed,
added a smoke test of every later stage on the pilot rows, requeued). Smoke passed
2026-12-17 23:10 UTC; label run started (22,000 deals, int8 imagined play-outs).

### Step 1, labels — measured

22,000 deals (seed 7302), **131,755 Decisions** (6 a deal, a handful skipped for fewer than
two distinct logits). Cost: 11 chunks x about 24.5 min = **4.5 h of one 4-thread tower slot**
(8.1 Decisions/s; int8 imagined play-outs, 3 x 32 + 3 real play-outs per Decision). Real-hand
play-out of the net's own move repeats the played round on 100% of rows.

### Step 2, gate — measured (PASSED)

Served rule (lead >= 10, t >= 2.5) over the 32 ranges-net deals:

| | Value [95% deal-clustered] |
|---|---|
| Override rate | 4.14% (5,451 of 131,755) |
| Real-hand gain per override | **+41.2 [+37.9, +44.5]** |
| Imagined gain per override (same 32 deals that chose it) | +65.2 [+63.7, +66.8] |
| Real-hand gain per Decision | +1.70 [+1.56, +1.85] |
| Pick on 16 deals, priced on the other 16: override rate / fresh imagined / real per override | 3.3% / +50.4 [+48.5, +52.4] / +38.7 [+34.9, +42.5] |
| Plain argmax of the 32-deal mean: override rate / real gain per override | 35.3% / +4.4 [+3.0, +5.7] |
| Any alternative, real minus net's move | -26.6 [-27.4, -25.7] |

The ranges-net labels are right in sign in the real hands, but still optimistic: picked on
16 deals, the other 16 price an override at +50.4 [+48.5, +52.4], the real hands at +38.7
[+34.9, +42.5]. (Imagined play-outs by the int8 net, real ones by the full net.) The
2026-12-13 figure of -5.6 is not a like-for-like contrast: it priced the old *fit's* changed
moves, not uniform-search overrides, and uniform search was itself +7.5 over Master, so a
uniform-label gate might also have passed. Gate passed; on to the grid.

### Step 3, grid — measured

Train 105,397 Decisions, select 13,175 (deal % 10 == 0), sealed 13,183 (== 5). About 6 min a
setting on the slot (35-40 s an epoch). Select half, points per Decision [95% deal-clustered];
best epoch by real-hand gain, and epoch 10:

| lr | KL | best epoch: real / imagined / flips | epoch 10: real / imagined / flips |
|---|---|---|---|
| 1e-4 | 0.01 | ep 8: +0.42 [-0.15, +1.00] / -0.05 / 6.6% | +0.37 [-0.21, +0.95] / -0.06 / 6.7% |
| 1e-4 | 0.03 | ep 8: +0.46 [-0.05, +0.97] / -0.03 / 5.0% | +0.46 [-0.05, +0.97] / -0.02 / 5.1% |
| 1e-4 | 0.1 | ep 4: +0.17 [-0.23, +0.58] / +0.04 / 3.0% | +0.03 [-0.40, +0.45] / -0.01 / 3.2% |
| **3e-4** | **0.01** | **ep 6: +0.68 [+0.03, +1.33] / -0.03 / 9.0%** | +0.45 [-0.21, +1.11] / -0.11 / 9.3% |
| 3e-4 | 0.03 | ep 4: +0.49 [-0.11, +1.09] / -0.12 / 6.6% | +0.31 [-0.31, +0.94] / -0.04 / 7.0% |
| 3e-4 | 0.1 | ep 7: +0.49 [-0.00, +0.98] / -0.07 / 4.6% | +0.44 [-0.04, +0.92] / -0.04 / 4.6% |

Imagined (32-deal) gain on held-out Decisions is about 0 in every cell (all within +-0.21; one
cell, lr 3e-4 KL 0.01 epoch 1, is -0.21 [-0.39, -0.02]):
the fits change 3-9% of moves, but not toward the moves search prefers on unseen positions.

- **Chosen** by the rule: lr 3e-4, KL 0.01, epoch 6 (criterion "real": its own interval
  excludes 0, barely; it is the max of 60 noisy entries).
- **Runner-up**: lr 3e-4, KL 0.03 (3x), best epoch 4.

**Sealed half, scored once** (13,183 Decisions, 2,200 deals), chosen fit:

| | Points per Decision [95%] |
|---|---|
| Net, real hands | **+0.15 [-0.55, +0.84]** |
| Net, imagined (32 deals) | +0.18 [-0.01, +0.37] |
| Net changes the move | 8.3% (real +1.8 [-6.6, +10.2] per change) |
| 32-deal search, served rule, real hands (what there is to learn) | +1.67 [+1.23, +2.12] |
| same, imagined | +2.66 [+2.36, +2.97] |

The net keeps about 9% of search's real-hand gain, interval through 0.

### Step 4, matches — measured

`duel`, tuned net on team A's on-turn plays only, against net 37,376, no search, 20,000 deals
(seed 7304) each played twice with the teams swapped; points a Round, 95% interval:

| | Result | Team A on-turn choice moves changed vs 37,376 |
|---|---|---|
| Control: 37,376 on both sides (1,000 deals, seed 7303) | exactly 0 on every deal | 0 |
| **Chosen (lr 3e-4, KL 0.01, epoch 6)** | **-0.44 [-1.65, +0.77]** | 9.1% (68,920 of 756,019) |
| Runner-up (lr 3e-4, KL 0.03, epoch 4) | +0.36 [-0.74, +1.47] | 6.5% (48,508 of 747,223) |

Both intervals hold 0: **no claim** either way. Step 5 (Grandmaster against Grandmaster) is
not run: its precondition (step 4 positive) failed.

### Verdict

Measured:

- Search's labels (served rule, 32 ranges-net deals) are good in the real hands: +41 an
  override, +1.7 a Decision.
- Six fine-tunes of the old recipe learned about none of that on held-out positions
  (imagined gain about 0 in every cell; sealed real +0.15 [-0.55, +0.84] against +1.67 for
  the search itself).
- Matches: chosen -0.44 [-1.65, +0.77], runner-up +0.36 [-0.74, +1.47]. No claim. Per
  changed move the chosen fit is worth -0.25 [-0.96, +0.45] (1.72 changes a team-Round).

Like-for-like with 2026-12-13, the fit's own changed moves:

| | Imagined, per change | Real, per change | Match |
|---|---|---|---|
| Old chosen fit (uniform labels, net 26,496) | +5.0 | -5.6 | -17.4 |
| New chosen fit (ranges labels, net 37,376, sealed) | +2.2 [-0.2, +4.5] | +1.8 [-6.6, +10.2] | -0.4 [-1.6, +0.8] |

Inferred:

- With realistic labels the fits are harmless rather than harmful, consistent with the
  uniform labels causing the old losses (confound: the base net differs, 26,496 then, 37,376
  now).
- The upper end of the chosen fit's interval, +0.77, is about 3% of what ranges Grandmaster
  gains over Master (+23.4). This recipe at this size does not move search's gain into the net.
- Hypothesis, NOT measured: most label mass is the 35% of Decisions where an alternative has
  a small noisy positive 32-deal mean (+4 real a change), while the strong 4% overrides are a
  small part of the gradient. Test to separate "did not fit" from "did not generalise": the
  chosen fit's imagined gain on its own training half.

### Deviations from the plan

- Alternatives are the next two moves with a *distinct logit* (card variants of one intent
  share a logit); 24% of rows (145 of 598 in the pilot) have only two candidates.
- Imagined play-outs by the int8 net (the served search's net; 3x faster); real-hand play-outs
  by the full net.
- "Override" in the gate = the served rule (lead >= 10, t >= 2.5); plain argmax of the mean is
  reported too (+4.4 a change, also above 0).
- Selection used real-hand gain *per Decision* on the select half. Read as gain *per changed
  move* (gain / flip rate), the pick would have been lr 3e-4 / KL 0.1 / epoch 7 (+10.6 against
  +7.6 a change); its per-Decision interval touches 0, so the fallback rule would have
  applied there. Not run as a third match.
- A new binary `rust/src/bin/duel.rs` (two weight files, on-turn plays only) instead of
  editing `match.rs`; `rust/src/bin/labels.rs` is new too.
- Everything after the build ran as one chained job holding one shared 4-thread slot for
  about 6.4 h (23:10-05:31 UTC), because single jobs waited 4-6 h in the queue. The first
  attempt died on a shell quoting bug after the pilot and was requeued (pilot reused); a live
  edit of the running script fixed a directory-name clash.
- Both duels use the same 20,000 deals (seed 7304), so the two results are not independent.
- Control was 1,000 deals, not 20,000.

Artifacts: `runs/distill/` (JSON results, training logs, pipeline log); labels and fits on
the tower in `/mnt/user/tichu/jobs/20261217-explore/distill/{labeldata,fits,data}`.