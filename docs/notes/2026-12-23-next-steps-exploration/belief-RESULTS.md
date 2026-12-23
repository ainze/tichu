# Belief data-scaling exploration (2026-12-17)

Setup (measured): CPU training on tower (4 threads) runs ~9.9k rows/s; belief_test gen ~47 deals/s (8 rows/deal) on 4 threads.
Gen: seeds 9001, 9002, 9003, 250k deals each, chained in one slot (~1.5 h each). Original seed unknown (part1.bin deal ids 0..249999; file has no seed).
Rows of original set: 1,999,987; held out = deal%20==0 -> 99,999 rows (matches the log).
Subsets: nested by hash of the deal id, train deals only.

## Plan/cut rule (written before results)
Order of priority: f1.0 repro -> subsets 1/16,1/8,1/4,1/2 -> null match (200 deals) -> 4M -> 8M -> hidden-1024 -> matches (1/8 net, largest net) -> human fine-tune.
Recipe is the original one (AdamW lr 1e-3, OneCycle over 30 epochs, patience 3, batch 4096), stopped by patience. Epoch count and stop reason logged per arm.
If time runs short: cut sizes/arms (1024 first, then 8M, then match deals), never the checks (repro, null match, held-out set identity).
Caveat: OneCycle is defined over 30 epochs but stopping is at ~epoch 14, so lr is still high at stop; larger sets stop later in the cycle.
Deal ids of new data are offset by 1,000,000 per chunk so none can fall in the held-out set (held out = original deal%20==0).
Interpretation: tower slot budget makes 1 slot busy with gen for ~4.5 h.

## Step 2: subsets of original 2M (CPU, tower), same recipe, held-out 99,999 rows (deal%20==0)
Reproduction f1.0: best val 10.6558 (epoch 9 of 13 run, stopped by patience), train 9.9972. Original GPU run: 10.6446 / 9.8697 (best epoch 11). Run-to-run noise ~0.01.
| train rows | deals | val NLL | train NLL | epochs run (best) |
|---|---|---|---|---|
| 118,731 (1/16) | 14,842 | 12.9992 | 11.8523 | 8 (4) |
| 237,483 (1/8) | 29,686 | 12.5813 | 11.5532 | 8 (4) |
| 474,979 (1/4) | 59,373 | 12.1284 | 11.3708 | see log |
| 949,969 (1/2) | 118,747 | 11.3243 | 10.3306 | 11 (7) |
| 1,899,988 (1) | 237,500 | 10.6558 | 9.9972 | 13 (9) |
Caveat: small sets get few steps/epoch (29 steps at 1/16), so patience-3 stops after ~90 steps at high lr; small-size points are partly schedule-limited.

## Null match (symmetry check)
200 deals, seed 4242, current ranges net on both sides, Grandmaster ladder 4,8,16,32,64 both: +0.00 [+0.00, +0.00] (identical games, as expected when both sides are the same bot). 835 s for 200 deals on 4 contended threads -> ~4.6 h per 4000-deal arm.

## Deviation (gen volume)
gen under contention ran ~2.5 h per 250k-deal chunk (not 1.5 h). Cut to 2 chunks (seeds 9001, 9002): total 6M rows (2M original + 4M new), so the large-size points are 4M and 6M, not 8M.

## Data validity (measured)
Seed check: gen with seeds 0,1,2,3,4,5,12,42,20261215 (150 deals each) did NOT reproduce any part1.bin deal, so original seed/settings could not be established; new chunks use seeds 9001, 9002 (deal ids offset +1e6, +2e6 so none is held out).
f1.0 net (trained on part1 only) scored on the first 100k rows of gen9001: 10.6765 NLL (held-out part1: 10.6558) -> new data same distribution, no overlap with training data.

## Match 1/8-size net (237k train rows, val 12.58) vs current net (2M, val 10.64)
4000 deals, seed 20261217, both teams ranges Grandmaster ladder 4,8,16,32,64 (--b-ranges added in match.rs): **-7.40 [-9.40, -5.41] points a round** (A = 1/8 net). 16,796 s.

## Early large-size
4M rows (part1+gen9001, 3.9M train rows): val 10.0346 at epoch 18 and still falling (run in progress).

## 4M rows (part1 + gen9001), 3,899,970 train rows (487,500 deals)
best val 10.0191, train 9.4777 (stopped by patience after epoch 25 of the 30-epoch cycle; 5.1 min/epoch). Held-out set identical (99,999 rows).

## Match 4M-row net (val 10.019) vs current net (2M, val 10.656)
4000 deals, seed 20261217 (same as the 1/8 arm), both teams ranges Grandmaster ladder 4,8,16,32,64: **+2.15 [+0.18, +4.13] points a round** (A = 4M net). 13,281 s. (3500-deal interim read +2.81 [+0.75, +4.87].)
Strength vs val NLL so far (relative to the 2M net): 12.58 -> -7.40; 10.656 -> 0 (null: +0.00); 10.019 -> +2.15.

## Extrapolation (explore/fit.py; 6 measured points up to 3.9M train rows; EXTRAPOLATION, not measured)
Power law E + A*N^-a: fits on N>=475k / >=950k / all -> 20M total rows: 8.8-9.0; 200M: 7.4-7.8 (E 3-6 fitted from 3 to 4 points, poorly determined).
Log-linear a - b ln N (b~0.9-1.0 nats per e-fold): 20M: 8.4-8.7; 200M: 6.1-6.6 (no floor, implausible at 200M).
Per doubling of data the measured held-out drop is 0.80, 0.67, 0.64, 0.64 nats (1/16..4M), decreasing slowly.

## Human data (read-only + extraction done)
archive.zst: 2,417,553 BSW games (5.65 GB, copied to tower). human_shard.py (one random round/game, replayed by engine) extracted 130,9xx rounds (4.0k dropped of 135k games) in ~25 min on 4 procs. `belief_test gen --rounds FILE` already converts such rounds to training rows (deal id = line number). Row gen + fine-tune (finetune_human.py, game-held-out by crc32(game)%20==0) queued but NOT run: slot starvation.

## Not run (slot starvation 20:30 -> 02:30, both slots held by other agents' jobs): 6M net, hidden-1024 pair (4M, epochs=10, 512 control), human fine-tune.
