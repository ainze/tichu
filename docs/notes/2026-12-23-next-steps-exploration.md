# Next steps after features, search and belief: exploration results (2026-12-17 to 2026-12-23)

Exploration only. Nothing here is merged or deployed. The full ranked write-up is the Claude Doc
"Next steps for the Tichu bot": https://claude.ai/artifact/FnYsZT9qsAa4FG6YBi9HZZ

## Bottom line

The setup to take forward is **the 20M-row belief net at its current size with the combined
search settings: +17.6 points a round [15.1, 20.2] over today's Grandmaster** (4,000 deals).
The two gains stack fully (search settings alone +11.2, belief data alone +6.9). The largest
unclaimed prize is partner knowledge: search told partner's exact hand gains +26.3.

## Method

- Net `cotrain_v8_rulesfix_iter37376` everywhere. Grandmaster (GM) = on-turn plays searched,
  2 alternatives, stages 4-8-16-32-64, override at lead >= 10 and t >= 2.5, deals from the
  ranges net (ADR-0051, 2M rows).
- Every match: seat-swapped, fresh deals, seed 20261217, points a round A minus B, 95% normal
  interval over deals. Same-bot control matches gave exactly 0 on every deal.
- Bar, fixed before each run: a difference counts only if its interval excludes 0.
- All compute on `tower`, under `/mnt/user/tichu/jobs/20261217-explore` (`slot.sh`: two
  4-thread slots, 8 GB each). About 880 GM-vs-GM deals an hour per slot.

## Results

### Search (A = changed setting, B = GM unless stated)

| Test | Deals | Result |
|---|---|---|
| GM told partner's exact hand | 2,000 | +26.27 [22.66, 29.89] |
| 256 deals (stages 4..256) | 4,000 | +3.25 [1.67, 4.84] |
| 6 alternatives | 4,000 | +4.45 [3.23, 5.67] |
| 256 deals, lead 4, t 2 | 3,990 | +5.60 [3.73, 7.47] |
| Low bar on top of 256 deals (paired with the 256 arm) | 3,990 | +2.29 [1.01, 3.57] |
| All three: 6 alternatives, 256 deals, lead 4, t 2 | 4,000 | +11.15 [8.89, 13.42] |
| All three + 20M belief net | 4,000 | +17.64 [15.05, 20.23] |
| All three, 20M vs 2M belief net (both sides wide) | 4,000 | +6.84 [4.28, 9.40] |

Time per searched move on 4 tower threads: GM 164 ms; 256 deals 319 ms; 6 alternatives
346 ms; combined 565 ms on an idle server (about 1.1 s with three jobs sharing it). Not timed
on the production machine.

### Opponent model (opponents = human-imitation net `bc_full_corpus_v8_four_nets`, no search)

| GM's play-outs imagine the opponents as | Deals | Result vs that opponent |
|---|---|---|
| copies of our net (today) | 4,000 | +39.59 [35.51, 43.67] |
| the true opponent net | 4,000 | +45.51 [41.52, 49.50] |
| paired difference | 4,000 | **+5.92 [3.88, 7.95]** |

This is a ceiling: the opponent model was exact. Log-likelihood ratio (imitation net vs our
net) on 72,640 of the imitation net's choices: mean 0.84 nats a choice, sd 2.8. It shows two
nets can be told apart, not that one real person can be modelled.

### Continuation check (GM self-play, 3,478 deals, 4,823 overrides)

Search's imagined lead for an override: 58.4. Real-hand gain of the override: +42.7
[38.9, 46.5] if the plain net finishes the round, +25.9 [22.6, 29.3] if GM finishes it.
Difference -16.8 [-19.9, -13.7]. Deeper search was not tested.

### Belief data (ranges net, 965 -> 512x3, held-out set = 99,999 rows of the original 2M)

| Training rows | NLL, bot rounds | NLL, human rounds | Match vs the 2M net (4,000 deals) |
|---|---|---|---|
| 0.25M | 12.58 | 13.09 | -7.40 [-9.40, -5.41] |
| 1M | 11.32 | 12.61 | |
| 2M (current) | 10.66 | 12.18 | 0 (control exactly 0) |
| 4M | 10.02 | 12.06 | +2.15 [0.18, 4.13] |
| 6M | 9.75 | 11.91 | +2.48 [0.50, 4.46] |
| 20M, epoch 9 of 30 | 9.52 | | +5.91 [3.89, 7.93] |
| 20M, epoch 25 of 30 (job killed, exit 137, cause not established) | 9.31 | 11.66 | +6.89 [4.86, 8.91] |
| 20M, hidden 1024, all 30 epochs | 9.15 (train 8.83) | | |

Further matches: 20M vs 6M +2.84 [0.88, 4.80]. Hidden 1024 vs hidden 512, both 20M:
**+0.10 [-1.84, +2.05]**, so width does not pay. 6M vs 2M belief with the human-imitation
net as opponents: +2.87 [0.78, 4.96] (paired), so the gain held against a different style.
Hidden 1024 at 4M rows, 10 epochs: 10.28 vs 10.22 for 512. Fine-tuning the 4M net on
130,944 human rounds: human held-out NLL 12.06 -> 10.88 (never played in a match).

Human rounds: 51,967 held-out rows from the BSW archive, split by game.

### Distillation retest (labels from ranges deals; closed by Andries on 2026-12-13, this is a second null)

131,755 labelled Decisions. Labels are good: served-rule override rate 4.14%, real-hand gain
per override +41.2 [37.9, 44.5]. Fine-tuned nets vs net 37,376, no search, 20,000 deals:
chosen fit -0.44 [-1.65, +0.77], runner-up +0.36 [-0.74, +1.47]. Whether the fit failed to
learn the labels or failed to generalise was not separated.

## Recommendation

1. Ship the combined search settings (after timing them on the production machine).
2. Ship the 20M belief net at its current width. Data moves the belief net; width does not.
   Gains had not levelled off at 20M (6M -> 20M was worth +2.8).
3. For human opponents: play their seats in the play-outs with the human-imitation net, and
   tune the belief net on human rounds. First check that the imitation net predicts real
   human moves clearly better than our net does.
4. Research direction: partner knowledge (inference from passing and play, and passing
   conventions), against the +26.3 ceiling.
5. Bigger policy net: one bounded imitation-first test at most. No evidence for it here.

Not now: old-recipe distillation, search inside play-outs, real-time modelling of one
opponent.

## Open

- Combined settings not timed on the production machine.
- 20M net not played against human-like opponents; human-tuned net never played.
- No test involved a real person or an outside bot (Sean's bot would be the real check).
- Bombs out of turn were never searched; game-score awareness (issue 114) untouched.

## Where things are

- Nets (Rust-loadable safetensors), on tower: `belief/nets/{cur,n4m,n6m,n20m,n20m_h1024}.safetensors`.
- 20M training rows, on tower: `belief/data/part1.*` and `gen9001..gen9009.*` (seeds 9001..9009,
  250k deals x 8 rows each; deal ids offset by k x 1e6 so none is held out).
- Raw logs, on tower: `search/out/` (arm1..arm10), `belief/out/`, `distill/`.
- This folder's subfolder `2026-12-23-next-steps-exploration/`: the three working notes
  (`*-RESULTS.md`; the search one was not updated past arm 2, this file supersedes it), the
  probe code as patches against commit a20857c (`search-probes.patch`, `belief-match.patch`),
  the belief training scripts, the distillation code, and the tower job scripts.
- CPU training of 20M rows under an 8 GB cap ran at 63 min an epoch (page thrash); with 22 GB
  and 8 threads the 1024-wide net ran at about 48 min an epoch.
