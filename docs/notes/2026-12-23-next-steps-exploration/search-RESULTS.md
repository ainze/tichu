# Search exploration: ceilings and settings (2026-12-17, throwaway)

Net cotrain_v8_rulesfix_iter37376 (`w37376.safetensors`). Ranges net `ranges_37376_rank_by_rank` for both
teams unless noted. Grandmaster (GM) = 2 alternatives, stages 4-8-16-32-64, override if lead >= 10 and t >= 2.5.
Every deal played twice with the teams swapped; the number per deal is A minus B, points a round,
the mean of both seatings. All arms seed 20261217, so arms share deals.

**Bar (fixed before any run):** a difference counts only if its 95% interval excludes 0.
No arm is tuned or rerun because of its result; if time runs out, whole arms are dropped from the end.

Code: `rust/src/bin/match.rs` (flags), `search.rs` (`search_full`, `play_out_with`),
`belief.rs` (`deal_by_slots_fixed`), `ranges.rs` (`dealer_fixed`), in this worktree only.
Runs on tower: `/mnt/user/tichu/jobs/20261217-explore/search`, chained by `driver.sh`
(build, then `sanity.sh`, stops if either fails), one 4-thread slot per test.

## Plan (order as set by the coordinator, 2026-12-17 13:43 UTC)

| # | Test | A | B | Deals |
|---|---|---|---|---|
| 1 | Partner-hand ceiling | GM, deals hold partner's true hand | GM | 2,000 |
| 2 | Width | GM, stages 4..256 | GM (64) | 4,000 |
| 3 | Breadth | GM, 6 alternatives | GM (2) | 4,000 |
| 4 | Opponent-model ceiling | GM, play-outs: opponents = our net / = true BC net | BC net (bc_full_corpus_v8_four_nets), no search | 4,000 each, paired by deal |
| 4b | LLR our net vs BC on BC's moves | Master (no search) | BC net | 2,000 |
| 5 | Continuation check | GM self-play, every override forked | | ~5,000 overrides (deals = 5000 x 16 / overrides in the 16 sanity deals, cap 6,000) |
| 6 | Lower bar | GM, stages 4..256, lead 4, t 2 | GM (64) | 4,000 |

## Sanity checks (passed 2026-12-17 18:38 UTC; `out/sanity/`, `out/sanity.log`, `out/driver.log`)

Two earlier attempts did not run: a compile error, then a crash in the two-net play-out
(a run answered in one team's batch was re-asked in the other's; fixed by splitting the
batch before answering). Neither produced any result.

| Check | Seed | Deals | Result |
|---|---|---|---|
| s1a: GM ranges vs identical GM ranges | 99 | 12 | every deal exactly 0 |
| s1b: both teams `--reveal` | 99 | 12 | every deal exactly 0 (9.1% of moves changed, vs 4.7% without reveal) |
| s1c: both teams `--opp-true`, B weights = same file loaded separately | 99 | 12 | every deal exactly 0 |
| s1d: both teams 256 deals, 6 alternatives, lead 4, t 2 | 99 | 6 | every deal exactly 0 |
| s2: GM vs Master, plain vs `--b-weights <same file> --opp-true` | 98 | 24 | per-deal lines identical apart from ms (tests the two-net batch split) |
| s4: `--cont --cont-check`: fork with the override + GM in all seats equals the main line | 97 | 16 | 23 overrides, 0 mismatches |
| `--reveal`: assertion in `deal_by_slots_fixed` that every dealt world gives the partner its true hand | | all runs | never fired |
| Anchor: ranges GM vs Master | 98 | 24 | +40.0 [+7.5, +72.5]; consistent with ADR-0051's +23.4 (too few deals to be a tight check) |

Partner reveal is done in `deal_by_slots`: the partner's true cards are pinned to it and only
splits giving the partner exactly its true count per slot are offered; the ranges net's
chances are renormalised over those splits, slot by slot, with no look-ahead to later
slots; the opponents' suits within a slot are random. So it is the net's per-slot
conditional, not the exact posterior given the partner's hand.

Arm 5 deal count from the rule above: 23 overrides in 16 deals -> 3,478 deals.

## Results

Points a round, A minus B, mean of both seatings per deal; 95% normal interval over deals.
ms and share changed are per searched move of the named team. Raw: tower `out/<name>.jsonl` / `.log`.

| # | Arm | Deals | Mean | 95% interval | A ms/searched move | A changed | B ms | B changed | Raw |
|---|---|---|---|---|---|---|---|---|---|
| 1 | GM knowing partner's hand vs GM | 2,000 | **+26.27** | [+22.66, +29.89] | 200 | 7.17% | 199 | 4.01% | `out/arm1_reveal.{jsonl,log}` |
| 2 | Width: 256 deals (4..256) vs 64 | 4,000 | **+3.25** | [+1.67, +4.84] | 319 | 4.44% | 190 | 3.71% | `out/arm2_width.{jsonl,log}` |

