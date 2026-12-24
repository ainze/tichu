# Strength tournament: 20M belief net, wide search, endgame solver

Every bot plays net `cotrain_v8_rulesfix` iter 37,376. Points per round, 95% interval, each deal
played twice with the teams swapped. Seed 20261223 (not used to pick any setting), same decks in every match.

| Bot | vs Master (no search) | vs Grandmaster | Gain over Grandmaster, both measured against Master (paired) |
|---|---|---|---|
| Grandmaster (64 deals, 2M ranges net) | +23.01 [20.96, 25.06] | 0 | 0 |
| + endgame solver | +23.32 [21.27, 25.37] | +1.27 [1.06, 1.48] | +0.31 [0.15, 0.48] |
| + 20M belief net | +30.80 [28.59, 33.00] | +5.78 [3.69, 7.86] | +7.79 [5.52, 10.06] |
| + wide search | +33.07 [30.44, 35.70] | +8.54 [6.29, 10.79] | +10.06 [7.65, 12.47] |
| all three | +43.23 [40.43, 46.02] | +18.94 [16.40, 21.48] | +20.22 [17.33, 23.10] |

4,000 deals per match. All three vs the same bot without the solver: +1.36 [0.98, 1.75], 1,500 deals.

- Wide search: stages 4 to 256, `--alternatives 6 --min-lead 4 --min-t 2`. Grandmaster: stages 4 to 64.
- Time per searched move on tower (4 cpus per match): Grandmaster mean 164 ms, p95 0.81 s; all three mean
  540 ms, p95 about 3.15 s. Not timed on the production machine.
- Checks: a bot against itself scores exactly 0 on every deal; the first 10 deals of the 2026-12-22
  wide + 20M match replay identically.
- Raw results: tower `/mnt/user/tichu/jobs/20261223-tournament/out`.
