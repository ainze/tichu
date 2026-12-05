# Co-train v8: state when paused (2026-12-05)

The v8 co-train is **paused, not finished**. This note records where it stands and
how to continue it. Featurizer v8 itself is described in
`2026-11-29-featurizer-v8-changes.md` and ADR-0046.

## Where it stands

| | |
|---|---|
| Run to continue | `C:\workbench\tichu\data\runs\cotrain_v8_reanchor_all` |
| Config | `configs/cotrain_v8_reanchor_all.yaml` |
| Stopped at | iteration 17,280 (2026-12-05 10:35), Resume Bundle verified to load |
| Promotions | 10: at 128, 384, 896, 3328, 4096, 4864, 6656, 8960, 12160, 14976 |
| Tested champion | iteration 12,160, export at `C:\workbench\tichu\data\export\cotrain_v8_reanchor_all_iter12160` |
| Latest champion | iteration 14,976, `_champion.pt` in the run dir. Not exported, no A/B yet |

The run was still improving when stopped.

## How to resume

The config has `resume: auto`; relaunching continues from the Resume Bundle. Launch
detached (a harness background task is reaped, see the detached-launch convention):

```powershell
Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='cmd.exe /c "C:\workbench\tichu\data\runs\cotrain_v8_reanchor_all\run.cmd"'; CurrentDirectory='<this worktree>'}
```

`run.cmd` sets `PYTHONPATH` to the worktree's `src` and appends to
`train_console.log` / `train_console.err`. The first lines after a resume must say
`resumed at 17280` and `gate pool restored from bundle`. The gate window at 17,280
was interrupted and reruns first (about 25 minutes) before iterations continue.

One co-train uses about 6 of the 12 GiB of GPU memory; two do not fit.

Stop rule agreed for the continuation: about 3,000 iterations without a promotion,
unless the margins against the v7 opponents are still rising.

## Results

### Ship A/B (the 12,160 champion vs the served export)

20,000 held-out deals (rows 20,000 to 39,999 of `full_position_pool_s0_n49152`),
seat-swapped, 40,000 games, four nets on each side. Result in
`C:\workbench\tichu\data\runs\ab_ship_v8_iter12160_vs_served\result.json`.

| | v8 iter 12,160 vs served v7 iter 15,360 |
|---|---|
| Total per Round | +3.20, 95% CI [+0.99, +5.45] |
| Card play | −0.46 [−1.63, +0.64] |
| Call bonus | about +3.7 [+2.0, +5.3] |

Passes the ship bar (not worse than served). The gain is call bonus; card play is
level.

### Gate, learner at the last full window (17,152; 81,920 games per opponent)

| Opponent | Margin per Round |
|---|---|
| Served v7 iter 15,360 | +5.3 [+4.0, +6.4] (card play +0.7, call bonus +4.5) |
| v7 champion iter 34,304 | +3.4 [+2.2, +4.6] |
| Own v8 BC | +20.4 [+19.2, +21.7] |

Card play against the served export, over the run: −7.6 (128), −4.1 (3328),
−2.1 (6656), −0.6 (12160), +0.7 (17152). Call bonus: −2.3 (1920 to 3328),
+0.8 (4864), +3.3 (12160), +4.5 (17152).

### The two arms, first 6,400 iterations

`cotrain_v8` moves only the play anchor on a promotion. `cotrain_v8_reanchor_all`
adds `promotion_gate.reanchor_nets: [play, schupfen, tichu, grand]`; nothing else
differs. Both start from the v8 BC.

| At iteration 6,400 | All anchors move | Play anchor only |
|---|---|---|
| vs served | −1.8 [−3.1, −0.7] | −3.0 [−4.9, −1.0] |
| vs v7 champion | −3.1 [−4.3, −1.9] | −4.5 [−6.4, −2.6] |
| vs own BC | +14.2 [+13.0, +15.4] | +11.6 [+9.8, +13.4] |

The all-anchors arm led by 1 to 2.5 points at almost every window from 3,456 on.
One run of each, so this is likely, not proven. Its lead is in the call bonus: at
5,888 the play-only arm had card play −2.7 and call bonus −1.1 against the served
export; the all-anchors arm had −3.4 and +0.6.

`cotrain_v8` was stopped at iteration 6,519 and is kept on disk
(`C:\workbench\tichu\data\runs\cotrain_v8`). There is no plan to continue it.

### BC v8 vs BC v7 (before co-train)

| Tournament, 20,000 deals seat-swapped | v8 minus v7 per Round |
|---|---|
| Policy only (rule Schupfen, no calls) | +4.51 [+3.25, +5.66] |
| Four nets | +0.88 [−1.40, +3.13]; play +2.41, call bonus about −1.5 |

## Caveats on every number above

- **0–0 starts.** Every rollout, gate and A/B game starts at 0–0, so the v8 game
  score in `team_scores` has never been exercised in co-train.
- **Grand over Grand.** The harness gives the v7 side the "never call Grand over
  partner's Grand" rule (commit af2f367, on this branch). The served bot built from
  `main` does not have it.
- **Call bonus is not the call nets.** It is the points from Tichu and Grand calls
  made or broken, so it also reflects play and Schupfen. The call nets' own share
  is not isolated.

## Open, in the order agreed

1. Continue this run; export and A/B the latest champion against the 12,160 one.
2. Head-swap test: the 12,160 champion with its BC's call nets against the
   unmodified champion, to see whether the call nets carry the call-bonus gain.
3. Next arm: real game scores in the rollouts, with the game-level reward (#114).
4. The pre-schupfen Tichu decision (#106).
5. Lower priority: a looser Schupfen KL target. Schupfen sat at its target with a
   coefficient of 1.0 to 2.0 for the whole run.

Shipping the 12,160 champion still needs: the client to send
`private_state.schupfen_given` (handoff `docs/handoffs/2026-11-15-featurizer-v8-client-and-adapter.md`)
and a server that can serve it (PR #116, see its Merge Danger).
