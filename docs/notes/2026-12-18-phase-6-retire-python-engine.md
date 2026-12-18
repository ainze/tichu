# Phase 6: retiring the Python engine (plan)

- **Date:** 2026-12-18
- **ADR:** [ADR-0050](../adr/0050-one-rules-engine-in-rust-training-in-python.md), point 5
- **Status:** Done 2026-12-18 (PRs 141 to 144). The plan below is kept as written; [ADR-0050](../adr/0050-one-rules-engine-in-rust-training-in-python.md) "Phase 6" says what replaced each part.

## Where we are

The condition in ADR-0050 is met. `cotrain_v8_rust` ran 50,000 iterations with the rollout and the gate in Rust. Its champion, iter 49,408, plays the rules-fix champion iter 37,376 to **+0.62 [−0.24, +1.47]** over 80,000 deals (Rust match). Phases 2 to 5 passed their bars.

Three packages go: `tichu_engine` (the rules), `tichu_ml` (Agents, registry, RuleAgent) and `tichu_inference` (the Python service and `MLAgent`).

## What still uses them

I built the list from what must keep working, not from a grep. The entry points are `train_cotrain` (Rust rollout and gate), `materialise_bc --engine rust`, `parse_bsw`, `train_bc`, `train_calls`, `train_schupfen`, `export_model` and `rust_match`.

- **Import closure.** 94 modules are reachable from those entry points, and 41 of them import one of the three packages.
- **Runtime trace.** A 2-iteration co-train on Rust, gate included, calls into them from only these places:
  - **deals:** `full_position_pool` (deck, `GameState`);
  - **card bits:** `rust_rollout._bits`, `rust_match` (cards, card slots);
  - **gate opponents:** `rust_match`, `greedy_gate` (`MLAgent` to load an export), `opponent_files` (registry);
  - **schupfen and legality:** `cotrain.act_schupfen_batch` and a few legality calls.
- **Python rollout still in use.** The critic warmup at the start of a fresh run still plays Python Rounds (`collect_rollout` in `_critic_warmup`).

| Area | Files | Plan |
|---|---|---|
| Card notation, card slots, deck shuffle | `cards`, `card_slots`, `deck` (no rules) | **Keep**, moved to a small `tichu_training.cards` module. The deal stream for a seed stays the same, so old seeds and pools still mean the same deals. |
| Co-train on Rust | `cotrain`, `policy`, `rust_rollout`, `greedy_gate`, `opponent_files`, `rust_match`, critic warmup | **Port.** Warmup goes on `collect_rollout_rust`. Opponents load an export's weights directly instead of through `MLAgent`. |
| BC data | `bc/dataset`, `bc/parallel_dataset`, `bsw/rust_replay` | Rust path exists. **Drop** the Python path. |
| Call and schupfen data | `bc/call_emit`, `bc/schupfen_training`, `bsw/replay` | **Port.** Both still go through the Python replay and featurizer. Without a port they could not be rebuilt. |
| BSW parsing | `bsw/parser`, `records`, `tokens`, `to_parquet` | **Keep.** They only use card notation and combination types, so they move onto `tichu_training.cards`. |
| Featurizer, Action Space | `featurizer`, `action_space`, `concrete_resolver`, `perfect_info` | **Keep the constants** (dims, columns, Action Index tables). **Drop the code** that computes from a `GameState`; Rust does it. |
| Frozen Featurizers | `featurizer_v5_frozen`, `featurizer_v7_frozen` | **Delete.** v7 nets (iter15360) can no longer play. The Rust gate already takes only v8. |
| Reports | `check_cotrain`, `eval_matrix`, `tournament`, `play`, `play_full`, `drift_recorder`, `drift_human`, `move_prediction`, `decision_tape`, `parity` | **Your choice, question 2.** Each one either moves to Rust matches (the `Table` log has every Decision) or is deleted. |
| Search | `value_search`, `determinize`, `search_labels`, `search_distill`, `full_state_value`, `bomb_moments` | **Question 3.** Changed in the last two weeks. Grandmaster search already runs in Rust. |
| Stopped experiments | piKL, pMCPA, vine, forced-action probes, `behavior_bias*`, `blunder_miner`, `heuristic_probes`, `caller_pressure_probes`, `belief_chooser`, `engine_world`, `selfplay`, `exploration`, `agent`, `correction/corpus`, `trick_stakes`, `card_counting`, `belief/rich_history`, Python `ppo/rollout` | **Delete**, kept under a git tag. None changed after 2026-11-15, except the Python rollout (2026-12-07), which is the switch-back path. |
| Scripts | 45 of them import the packages | **Delete**, kept under the same tag. All are one-off diagnostics; no README, config or pipeline calls them. |
| Python service | `tichu_inference`, `docker/Dockerfile`, `serve_inference`, `configs/serve_*.yaml`, both compose files | **Delete.** Production already runs the Rust image: `scripts/deploy.py` builds `rust/Dockerfile`. |
| Ranges net | `scripts/train_ranges_net.py`, `belief_test gen` | **Unaffected.** Training uses only torch and numpy, and positions come from Rust. |

### Tests

There are 1,829 tests.

- **Delete:** about 360 engine tests (26 of 27 files in `tests/engine`), 110 inference tests and 16 `tichu_ml` tests.
- **Check each file:**
  - 16 of 24 files in `tests/eval` touch the packages;
  - 54 of 147 files in `tests/training`;
  - 2 of 8 files in `tests/scripts`.

  Each file is ported, deleted with its module, or rewritten against Rust.
- **Replace:** the engine tests are the real loss, because `cargo test` has no tests today. The Rust tests in `tests/rust` compare Rust with Python, and the Python side is the part being deleted. Before anything goes, their answers are frozen into fixtures (stage A).

## Stages

Each stage is one PR and can be reverted on its own. A revert is only easy until the first rule change that exists only in Rust.

**A. Before deleting anything (additive, 4 to 6 days)**

1. **Phase 5 for real.**
   - Rebuild the whole BC corpus with `--engine rust` into a new directory, `materialised_full_v8_rust`.
   - Compare it row by row with `materialised_full_v8`. So far only 3,100 games have been compared.
2. **Call and schupfen data on Rust.**
   - The Rust replay already gives schupfen Decisions. It needs the Grand Tichu and Tichu call rows too.
   - Parity check against the Python materialisers.
3. **Frozen reference.**
   - Record Python's answers as fixture files: recorded Rounds with legal masks, Feature Vectors, scores and Action Indexes.
   - Cover the 9 `.tch` fixtures, the rule-fix cases from `tests/engine`, and a random sample.
   - Add `cargo test` in `rust/core` that replays them, and run it in CI. This keeps an outside check once the second engine is gone.
4. **Co-train on Rust only.**
   - Port the critic warmup, deals, card helpers and gate opponent loading.
   - Run the 2-iteration trace again. It must show no calls into the three packages.
5. **Reports you keep.** Port them to Rust matches (question 2).

**B. Delete stopped experiments (1 day).** Tag `pre-phase-6` first; pushing the tag needs your OK. Then delete the experiments, the 45 scripts and their tests.

**C. Delete the Python service (half a day).**
- `tichu_inference`, `docker/Dockerfile`, the compose files, the `serve_inference` script entry, `configs/serve_*.yaml` and `tests/inference`.
- Update the README and USEFULL_COMMANDS.

**D. Delete the engine (1 to 2 days).**
- `tichu_engine`, `tichu_ml`, the frozen Featurizers and the Python rollout and replay.
- The `rollout_engine`, `greedy_engine` and `engine` switches become Rust only.
- Mark ADR-0050 done, and write down that a rule change now goes into `rust/core` with a new fixture.

**Total:** 6.5 to 9.5 days, close to the plan's 4 to 8 days. Most of it is stage A.

## Questions for Andries

1. **PR 135** has been open three days. Phases 2 to 5 are local commits stacked behind it, and stage A builds on them. Merge it, or should I push phases 2 to 5 now as PRs stacked on it?
2. **Reports.** Which do you still use?
   - `check_cotrain`;
   - `eval_matrix`;
   - the tournament;
   - the drift benchmark and the behaviour sensitivity probe;
   - the decision tape.

   The rest go.
3. **Search code.** Does the search thread still need `value_search`, `determinize` and `search_labels` in Python?
4. **The tag.** May I push `pre-phase-6` to GitHub before stage B?
