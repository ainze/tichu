# ADR-0050: One rules engine, in Rust; training stays in Python

- **Status:** Accepted 2026-12-15 (Andries: "Implement all 6"). Built 2026-12-18: the Python engine is retired (phase 6, Andries: "Move forward with delete"); its last commit is tagged `pre-phase-6`.
- **Date:** 2026-12-14
- **Amends:** [ADR-0049](0049-grandmaster-search-in-a-rust-service.md) §3 ("Training, evaluation and the rules they use stay in Python"). Once built, it also replaces the process pool of [ADR-0026](0026-full-strength-tournament-runs-in-parallel-processes.md) for our own nets.
- **Related:** [migration plan](../notes/2026-12-14-rust-migration-plan.md) (measurements, phases, estimates), [co-train profile](../notes/2026-12-10-rust-cotrain-profile.md)

## Context

Since ADR-0049 the rules, the Featurizer and the Action Space exist twice: in Python for training and eval, in Rust for serving. They change often (24 commits since 1 November), and every change now has to be made twice and checked.

Rust runs the rules and the net input about 230 times faster than Python, on the same recorded Rounds. That alone does not make training or eval much faster. The nets take most of the time that is left, and a Rust match that asks the full net one Decision at a time on the CPU takes 55 to 60 ms a Round, the same as today's batched Python eval (56 ms, same load).

The large gain needs a different shape: one process that holds all Rounds and asks the nets on the GPU in large batches. Python cannot do that, because its game logic keeps one core busy for 8 s per rollout. The rules and net input of those Rounds take Rust about 0.05 s.

## Decision

1. **Rust owns the rules, the Featurizer, the Action Space, the Resolver and search.** There will be one implementation, used by serving, co-training, eval and the BSW Corpus replay.
2. **Python keeps training.** PyTorch, the PPO and BC updates, configs, checkpoints, reports and statistics stay. The GPU forwards of rollouts and eval also stay in PyTorch, so Rust never links to it.
3. **The two meet at batches.** A Rust module for Python (built with PyO3) holds many Rounds. It hands over arrays of Feature Vectors and legal masks, and takes back one Action Index per row. It does not mirror the Python engine's classes. A small one-Round interface exists for tests and tools.
4. **Same repository.** `rust/` becomes three crates: the core, the service and the Python module.
5. **The Python engine is the reference until the last phase.** Each phase has a parity check that must show zero differences, and can be switched back by a config option. Retiring the Python engine is its own decision, taken after the other phases have run for real.

## Alternatives

- **Everything in Rust, training included.** Rejected. Training already runs on the GPU and takes 0.8 s of a 5 s iteration. We would rebuild the PPO and BC code, and lose PyTorch, for almost no speed.
- **Keep both engines, as now.** Costs nothing today. Every rule or Featurizer change stays double work, and a missed one makes the served bot differ from the trained one.
- **Put the Rust engine under the existing Python loops.** Simpler, but it reaches about 1.4x where the batched design should reach 2x to 3x, and converting cards and actions back to Python objects eats part of that.
- **Speed up Python only.** Two small fixes are worth about 1.1x and come first (phase 0 of the plan). The rest of the Python game logic has been optimised already.

## Consequences

- A co-train window of 128 iterations should go from about 13 minutes to between 4 and 6.5 (estimated from measured parts, not yet run as a whole).
- This does not make the bots stronger by itself. The last co-train run had been level since about iteration 31,000. Faster rollouts and eval make experiments cheaper, and make search inside the training loop affordable.
- A rule or Featurizer change needs a Rust build. Developers, the job server and pinned worktrees need the compiled module that matches their code; it refuses to load on a version mismatch.
- The repository gets its first CI, because a compiled module has to be built and checked on Windows and Linux.
- After the last phase the BSW Corpus and recorded Rounds are the only outside check on the rules; there is no second engine to compare with.
- Gate opponents from before Featurizer v8 can no longer play in the new gate. They stay measurable with the old code at its git tag.

## Phase 6 (2026-12-18)

The Python engine, the Python bot service and every caller that needed them are deleted; the tag `pre-phase-6` holds them. What replaced each job:

- **Corpus build** (`parse_bsw`, `materialise_bc`, BC datasets): the Rust replay only. `--engine python` is refused.
- **Co-train and its promotion gate**: the Rust rollout and the Rust match only. `rollout_engine` and `greedy_engine` default to `rust` and refuse `python`; Wish and Dragon-give are always the net's, and forced Play Decisions are always skipped.
- **Ship checks** (`check_cotrain`, `eval_matrix`): `scripts/rust_match.py`.
- **Behavioral Drift Benchmark**: Rust arms and the Rust human replay; `ml` exports only.
- **Rule checks**: the Python engine's answers are frozen as fixtures (`rust/core/tests/data`, `tests/rust/data`). A rule change edits `rust/core` and those fixtures together, and the PR says which answers moved and why.

Card names and slots stay in Python (`tichu_training.cards`), because the corpus parser and the exports name cards; they hold no rules.
Older ADRs and notes name modules, scripts and configs that phase 6 deleted. Those paths are records, not pointers into today's tree: look them up at the tag, e.g. `git show pre-phase-6:src/tichu_engine/engine.py`.


