# 2026-12-14: Plan for moving the hot path to Rust

Decision record: [ADR-0050](../adr/0050-one-rules-engine-in-rust-training-in-python.md) (Accepted 2026-12-15). Being built phase by phase.

## Short answers

**Should we drop Python for Rust?** Move everything that plays Tichu to Rust. Keep training in Python. PyTorch does that work on the GPU, and Rust would not make it faster.

**What does it give us?** One set of rules instead of two, co-training about 2 to 3 times faster, and eval matches in minutes on the desktop. It does not make the bots stronger by itself.

**What are the main risks?** A rule or net input that differs slightly and quietly ruins a training run; a compiled module that does not match the Python code next to it; and weeks spent on speed while the open question is what to train on. Each has a check below.

**How long?** About 2 to 3 weeks to a faster co-train (phases 0 to 4), and 3 to 6 weeks for everything. You can stop after any phase and keep what is built.

**Is it strange for the GitHub repository?** No. Python with a Rust core is common: Polars, Pydantic and Hugging Face Tokenizers are built that way. The history stays, and GitHub's language bar shifts gradually (Rust is about 4% of the code today).

## Where the time goes today

Measured on the desktop (Ryzen 7600X, RTX 4070 12 GB) on 2026-12-14. Another job was using 10 of the 12 CPU threads, so absolute CPU times are too high; the comparisons were made under the same load. Scripts: `scripts/profiling/` and `rust/src/bin/replaybench.rs`.

### Rules and net input, same 300 recorded Rounds

| | Python | Rust |
|---|---|---|
| Legal moves, Feature Vector, Action Indexes and the step, per Decision | 260–268 µs | 1.1 µs |
| Per Round | 21–22 ms | 0.09 ms |

About 230 times faster. Half of these Rounds use barely shuffled decks, so bombs are more common than in real play.

### One co-train iteration

The last 8,300 iterations of `cotrain_v8_rulesfix`: median 5.0 s, mean 6.1 s. The difference is the promotion gate, about 136 s every 128 iterations. One window of 128 iterations takes about 780 s.

| Part of the 5.0 s | Seconds | Source |
|---|---|---|
| Rollout, 512 Rounds, 10 worker processes | ~3.45 | what is left |
| Building the batch | 0.44 | profile of 2026-12-10 |
| PPO update on the GPU | 0.78 | profile of 2026-12-10 |
| Saving weights and state | 0.33 | profile of 2026-12-10 |

Inside one rollout worker (51 Rounds, nets on the GPU, run alone: 2.8 s):

| | Share |
|---|---|
| Nets, including copies to and from the GPU | 37% |
| Rules: legal moves, step, Action Indexes | 28% |
| Python bookkeeping around them | 15% |
| Feature Vectors | 11% |
| Sampling, loading, converting | 9% |

Two wastes showed up that need no Rust:

- **Tichu calls are asked one at a time.** 178 calls cost 0.43 s of the 2.8 s. In batches they should cost about 0.1 s.
- **Every Feature Vector is computed twice**, once for the policy and once inside the critic's input. That is about 0.16 s.

### What the GPU needs

| Rows in one batch (policy, critic, sampling, copies) | 64 | 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|---|
| ms | 2.2 | 2.8 | 2.8 | 3.8 | 6.7 |

In 512 real self-play Rounds, a Round had 56 net Decisions on average and 104 at most. If every Round always offers its next Decision, that makes 241 batches, or **0.62 s of GPU work per rollout**.

### Why a Rust engine alone is not enough

| Plain eval, one CPU thread | ms per Round |
|---|---|
| Python, batched (as in the gate) | 56 (35 on an idle machine) |
| Rust, full net, one Decision at a time | 55–60 |

The full net takes 0.5 to 1.1 ms per Decision on a CPU thread, in any language. The int8 net takes about 0.1 ms, but it is not the net we train and serve, so a gate cannot use it. So the plan puts the nets on the GPU in large batches.

## Expected gain

| | Iteration | Gate | 128-iteration window | Speedup |
|---|---|---|---|---|
| Today | 5.0 s | 136 s | ~780 s | 1x |
| The two Python fixes | ~4.4 s | 136 s | ~700 s | ~1.1x |
| Rust engine inside today's workers | ~3.5 s | ~90 s | ~540 s | ~1.4x |
| **One Rust process, nets in GPU batches** | 1.9–2.7 s | 20–40 s | 260–390 s | **2x–3x** |

These are estimates from the measured parts. The last row assumes a rollout of 0.7 to 1.2 s the same update and save times as now, and most of the batch building gone because Rust delivers the rows already stacked. Phases 3 and 4 measure it for real before anything is switched over. 10,000 iterations would take 6 to 8.5 hours instead of 17.

Other gains:

- **Single rules.** 24 commits touched the rules, Featurizer, Action Space or Resolver since 1 November. Each would now be needed in two languages.
- **Eval on the desktop.** A match of 20,000 deals takes about 45 minutes on the CPU job server. On the GPU it should take a few minutes. The job server has no GPU, so plain matches there gain less than 2x.
- **Search inside training.** Grandmaster beats Master by 7.5 points a Round, but learning from search needed 12 to 14 hours of Python play-outs for one set of labels. Rust search exists already and does not depend on this plan.
- **Corpus rebuilds.** Building the v8 training data took 36.5 hours, and we have done that for each new Featurizer. How much of it is game logic and how much is disk is not measured.

**What it will not do:** the last co-train run had been level since about iteration 31,000. More iterations of the same recipe would probably not have helped.

## Target layout

```text
rust/
├── core/       # rules, Featurizer, Action Space, Resolver, search, CPU nets
├── service/    # the web service (today's image)
└── python/     # the module Python imports: many Rounds in, arrays out
src/
├── tichu_training/   # PyTorch: BC, PPO, co-train
├── tichu_eval/       # statistics and reports on top of Rust matches
└── tichu_engine/     # reference until phase 6, then gone
```

```text
rollout (Python)
  rounds = tichu_rs.Rounds(deals, seeds)
  while batch := rounds.next()        # Rust: steps every Round, skips forced moves
    logits = net(batch.features, batch.mask)     # PyTorch on the GPU
    rounds.answer(sample(logits))     # Action Indexes back to Rust
  PPO update                          # unchanged; its rows can stay on the GPU
```

The Rust service already has the rules, the v8 Featurizer, the Action Space, the Resolver, Bomb Windows, the Easy bot and search. A replay of 2.35 million Python steps showed no difference. Still missing:

- sampling support: separate masks for what may be sampled and what the net sees at a Bomb Window;
- the critic's input (all four hands);
- Grand Tichu Decisions and the Starting-Position Pool as inputs;
- errors instead of panics on an illegal action;
- the lenient replay rules for the BSW Corpus (missing passes, missing Dragon gives, late bombs);
- the full list of plays in a Trick, which some reports read.

## Phases

Days are working days of building, checking and your reviews. For scale: the Rust service (3,900 lines) took one evening and night, but the checks and matches around it took longer than the code.

| Phase | Result | Days | Continue if |
|---|---|---|---|
| 0. Python fixes | Batched Tichu calls, one Feature Vector per Decision | 0.5–1 | rollout faster, same choices in tests |
| 1. Foundation | Three crates, Python module, version check, CI on Windows and Linux | 1–2 | the module builds and loads on desktop, job server and CI |
| 2. Parity | Corpus Rounds and past rule bugs replayed in both engines | 2–3 | zero unexplained differences |
| 3. Eval and gate | Matches in one process on the GPU | 2–3 | same verdicts as Python, and at least 3x faster |
| 4. Co-train rollout | `rollout_engine: rust` option | 3–5, plus ~2 days of runs | the A/B below, and at least 1.7x faster windows |
| 5. Corpus and BC data | Replay and materialising in Rust | 3–5 | sample rows identical to Python's |
| 6. Retire the Python engine | One engine | 4–8 | your decision, after a full co-train on Rust |

- **Phases 0 to 4** are 8.5 to 14 days and give the speed.
- **Phase 1** waits for the open Rust work (belief-weighted deals, the ranges check) to land, because moving files into three crates would conflict with it.
- **Phase 5** is best done together with the next Featurizer version, when the data has to be rebuilt anyway.
- **Phase 6** is the widest change: 61 other source files, 31 scripts and 101 test files import the Python engine. Many belong to experiments that were stopped (piKL, pMCPA, vine, forced-action probes). I recommend deleting those and keeping them under a git tag, not porting them.

Phases 3 and 4 are where the plan can fail on speed. If phase 3 misses its bar, stop there: the parity tools and CI are still useful.

### What happens to each package

| Package | After phase 4 | After phase 6 |
|---|---|---|
| `tichu_engine` | Reference, and used by everything not yet moved | Gone |
| `tichu_training` | Co-train rollout on Rust; Featurizer and Action Space still double | Nets, PPO, BC, configs. Rules, Featurizer and Action Space come from Rust |
| `tichu_eval` | Gate and matches on Rust | Statistics and reports |
| `tichu_inference` | Python service and `MLAgent` still there, to compare with | Gone; the Rust service serves |
| `tichu_ml` | Unchanged | Gone; the Easy bot is already in Rust |
| `tichu_export` | Unchanged | Stays; also writes the weights for the Rust service |

The frozen v5 and v7 Featurizers and the Belief Model code go with the Python engine, unless we still need them by then.

## Parity checks

1. **Recorded self-play.** The existing `trace_check`, on at least 5 million steps, from random play and from the current champion. It compares legal moves, Action Indexes, Feature Vectors, masks, scores and every field of the GameState.
2. **Real games.** Replay 1 million Rounds of the BSW Corpus in both engines. Python's lenient replay picks the actions and records them; Rust replays the recording. Compare final scores, legal moves and Feature Vectors at every step. The lenient replay itself is ported in phase 5.
3. **Illegal moves.** Feed both engines wrong actions and check that both refuse. Today the Rust engine assumes a legal action.
4. **Engine tests.** The 360 existing tests use the Python engine's classes, which the Rust module does not copy. Phase 2 turns the cases for each rule fix since May into recorded Rounds that both engines must replay. The other tests move to Rust in phase 6.
5. **Answers.** Give both sides the same logits. The chosen action, the call and the sampled log-probability must match.

Every check must report zero differences, or a written reason for each. Checks 1 and 3 to 5 run in CI on a small sample. The full set runs before each switchover and after each rule change.

**During the migration**, a rule change goes into both engines in the same pull request, with check 1 attached.

## Before switching over

Torch does not give bit-identical results across processes, and the two rollouts draw random numbers in a different order. So after the parity checks the comparison is statistical.

- **Eval and gate:** play the same 20,000 deals with both, greedy. The mean margins must agree within 0.5 points a Round. Then run both gates side by side for 10 windows and compare the verdicts.
- **Rollout:** 20,000 Rounds from each with the same weights. Compare reward, number of Decisions per kind, call rates, bomb rates, entropy and critic error, each within its confidence interval.
- **Co-train:** resume the same snapshot twice, once per engine, for 2,000 iterations. Play the two results against each other on 80,000 held-out deals. Accept Rust if the lower end of the 95% interval is above −1.5 points a Round. Past matches of 20,000 deals had intervals of ±1.3 to ±2.2, so 80,000 should give about ±0.6 to ±1.1, enough for an equal result to pass. One run each also carries run-to-run noise, so a near miss means repeating it, not arguing about it.
- **Serving:** the service already runs on this engine. After the crates are split, its existing answer check must still show zero differences.

The old path stays available behind the config option until phase 6.

## Builds

| Place | How |
|---|---|
| Desktop (Windows, Python 3.15) | Build with Cargo in the worktree and put the module in that worktree's `src/`, ignored by git. No global install: an editable install can point at another worktree, and installs made from inside the Claude app end up in a private copy. |
| CPU job server (Linux) | Build once per commit in Docker and ship the module with the code snapshot. |
| CI (GitHub Actions, new) | Rust tests, module build and a small parity run on Windows and Linux for every pull request. No GPU tests. |
| Service image | `rust/Dockerfile`, with paths changed for the new crates. |

- The module is built against Python's stable interface, so one build should serve every Python version from 3.11. PyO3 0.29 lists support for Python 3.15 beta; phase 1 checks it with our 3.15.3.
- Windows locks a loaded module. A running co-train must keep its own worktree, as it does now, or a rebuild fails.
- The service's CPU nets need AVX2. The module does not need them for GPU work, so it should check at first use, not at import.

## Risks

| Risk | What we do |
|---|---|
| A small difference in rules or net input silently spoils training | Checks above with zero tolerance; the co-train A/B; the old path one option away |
| The compiled module does not match the Python code | It carries the Featurizer and Action Space versions and a hash of its source, and Python refuses to load another |
| The speed does not arrive | Phase 3 tests the same design on the simpler case first, with a bar to stop at |
| Time goes into speed, not strength | Phases are separate; strength work can go first or in between. The GPU is the shared resource, so the A/B in phase 4 needs about 5 free hours plus the match |
| Experiments get harder to write in Rust | Nets, losses, rewards and statistics stay in Python. Only rule and net-input changes need Rust |
| GPU memory (12 GB) | Should drop, since one process replaces ten that each hold the nets. Measured in phase 4 |
| No second engine after phase 6 | The BSW Corpus replay stays as an outside check, plus recorded Rounds kept in the repository |
| Old v7 opponents | The gate drops iteration 15,360 (v7) and keeps the v8 reference. The v7 Featurizer is not ported |

## What I need from you

1. Accept or change ADR-0050.
2. Say how far to go now: phases 0 to 4, with a separate decision on 5 and 6, is my recommendation.
3. Say whether strength work should go first. Phase 0 is worth doing before the next co-train either way.
