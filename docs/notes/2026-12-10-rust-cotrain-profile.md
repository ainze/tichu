# 2026-12-10 — Where a co-train iteration spends its time (Rust question)

Question (Andries): what would a Rust engine gain in co-training?

**Answer: little on its own, at most about 1.15–1.2x more iterations per day.**
The game logic a Rust port would replace is only about 15% of an iteration. The
two bigger costs are shipping trajectories between processes (about 37%) and
the networks' forward passes on CPU (about 23%). A Rust engine doesn't touch either.

## Method

All on the desktop (Ryzen 7600X, 6 cores / 12 threads), code at `be58dc2`
(the `cotrain_v8_rulesfix` worktree), config `configs/cotrain_v8_rulesfix.yaml`.
Scripts in `scripts/profiling/`:

- `phase_timing.py`: runs the production CLI on a copy of the config (scratch
  run dir, gate off, critic warm-up off) for 12 iterations and times every phase.
- `worker_timer.py`: one rollout chunk exactly as a pool worker runs it, timing
  the weights load, the net forward passes (`nn.Module.__call__`) and pickling the
  result. Run alone and as 10 copies at once (production load).
- `rollout_profile.py`: cProfile of one chunk, bucketed by source (only used to
  split the non-forward part; cProfile inflates Python-heavy code).

## Results

Production run log (`runs/cotrain_v8_rulesfix/ppo_log.csv`, 10,944 iterations,
32.8 h): median iteration 8.4 s, mean 10.8 s. The difference is the greedy promotion
gate (about 335 s every 128 iterations), **about 22% of wall time**. Its split was not measured.

Scratch iteration, mean of iterations 3–12 (fully accounted, 6.62 of 6.68 s):

| Phase | Seconds | Share |
|---|---|---|
| Rollout `collect` (10 workers) | 5.07 | 76% |
| Build batch | 0.44 | 7% |
| PPO update (GPU) | 0.78 | 12% |
| Resume bundle + weights save + positions | 0.33 | 5% |

Inside the rollout, one worker's 51-round chunk under 10-worker load (10 runs):
wall 2.1–2.8 s, of which net forward 1.25–1.73 s (**about 61%**), weights load 0.02 s,
and then **pickling the trajectories takes 0.5–0.7 s for about 400 MB per worker**
(about 4 GB per iteration). Solo, the chunk takes 2.0–2.2 s with forward at 59–60%.

So the 5.07 s rollout splits roughly as:

| Part | Seconds | Share of iteration | Rust helps? |
|---|---|---|---|
| Net forward on CPU (in workers) | ~1.5 | ~23% | no |
| Engine, legality, featurizer, policy glue (in workers) | ~1.0 | ~15% | **yes** |
| Trajectory transfer: pickle, pipe, unpickle in main | ~2.5 | ~37% | no (fixable in Python) |

cProfile split of the non-forward worker time: engine about 50%, "other" builtins about 20%,
featurizer about 15%, policy glue about 15%.

## Ceilings (replaced cost set to zero)

| Change | Iteration (6.7 s scratch) | Speedup |
|---|---|---|
| Rust engine + featurizer + glue, nothing else | ~5.7 s | ~1.17x |
| Compact trajectory transfer (Python: arrays/float16/shared memory) | ~4.2 s | ~1.6x |
| Both | ~3.2 s | ~2.1x |
| Both + batched GPU inference for the rollout | ~2 s | ~3x |

The gate is profiled in its own section below.

Production's 8.4 s vs scratch 6.7 s is unexplained (1.7 s). Possible causes are
background load during the production run, or later-run rounds that differ from
BC-start rounds.

## Reading

- A Rust port is mainly worth it as an **enabler**. With a fast engine, one process
  can play all 512 games in lockstep and batch every forward pass on the idle GPU,
  which removes both the transfer cost and most of the CPU inference. On its own, it
  buys about 15%.
- The cheapest real win is the trajectory transfer: about 400 MB per worker per
  iteration is far more than the game data needs, probably full float32 feature
  vectors.
- In iterations per day, counting the gate as unchanged (mean 10.8 s/iteration, from
  the log): now about 8,000. Rust alone (−1.0 s) gives about 8,800. The transfer fix alone
  (−2.5 s) gives about 10,400. Both give about 11,700.

## Promotion gate (profiled 2026-12-10, `scripts/profiling/gate_timer.py`)

A gate worker plays lockstep, seat-swapped games with the deployed MLAgent. I measured
iter9728 against iter12160, 100 deals (200 games) per worker.

| | Solo (2 runs) | 10 at once (production load) |
|---|---|---|
| ms per game | 35.4–35.9 | 43.5–47.3 (mean 45.1) |
| Net forward share | 41% | 43% |
| Python game logic share | 59% | 57% |

cProfile split (solo, inflates Python): engine 32%, torch 31%, builtins 17%, agent glue 15%,
featurizer 5%.

So the gate is **more Python-bound than the rollout**, and Rust would speed up its game
play by up to about 2.3x (57% removed). But game play explains only part of a window. A window
plays 4,096 deals × 2 × 4 opponents = 32,768 games, which is about 150 s at 45 ms/game on 10
workers. The log shows about 335 s per window, so **about 185 s per window is not game play**.
Likely causes are pool start-up (10 spawned workers loading torch and TorchScript), exporting
the live nets, the v7 opponent's frozen featurizer, and the bootstrap. None of that was measured.

### Overall, per 128-iteration window (1,075 s iterations + 335 s gate = 1,410 s)

| Change | Saves | Window | Speedup |
|---|---|---|---|
| Rust (engine, featurizer, glue) in rollout and gate | 128 + 85 s | ~1,200 s | ~1.18x |
| Compact trajectory transfer | 320 s | ~1,090 s | ~1.3x |
| Both | ~535 s | ~875 s | ~1.6x |

The ~185 s of unexplained gate overhead per window (13% of wall) is the next thing to measure.

## Where the gate's extra time goes (measured 2026-12-10, `scripts/profiling/gate_window_timer.py`)

In the production log, a gate window adds about 280 s, and that is flat across the whole run.
(The earlier 335 s came from the mean minus the median, which overstated it.) I timed one
full-size window from the real CLI in scratch: **273 s**.

| Step | Time per window |
|---|---|
| Exporting learner + 4 opponents to TorchScript | ~4 s |
| Verdict (pooled bootstrap) | 0.1 s |
| 4 tournaments, one per opponent | 270 s (65–69 s each) |
| ... of which `Pool()` start-up | **81 s (20.3 s each)** |
| ... of which worker init + game play | ~190 s |

Each opponent gets a brand-new 10-process spawn pool from `collect_pair_deltas`. The
`Pool()` constructor alone takes 20 s (the rollout pool's takes 0.1 s). The likely cause is
that the 4,096 gate positions and agent builders go in `initargs`, which spawn pickles
once per worker, synchronously. The game play itself is ~37 s per opponent (8,192 games at
45 ms over 10 workers). That leaves ~10 s per opponent for worker init (imports, TorchScript
load) and tail imbalance.

**Fix (plain Python, no Rust):** create one pool per window (or a persistent gate pool),
and send positions as a seed or file instead of `initargs`. That saves about 80–110 s of the
273 s, which is ~7–8% of total wall time.

Updated per-128-iteration window (1,075 s iterations + 273 s gate ≈ 1,350 s):

| Change | Saves | Speedup |
|---|---|---|
| Gate pool fix | ~100 s | ~1.08x |
| Compact trajectory transfer | ~320 s | ~1.3x |
| Rust (engine, featurizer, glue) in rollout + gate | ~210 s | ~1.18x |
| Pool fix + transfer fix (pure Python) | ~420 s | ~1.45x |
| All three | ~630 s | ~1.9x |

## Fixes made and measured (2026-12-10, later)

Andries asked for the two pure-Python fixes. Results on the same scratch setup:

| | Before | After |
|---|---|---|
| Gate window (4 opponents, 4,096 deals x2) | 273 s | **205 s** |
| `Pool()` start-up per gate opponent | 20.3 s | 0.05 s |
| Rollout `collect` per iteration | 5.07 s | **4.61 s** |
| Whole iteration (no gate) | 6.68 s | **6.08 s** |

Per 128-iteration window: 128 × 6.68 + 273 = 1,128 s before, 128 × 6.08 + 205 = 983 s after,
so **~1.15x** (about 1,000 more iterations a day at production speed).

**Correction to the transfer analysis above.** The "~400 MB per worker" was measured with
plain `pickle`, which writes the whole batch storage for every row view. The pool
doesn't use plain pickle: torch registers a shared-memory reducer, so the real transfer was
much cheaper than estimated. My first fix (clone every step tensor) made it *worse* (rollout
10.9 s), because every small tensor then got its own shared-memory segment. The shipped fix
sends numpy copies by value (`trajectories_to_numpy` / `trajectories_from_numpy`). Instrumented
`collect`: the last worker finishing → `collect` returning is now 0.15–0.29 s.

**And the real cost:** in the real pool, workers *compute* for 4.3–4.7 s per 51-round chunk.
My "10 at once" standalone timings (2.1–2.8 s) were not truly concurrent, because Start-Job
launches were staggered by import time. So with 10 workers on 6 physical cores, the rollout is
compute-bound under SMT contention, and there is no large hidden overhead left.

That raises the Rust ceiling: about 40% of worker compute is engine, featurizer and glue
(~1.8 s of a 6.1 s iteration), plus ~85 s of gate play per window. A Rust ceiling is about
**1.35x** on top of these fixes, and moving the CPU forward passes to the GPU is the other big
slice. Untested and cheap: whether 6 or 8 rollout workers beat 10 on this 6-core CPU.

Also seen: `drift_arms.py` passes positions through `initargs` the same way (not changed).
On a 300-deal pool, `RuleAgent` serial vs parallel deltas differ in 6/600 games, before and
after this change (pre-existing; the 30-deal parity test still holds).

## Worker count and GPU batching (measured 2026-12-10)

**Rollout workers** (512 games, numpy transfer, `collect` wall, 4 iterations each):
6 → 5.6–6.1 s, 8 → 4.7–4.8 s, **10 → 4.7 s**, 12 → 4.7–4.9 s. The current 10 is already best.

**One process, all 512 games, nets on the GPU** (`scripts/profiling/gpu_rollout_probe.py`):
11.4–12.0 s per rollout. The nets take 3.4–3.9 s and the Python game loop 8 s,
single-threaded. Bigger batches don't help when the Python half can't be parallelised, so
this is the design that would need Rust.

**The pool, each worker's nets on the shared GPU** (`scripts/profiling/gpu_pool_probe.py`,
same lockstep collector, 3 timed reps each after warm-up):

| Workers / device | 512-game rollout |
|---|---|
| 10 / CPU (today) | 4.26–4.53 s |
| 6 / GPU | 3.21–3.33 s |
| **10 / GPU** | **2.63–2.65 s** |
| 12 / GPU | 2.83–2.92 s |

So a GPU-backed pool cuts the rollout by ~1.7 s (~40%). Peak extra VRAM for 10 workers is
~3.2 GB (6.95 GB in use at peak vs 3.8 GB idle, RTX 4070 12 GB). That needs checking alongside
the GPU update step in a real run. Per 128-iteration window: 128 × ~4.4 + 205 ≈ 770 s vs
983 s now (≈1.28x more), or ≈1.47x vs before today's fixes. The gate's MLAgent games
(43% forward) could get the same treatment, but that wasn't tested.

Not built into training yet: it needs a `rollout_device` option in `ParallelRollout`
(nets to cuda in `_init_worker`, inputs/outputs moved around each forward, the way the
probe's `OnDevice` wrapper does it).

## Gate games on the GPU (measured 2026-12-10, `scripts/profiling/gate_gpu_probe.py`)

One gate opponent's tournament: 4,096 deals × 2, iter9728 vs iter12160, lockstep MLAgent,
pool start-up excluded. Each worker's TorchScript nets are wrapped to run on the shared GPU.

| Workers / device | Game play | Mean delta |
|---|---|---|
| 10 / CPU (today) | 47.9 s | +1.17 |
| 6 / GPU | 43.0 s | +1.17 |
| **10 / GPU** | **30.9 s** | +1.17 |
| 12 / GPU | 29.7 s | +1.17 |

The mean delta is the same on CPU and GPU (greedy agents). With 4 opponents, that's ~68 s
saved per window: gate ~205 s → ~137 s.

### All together, per 128-iteration window

| State | Iterations | Gate | Window | vs this morning |
|---|---|---|---|---|
| This morning | 128 × 6.68 s | 273 s | 1,128 s | 1.00x |
| Today's fixes (committed) | 128 × 6.08 s | 205 s | 983 s | 1.15x |
| + GPU rollout + GPU gate (probed) | 128 × ~4.4 s | ~137 s | ~700 s | **~1.6x** |

## Built and measured end to end (2026-12-10, `scripts/profiling/e2e_speed_run.py`)

New config options, all default off: `rollout_device`, `promotion_gate.greedy_device` and
`promotion_gate.greedy_observe_every`. I ran a real co-train on a scratch copy of the config
for 16–17 iterations with `greedy_every: 4`, so windows 1–3 play only {champion, bc} and
window 4 plays all four opponents.

| | Rollout GPU + gate GPU | Rollout GPU + gate CPU |
|---|---|---|
| Iteration (no gate) | 4.8–5.5 s | 4.9–5.2 s |
| Gate window, 2 opponents | 439 s (first), 91 s, 79 s | 109, 107, 105 s |
| Gate window, 4 opponents | not captured | 201 s |
| Peak VRAM (12.3 GB card, ~1.8 GB desktop) | **11.85 GB** | 10.8 GB |

- The GPU rollout works: 6.08 s → ~5.0 s per iteration. That's less than the probe's 4.4 s,
  because the real loop also loads weights, converts to numpy and runs alongside the update.
- The GPU gate is **not worth it yet**. Each opponent still spawns a fresh 10-worker pool, so
  every pool pays CUDA start-up and TorchScript warm-up. The first window cost ~330 s extra,
  and steady state saved only ~15 s per opponent. It also pushed VRAM to 97% of the card.
  To make it pay, the gate would need one persistent pool reused across opponents.
- Thinning the observe-only opponents works as designed. On 3 of 4 windows they're skipped
  (their stream shows n=0), and the promote decision only uses champion and bc.

Recommended settings: `rollout_device: cuda`, `greedy_observe_every: 4`,
`greedy_device: cpu`. Per 128-iteration window, that's 128 × ~5.0 s + (3 × 107 + 201) / 4 ≈
**770 s** vs 983 s with only the earlier fixes, and 1,128 s this morning (**≈1.46x**).

## Shared pool for the gate (`greedy_shared_pool`), measured 2026-12-10

The gate's tournaments run on the rollout workers (`collect_pair_deltas(pool=...)`), so no
gate pool is started. With `rollout_device: cuda` + `greedy_device: cuda`, the first
2-opponent window took **2,088 s** (vs ~107 s on CPU). The next iterations slowed from 4.8 s
to 8–10 s, and VRAM sat at **11.66 / 12.28 GB at 100% utilisation**, so it was spilling into
shared system memory. Each rollout worker then holds its CUDA context, the rollout nets,
both gate agents and the caching allocator's reserve. Ten of those don't fit in 12 GB beside
the desktop and the update. I stopped the run.

Verdict: on this 12 GB card the gate stays on CPU (`greedy_device: cpu`, own pool). The
shared-pool code is kept (tested, default off). It would only pay off with a larger GPU or
fewer, bigger gate workers.

## Shared-pool gate with rollout-sized chunks + cache release (2026-12-10)

It fits now (peak 11.92 / 12.28 GB, so still 97%). 2-opponent windows take ~85 s (vs ~107 s CPU gate),
and the 4-opponent window 177 s (vs 201 s). But the 2–3 iterations after each gate run slow from ~5 s
to 7–13 s, which eats about half the gain. Net ≈ 10–15 s per 2-opponent window. Not worth the VRAM risk.

## Inference server benchmark (`scripts/profiling/inference_server_bench.py`)

One GPU process holds the play net and the critic. W CPU workers send one request per lockstep step
(51 rows, play + perfect-info critic features) through shared memory, and the pipe carries only counts.
The server merges every request that is ready at the same moment into one GPU batch.

| Setup | Round trip | Worker wall vs pure game logic | Server batches |
|---|---|---|---|
| 1 worker, no logic | 1.59 ms | — | 51 rows |
| 10 workers, no logic | 2.78 ms | — | 287 rows |
| 10 workers, 9 ms logic/step, blocking | 2.82 ms | 2.38 s vs 1.80 s (+32%) | 82 rows |
| 10 workers, 9 ms logic/step, **2 groups pipelined** | **0.37 ms effective** | **1.99 s vs 1.80 s (+10%)** | 98 rows |
| 10 workers, 4 ms logic/step, blocking | 2.82 ms | 1.37 s vs 0.80 s (+71%) | 131 rows |

- The round trip is ~1.6 ms even with no load. Most of it is Python on both sides: the pipe, the
  `torch.cat`, the host-to-device copies and syncing the result back. The GPU math is a small part.
- Pipelining hides most of it: only +10% over pure game logic.
- **The server is the next ceiling.** It was busy 88% of the wall time in the pipelined run, at ~1.7 ms of
  Python+copy per batch. The real co-train makes ~4 net calls per step (play, schupfen/calls, critic, opponent
  nets). Unless those are merged into one request per step, a single Python server would saturate.
- Memory: one process with one copy of the nets instead of ten.
