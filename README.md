# Tichu AI

This is a complete training and inference stack for a card-playing AI for the four-player partnership card game **Tichu**. It learns by watching humans play (behavioral cloning), gets stronger by playing against itself (co-training), and serves its moves over a small HTTP service.

This README is written for someone who isn't an expert in machine learning or in the game. It explains what each piece does, in what order to run things, and what to expect at each step.

---

## Table of contents

1. [What this project does](#what-this-project-does)
2. [How the pieces fit together](#how-the-pieces-fit-together)
3. [Installation](#installation)
4. [The command-line tools](#the-command-line-tools)
5. [End-to-end training pipeline](#end-to-end-training-pipeline)
6. [The inference HTTP service](#the-inference-http-service)
7. [Project layout](#project-layout)
8. [Running the tests](#running-the-tests)
9. [Known limitations and deferred work](#known-limitations-and-deferred-work)

---

## What this project does

**Tichu** is a partnership trick-taking card game played with a 56-card deck (the standard 52 cards plus four special cards: Mahjong, Dog, Phoenix, Dragon). Two players sit across from each other and play as a team against the other two players. A round involves passing cards before play (called **schupfen**), optionally announcing a "Tichu" bid that doubles or halves your score depending on whether you go out first, and then playing combinations of cards until three of the four players have emptied their hands.

The project does three things:

1. **Learns to play** by watching about 2.4 million recorded games from a real online Tichu server (BSW), and training neural networks that imitate the human players.
2. **Gets stronger by self-play.** The co-train lets those networks play against each other and improves all of them together with reinforcement learning ([ADR-0034](docs/adr/0034-full-stack-cotraining-ppo.md)). Every champion comes from this stage.
3. **Serves moves** to the website in five difficulties. The strongest, Grandmaster, also looks ahead: it imagines the hidden hands and plays its best candidate moves out before choosing ([ADR-0049](docs/adr/0049-grandmaster-search-in-a-rust-service.md), [ADR-0051](docs/adr/0051-grandmaster-deals-with-a-ranges-net.md)).

The rules of the game are written once, in Rust (`rust/core`), and used by training, matches and the service alike. Python only trains networks ([ADR-0050](docs/adr/0050-one-rules-engine-in-rust-training-in-python.md)). The terms used here are defined in [GLOSSARY.md](GLOSSARY.md).

---

## How the pieces fit together

Here is the entire flow, from raw human game logs to a running service:

```
.tch files (BSW logs)
        |  tools/compress.py
        v
archive.zst + archive.zst.idx ------- compute_trueskill -----> ratings parquet
        |                                                      (skill decile per player)
        |  parse_bsw --bundle-out-dir  <------------------------------+
        v
Parquet manifest  +  three bundles of ready-made training rows
                     (bc / calls / schupfen)
        |                 |                  |
        v                 v                  v
    train_bc         train_calls        train_schupfen
 (play, wish and   (Tichu and Grand    (the card pass)
  Dragon heads)     Tichu networks)
        |                 |                  |
        +-----------------+------------------+
                          |  four checkpoints: the BC stack
                          v
                    train_cotrain
         (self-play; a gate promotes a new champion only
          when it beats the old one in a match)
                          |
                          |  scripts/export_rollout_weights.py
                          v
                  export directory
       policy.pt, schupfen.pt, tichu_call.pt, grand_tichu_call.pt
                          |
                          |  scripts/rust_match.py      is it stronger?
                          |  scripts/train_ranges_net.py --> ranges.safetensors
                          v
                  scripts/deploy.py  (rust/Dockerfile)
                          |
                          v
     Rust service: POST /act, POST /call, GET /health, GET /metrics
```

Several things are worth understanding at this point:

- **Checkpoints are version-pinned.** Every checkpoint file stamps the versions of two things: the **featurizer** (the code that turns a game state into a numeric vector) and the **action space** (the canonical list of 1,809 possible actions a player can take). If you change either, old checkpoints won't load — you get a clear error instead of silently broken predictions.
- **The action space is "intent-level".** Instead of a separate index for every concrete play (e.g. "the pair of red 7s"), there is one index for the intent ("a pair of 7s"). The engine maps the model's chosen intent onto the specific cards in the player's hand.
- **Parquet is a manifest, the bundles are the dataset.** The Parquet shards list the validated Rounds with labels and metadata. Full training runs read the bundles: memory-mapped files with the Feature Vector, legal-move mask and target of every decision, built once ([ADR-0014](docs/adr/0014-pre-featurise-bc-corpus.md), [ADR-0020](docs/adr/0020-one-parse-pass-many-task-bundles.md)). Small runs can skip the bundles and replay Rounds from the archive while training ([ADR-0011](docs/adr/0011-bc-training-replay-on-the-fly.md)). A bundle is tied to a featurizer version: a new featurizer means building new bundles.
- **Decisions → networks split.** Three of the six decision types are served by BC heads on the shared trunk (`play`, `wish`, `dragon_assignment`). The other three are standalone networks: Tichu Call and Grand-Tichu Call ([ADR-0007](docs/adr/0007-calls-are-standalone-networks.md)) plus Schupfen ([ADR-0012](docs/adr/0012-schupfen-is-a-standalone-network.md)). So the bot plays with four networks, and Grandmaster adds a fifth, the ranges net, to guess the hidden hands.

---

## Installation

The project requires **Python 3.11 or newer** and a Rust toolchain.

```bash
# From the repo root:
python -m pip install -e ".[ml,dev]"
python scripts/build_rust.py      # builds the Rust engine module
```

The two extras pull in optional dependencies:

- `ml` — PyTorch (needed for all training and any model loading).
- `dev` — pytest, hypothesis, pip-tools (needed only if you want to run the tests).

The rules engine is Rust (`rust/core`, [ADR-0050](docs/adr/0050-one-rules-engine-in-rust-training-in-python.md)). Python loads it as the `tichu_rs` module, which `scripts/build_rust.py` compiles into `src/tichu_rust/`; rebuild it after any change under `rust/`.

---

## The command-line tools

After installing the package, six tools are on your PATH: `parse_bsw`, `compute_trueskill`, `train_bc`, `train_calls`, `train_schupfen` and `export_model`. The others are run as `python -m tichu_training.cli.<name>` or from `scripts/`. All of them accept `--help` for the full flag list.

The configs in `configs/` hold absolute paths of the training machine. Copy one and change its paths before you run it elsewhere.

### `parse_bsw`

**What it does:** Reads `.tch` files (the format that the BSW online Tichu server uses to log games), parses them into structured records, replays each round through the Rust engine to validate it (see [ADR-0008](docs/adr/0008-bsw-replay-validation.md)), and writes the validated records out as Parquet shards — one shard per decision type. With `--bundle-out-dir` the same pass also writes the training bundles. Each row represents one decision a human made: which card to play, which direction to send a schupfen card, what rank to wish for, etc. The pipeline is fully streaming — bounded memory regardless of corpus size (see [ADR-0009](docs/adr/0009-bsw-ingest-streaming-pipeline.md)).

**When you'd run it:** Once at the start of your pipeline, against either a directory of raw `.tch` files or the indexed-blob archive produced by `tools/compress.py`.

```bash
# Directory of loose .tch files:
parse_bsw \
  --input   data/bsw/ \
  --output  artifacts/parquet/ \
  --workers 12 \
  --recency-cutoff-game-id 1855844 \
  --recency-weight 0.5

# Or the indexed-blob archive (preferred at corpus scale):
parse_bsw \
  --archive data/archive.zst \
  --output  artifacts/parquet/ \
  --bundle-out-dir artifacts/bundles/ \
  --skip-forced-play \
  --trueskill artifacts/ratings.parquet \
  --subset  100000 \
  --workers 12
```

- `--archive` needs the `.zst.idx` sidecar next to the file.
- `--bundle-out-dir` writes `bc/`, `calls/` and `schupfen/` under that directory (choose with `--bundle-tasks`).
- `--skip-forced-play` leaves out play decisions with only one legal move, which teach nothing ([ADR-0044](docs/adr/0044-featurizer-v7-rich-history-legal-mask-forced-row-drop.md)).
- `--subset N` takes the first N games.

To rebuild only the `bc` bundle from existing shards, use `python -m tichu_training.cli.materialise_bc`.

The recency flags (shown with their defaults: games before 2015 count half) exist because Tichu's strategic landscape has shifted over the years; downweighting older games stops the model from over-fitting to obsolete play.

`--trueskill RATINGS.parquet` stamps each player's `skill_decile` into the rows. Pass it whenever you build bundles: they store the decile. Only the replay-on-the-fly trainer joins the ratings itself.

**Outputs:** Six parquet shards under the output dir — one per decision type (`play`, `schupfen`, `wish`, `dragon_assignment`, `call_tichu`, `call_grand_tichu`). Plus `known_bad_games.txt` (games with at least one replay-failed round), `parse_failures.txt` (games whose `.tch` couldn't tokenize), and `failure_details.tsv` (per-failed-round category + detail).

---

### `compute_trueskill`

**What it does:** Streams through the BSW archive and computes a [TrueSkill](https://www.microsoft.com/en-us/research/project/trueskill-ranking-system/) rating for every player handle. TrueSkill is the rating system Xbox Live uses — it's like Elo, but it understands team games and represents uncertainty about a player's true skill. The pipeline is a single fused streaming pass (parse → TrueSkill update → call-stats update → discard, per game) so memory stays bounded by the unique-handles dicts regardless of corpus size. The output is a Parquet file with `(player_handle, mu, sigma, n_games, skill_decile, tichu_calls, tichu_success_rate, ...)` columns. The skill decile is fed into the training pipeline so the model conditions on "what would a strong player do here?" specifically (see [ADR-0005](docs/adr/0005-inference-time-skill-conditioning.md) and [ADR-0010](docs/adr/0010-per-round-handles-with-asymmetric-tolerance.md)).

**When you'd run it:** Before `parse_bsw`, so the bundles can store the skill decile of every player.

```bash
# Against the indexed-blob archive (preferred at corpus scale):
compute_trueskill \
  --input    data/archive.zst \
  --output   artifacts/ratings.parquet \
  --min-games 20

# Or against a directory of .tch files (also accepts .tar.zst legacy archives):
compute_trueskill \
  --input  data/bsw/ \
  --output artifacts/ratings.parquet \
  --min-games 20
```

`--min-games` leaves out players with fewer games than that. For a smoke run, pass the same `--subset` as to `parse_bsw`.

Reports a `decile share` distribution and a `Spearman ρ(mu, tichu_success_rate)` cross-validation at the end — positive rho means higher TrueSkill correlates with higher Tichu success rate, the expected signal.

**Outputs:** A Parquet file mapping each handle to a TrueSkill `(mu, sigma)`, an integer skill decile in `[0, 9]`, and per-handle Tichu / Grand-Tichu call success counts.

---

### `train_bc`

**What it does:** Trains the main policy network using **behavioral cloning** — i.e. it learns to predict what a human did, given the same game state. The network has a shared "trunk" (a deep residual MLP) feeding **three heads** — one per BC-served decision type (`play`, `wish`, `dragon_assignment`). Schupfen has its own standalone network per [ADR-0012](docs/adr/0012-schupfen-is-a-standalone-network.md); the Tichu / Grand-Tichu call decisions have theirs per [ADR-0007](docs/adr/0007-calls-are-standalone-networks.md). The BC trunk also conditions on the acting player's skill decile so it can learn "what would a strong player do here?" specifically.

The config decides where the rows come from: `dataset: memmap` reads the `bc` bundle (every full run), `dataset: parquet` replays Rounds from the archive, `dataset: synthetic` is for tests.

**When you'd run it:** After `parse_bsw` has written the bundles.

```bash
# Full run on the v8 bundle:
train_bc --config configs/bc_full_corpus_v8_memmap.yaml --run-dir runs/bc/v8 --device cuda

# Small run that replays from the archive:
train_bc --config configs/bc_smoke_parquet.yaml --run-dir runs/bc/smoke \
         --workers 11 --max-examples 200000
```

Flag highlights:

- `--workers N` (only for `dataset: parquet`) spawns N data-loader processes that shard the manifest by `hash(game_id)`. Default 0 = sequential.
- `--device {auto,cpu,cuda}` — where the model runs. `auto` picks CUDA if `torch.cuda.is_available()`, else CPU. Note: the default `pip install torch` on Windows pulls the CPU-only wheel; install via `pip install torch --index-url https://download.pytorch.org/whl/cu{NNN}` to enable GPU.
- `--max-examples N` caps each epoch to the first N yielded BCExamples — useful for smoking the full 100k/2.4M manifest without committing to a full sweep. In AWR streaming mode the cap applies per stream pass (i.e. per epoch).
- `--resume CHECKPOINT` reloads weights, optimizer state, and step counter from a prior `.bin`. Pass `--resume auto` to pick the most-recently-modified checkpoint under `<run-dir>/checkpoints`; if the directory is empty (first run), training starts fresh and the flag is a no-op. Note: only model + optimizer are restored — the dataset iterator restarts from row 0, so within-epoch resume re-trains on examples already seen.

Two config keys worth knowing about for long runs:

- `checkpoint_every_batches: N` — saves a checkpoint every N fired batches inside an epoch. Without this, BC only saves at end-of-epoch, which is hours on the full corpus. With `N=20000` you get ~hourly mid-epoch checkpoints suitable for `--resume` or `--refine-from`.
- `awr.streaming: true` — selects the streaming AWR pipeline. Required for any AWR run beyond ~5M examples; the in-memory path holds every BCExample in RAM at ~66 KB each. See AWR section below.

#### AWR refinement (optional)

AWR reweights the human games by their outcome. It gave no gain over plain BC ([note](docs/notes/2026-05-29-awr-game-target-flat.md)) and no champion uses it; co-training replaced it. The code still works.

AWR has two implementations behind `--refine-from`, selected by `awr.streaming` in the config.

**In-memory mode (`awr.streaming: false`, the default)** — materialises the whole training set into RAM once, fits a value baseline on `round_outcome`, computes per-example **advantage weights** (good outcomes get a bigger weight, bad outcomes get a smaller weight), and trains the same network for more epochs with those weights applied. Simple and fast for ≤ a few million examples; OOMs on anything larger.

**Streaming mode (`awr.streaming: true`)** — never materialises the dataset:

1. **Held-out scan**: one pass through the stream collecting a capped subset (`max_held_out`, default 20k) via a deterministic hash predicate. The same predicate excludes those examples from training on every subsequent pass.
2. **Baseline fit**: one streaming SGD pass over the train partition with multiple SGD steps per chunk.
3. **Refine epochs**: one fresh stream pass per AWR epoch. Per chunk: baseline forward → advantages → per-chunk AWR weights → distribute to per-head buffers → fire weighted-BC step when each buffer fills.

Two subtleties of the streaming path:

- **Advantage standardisation** (`awr.standardize_advantages: true`, default in the smoke config). Tichu's `round_outcome` ranges ±200 points; the AWR paper's beta is calibrated against unit-variance advantages. Without standardisation the per-chunk max-subtract collapses every non-max weight to ~0 and the model effectively trains on one example per chunk. Standardisation makes `beta: 1.0` behave as the paper intends.
- **Mid-epoch eval** (`awr.eval_every_chunks: N > 0`). Every N chunks the held-out subset is forward-passed for an intermediate `win_rate_proxy`, written as a row in `epoch.csv` with a populated `chunks_done` column. Lets you watch refinement progress within a long full-corpus epoch (otherwise blind for hours) and kill early if the metric craters.

The output is a checkpoint with the same on-disk format as the BC one — the rest of the pipeline can use either.

**Outputs in the run dir:**
- `step.csv` — per-batch training metrics (one column per head: `loss_play`, `loss_wish`, `loss_dragon_assignment`). Written per-batch as the trainer fires them — durable for live monitoring and survives mid-epoch crashes.
- `epoch.csv` — per-epoch AWR summary (`epoch`, `chunks_done`, `loss_total`, `avg_weight`, `win_rate_proxy`). In streaming mode with `eval_every_chunks > 0` the file also gets intermediate rows with `chunks_done` populated, one per evaluation snapshot. Flushed per row.
- `checkpoints/step_NNNNNN.bin` — versioned weights. Streaming AWR additionally writes one `awr_epoch_NNN_step_NNNNNN.bin` per completed epoch so multi-hour runs are resumable on crash.
- A copy of the YAML config you passed in (so the run is fully reproducible from the run dir).

To visualise a run, point `tools/plot_step_csv.py` at the run directory — it auto-detects BC vs AWR by the columns present and adds the right diagnostic panels (per-head loss + accuracy, plus AWR weight diagnostics and per-epoch summary when applicable).

---

### `train_calls`

**What it does:** Trains the two binary "should I call Tichu / Grand Tichu?" networks. These are separate from the main policy because the decision is made in a very different game phase (Grand Tichu is called after seeing only 8 cards; regular Tichu is called after the post-schupfen 14-card hand). Same skill-conditioned architecture, just smaller.

**When you'd run it:** Once you have the `calls` bundle.

```bash
train_calls --config configs/calls_smoke.yaml --run-dir runs/calls/smoke
train_calls --config configs/calls_smoke.yaml --run-dir runs/calls/smoke --only tichu
```

The `--only {grand,tichu}` flag trains just one of the two networks. By default both train. The full v8 runs use a different shape per network, so they are two runs:

```bash
train_calls --config configs/calls_full_corpus_v8_tichu_resid.yaml --run-dir runs/calls/v8_tichu --only tichu
train_calls --config configs/calls_full_corpus_v8.yaml             --run-dir runs/calls/v8_grand --only grand
```

**Outputs:** Two checkpoint files (`grand_final.bin`, `tichu_final.bin`) plus per-tag step CSVs and a per-epoch "calling rate by skill decile" CSV that lets you sanity-check that the model has learned to call more often when strong players would have called.

---

### `train_schupfen`

**What it does:** Trains the network that chooses the three cards to pass before play ([ADR-0012](docs/adr/0012-schupfen-is-a-standalone-network.md)), from the `schupfen` bundle.

```bash
train_schupfen --config configs/schupfen_full_corpus_v8_resid.yaml --run-dir runs/schupfen/v8 --device cuda
```

**Outputs:** `checkpoints/schupfen_final.bin`.

---

### `train_cotrain`

**What it does:** Full-Stack Co-Training ([ADR-0034](docs/adr/0034-full-stack-cotraining-ppo.md)). It starts from the four BC checkpoints (`warm_start` in the config), plays Rounds against itself on the Rust engine, and improves every network with PPO while a KL penalty keeps it close to its anchor. Every `greedy_every` iterations the promotion gate plays the current networks against the champion and the BC stack; on a clear win they become the new champion and the new anchor.

```bash
python -m tichu_training.cli.train_cotrain --config configs/cotrain_v8_rust.yaml
```

A run takes days and needs a CUDA GPU. Stop it whenever you like: the same command resumes it, and `--restart` starts over.

**Outputs in `run_dir` (set in the config):** `_champion.pt` (the last promoted networks), `ppo_log.csv`, `promotion_gate.csv` and `snapshots/`. Plot a run with `tools/plot_cotrain_csv.py`. Turn the champion into an export directory with

```bash
python scripts/export_rollout_weights.py --weights <run_dir>/_champion.pt \
  --config configs/cotrain_v8_rust.yaml --out data/export/<name>
```

`--warm-start` instead of `--weights` exports the BC stack the run started from.

---

### Matches between exports: `scripts/rust_match.py`

**What it does:** Plays two exported bots against each other on the Rust engine over a fixed pool of Starting Positions, every deal twice with the seats swapped, and prints the average margin per Round with a paired bootstrap CI. This is the ship check; the co-train's promotion gate plays the same match.

```bash
python scripts/rust_match.py data/export/<candidate> data/export/<champion> --deals 80000
```

The Behavioral Drift Benchmark (`python -m tichu_training.cli.drift_benchmark --config ...`) plays the same way and compares how a champion plays against its BC, metric by metric.

---

### `export_model`

**What it does:** Converts a training checkpoint into a **TorchScript** artifact — a self-contained file that includes the network weights, the computation graph, and the versions of the featurizer and action space (stamped as extra files inside the archive). TorchScript artifacts can be loaded with just a torch install — no training code, no data pipeline, no Python source tree.

**When you'd run it:** To export networks straight from `train_bc`, `train_calls` and `train_schupfen`. A co-train champion goes through `scripts/export_rollout_weights.py` instead (see `train_cotrain`).

```bash
export_model \
  --checkpoint           runs/bc/v8/checkpoints/<last>.bin \
  --schupfen-checkpoint  runs/schupfen/v8/checkpoints/schupfen_final.bin \
  --tichu-checkpoint     runs/calls/v8_tichu/checkpoints/tichu_final.bin \
  --grand-checkpoint     runs/calls/v8_grand/checkpoints/grand_final.bin \
  --model-config         configs/export_full_corpus_v8.yaml \
  --output               data/export/<name>
```

The `--model-config` is a small YAML listing the architecture hyperparameters used at training time (hidden width, depth, etc.), because those aren't stored in the checkpoint itself. You provide it to make sure the exporter rebuilds the network with the exact shape that matches the weights.

With `--benchmark` the tool also times 1,000 forward passes on a dummy input and prints p50 / p95 / p99 / mean latency in milliseconds. It exits with a non-zero return code if p99 is above `--p99-budget-ms` (default 500).

ONNX export is documented as a follow-up; the CLI explicitly rejects `--format onnx` with a clear message for now.

**Outputs:** `policy.pt`, `schupfen.pt`, `tichu_call.pt`, `grand_tichu_call.pt` in the output directory.

---

### The ranges net: `scripts/train_ranges_net.py`

**What it does:** Trains the network Grandmaster uses to guess the hidden hands ([ADR-0051](docs/adr/0051-grandmaster-deals-with-a-ranges-net.md)). It learns from self-play of one specific export, so every new export needs its own before it can be deployed. Step 8 of the pipeline below shows the commands.

---

### The bot service

The service that plays on the website is written in Rust (`rust/service`, [ADR-0050](docs/adr/0050-one-rules-engine-in-rust-training-in-python.md)). `scripts/deploy.py` builds its image from `rust/Dockerfile` with an export dir and deploys it; [rust/README.md](rust/README.md) says how to build and run it by hand. The Python service was removed in phase 6 of ADR-0050 and is kept under the git tag `pre-phase-6`.

---

## End-to-end training pipeline

Here is the order to run things if you're starting from a directory of `.tch` files (or an existing `archive.zst`) and want to end up with a deployed bot. The configs are the ones of the current v8 networks; change the paths inside them to match your layout.

```bash
# 0. (One-time.) Compress the raw .tch directory into the archive.
python tools/compress.py data/bsw/ data/archive.zst

# 1. Rate the players.
compute_trueskill --input data/archive.zst --output artifacts/ratings.parquet --min-games 20

# 2. Parse the archive into the Parquet manifest and the three training bundles.
parse_bsw --archive data/archive.zst --output artifacts/parquet/ \
  --bundle-out-dir artifacts/bundles/ --skip-forced-play \
  --trueskill artifacts/ratings.parquet --workers 12

# 3. Train the four networks on human play.
train_bc       --config configs/bc_full_corpus_v8_memmap.yaml         --run-dir runs/bc/v8 --device cuda
train_schupfen --config configs/schupfen_full_corpus_v8_resid.yaml    --run-dir runs/schupfen/v8 --device cuda
train_calls    --config configs/calls_full_corpus_v8_tichu_resid.yaml --run-dir runs/calls/v8_tichu --only tichu
train_calls    --config configs/calls_full_corpus_v8.yaml             --run-dir runs/calls/v8_grand --only grand

# 4. Put those four checkpoints in the config's warm_start block, then co-train by self-play.
python -m tichu_training.cli.train_cotrain --config configs/cotrain_v8_rust.yaml

# 5. Export the champion.
python scripts/export_rollout_weights.py --weights <run_dir>/_champion.pt \
  --config configs/cotrain_v8_rust.yaml --out data/export/<name>

# 6. Ship check: is it stronger than the current export?
python scripts/rust_match.py data/export/<name> data/export/<current> --deals 80000

# 7. (Optional) See how its play differs from its BC stack.
python -m tichu_training.cli.drift_benchmark --config configs/drift_v8_iter12160.yaml

# 8. Train its ranges net on 2,000,000 positions of its own self-play.
python rust/export_weights.py data/export/<name> w.safetensors
cargo run --release --manifest-path rust/Cargo.toml --bin belief_test -- \
  gen --weights w.safetensors --deals 250000 --per-deal 8 --out positions.bin
python scripts/train_ranges_net.py positions.bin --out runs/ranges/<name>
cp runs/ranges/<name>/net.safetensors data/export/<name>/ranges.safetensors

# 9. Build and deploy the service (see docs/deploy.md).
python scripts/deploy.py --model <name>
```

For early experimentation use the small configs: `configs/bc_smoke.yaml`, `calls_smoke.yaml` and `schupfen_smoke.yaml` run on synthetic data, `configs/bc_smoke_parquet.yaml` on real Rounds replayed from the archive.

---

## The inference HTTP service

The Rust service answers `POST /act`, `POST /call`, `GET /health` and `GET /metrics`. [documentation/INFERENCE_API.md](documentation/INFERENCE_API.md) is the contract for clients; [rust/README.md](rust/README.md) says how to build and run it. It holds no per-game memory: every request carries the whole game, so replicas can sit behind a load balancer.

---

## Project layout

```
src/
  tichu_training/           # everything that produces a checkpoint
    cards/                  #   Card names and the 56 card slots (no rules)
    bsw/                    #   .tch parser, records, parquet and bundle writer (replays in Rust)
    ratings/                #   TrueSkill rating computation
    bc/                     #   trunk + heads + masked loss + training loop
    awr/                    #   value baseline + AWR weight + refinement loop
    ppo/                    #   co-training: Rust rollout, update, promotion gate
    cli/                    #   one module per CLI tool
    action_space.py         #   the Action Space layout (1,809 Intents, v1)
    featurizer.py           #   the Feature Vector layout (965 dims, v8)
    checkpoint.py           #   versioned on-disk checkpoint wrapper
  tichu_eval/               # Starting-Position Pool, Rust matches, drift benchmark
  tichu_export/             # TorchScript export primitive + latency benchmark
  tichu_rust/               # loads the tichu_rs module built from rust/python
rust/                       # the Rust engine, the bot service and the tichu_rs module

tests/                      # mirrors the src/ layout — one test dir per package
configs/                    # YAML configs per run; *_smoke.yaml are small test runs,
                            # older versions (v5 to v7) are kept as a record
scripts/                    # build, match, export, deploy and analysis scripts
documentation/              # the API contract, the rulebook and the original PRD
docs/deploy.md              # how to deploy the service
docs/notes/                 # dated experiment reports
docs/adr/                   # Architecture Decision Records — read these to understand non-obvious design choices
sample/                     # two sample .tch games used by the tests
tools/                      # standalone scripts (uv-script format) — data ingest +
                            # plots of training runs
```

A couple of design notes worth knowing:

- **One rules engine, in Rust.** Training, matches, the corpus build and the bot service all run `rust/core`; Python trains nets and never decides a rule. A rule change goes into `rust/core` with its fixtures (`rust/README.md`, "Checks").
- **Exports stand alone.** An export directory needs neither the training code nor its checkpoints. `rust/export_weights.py` turns it into the one file the service reads.
- **Old code lives at a tag.** The Python engine, the Python service and closed experiments were deleted on 2026-12-18 and are kept at git tag `pre-phase-6`. ADRs and notes from before that date name files that exist only there.

---

## Running the tests

The test suite is the most thorough piece of documentation. The Python suite (about 680 tests) runs in about 2 minutes once `scripts/build_rust.py` has built the engine module; `cargo test --workspace --exclude tichu-py` in `rust/` checks the rules against the frozen fixtures.

```bash
# Run everything except the slow-marked tests:
python -m pytest -q

# Run everything including slow tests (currently only the production-size
# latency gate):
python -m pytest -q -m ""

# Run a single test by name:
python -m pytest tests/eval/test_drift_arms.py::test_aa_null_run_finds_no_drift
```

Every CLI has a smoke test that does the full thing on a tiny synthetic dataset. Reading those tests is a good way to see what a real invocation looks like.

---

## Known limitations and deferred work

State as of 2026-12-18. The newest champion is `cotrain_v8_rust` iteration 49,408, equal to `cotrain_v8_rulesfix_iter37376` within noise (+0.62 points a Round [−0.24, +1.47] over 80,000 deals). `GET /health` on the live service says which export is deployed (`model_id`).

**Serving and the website (tichu-nuxt)**

- **Strict input is on in the image, off in a bare binary.** The image sets `TICHU_REQUIRE_V7=1` and `TICHU_REQUIRE_V8=1`, so a client that leaves out a field gets a 400. Without them the bot plays on zeros, without an error ([INFERENCE_API.md](documentation/INFERENCE_API.md), §3.4).
- **Parity on recorded website games is not built.** Replaying recorded tichu-nuxt matches needs an exporter on the tichu-nuxt side (see `docs/notes/2026-12-05-training-loop-rules-review.md`).

**Rules the training contract leaves out on purpose** (`docs/notes/2026-12-05-training-loop-rules-review.md`, §2)

- **Bombs after a mid-trick Pass, on one's own trick, or by the seat to act under a wish** (E2, E4) are not offered, except that the owner of a Dragon trick may bomb it at the closing Pass ([ADR-0048](docs/adr/0048-dragon-owner-bombs-own-dragon.md)). Bombs onto an empty trick are illegal (ADR-0047). The probe on #110 found no strength gap from the extra after-Pass moments.
- **Tichu is asked only at the first non-Pass play** ([ADR-0018](docs/adr/0018-tichu-call-featurises-at-first-non-pass-play.md)), never before schupfen, so the partner signal of an early call is not learned (#106, deferred).

**Training**

- **The objective is still the round margin.** v8 nets see the game score at round start, but co-training rewards the round only; the game-level reward is #114.
- **v8 rider acceptance is unmeasured** (#105 schupfen to a partner who called, #103 Grand Tichu calls split by who called before).
- **The ranges net reads humans less well than bots.** It is trained on self-play, so Grandmaster's gain against people may be smaller than in bot matches (ADR-0051).
- **ONNX export.** TorchScript is the primary target. The `--format onnx` flag is reserved but currently rejected with a clear message.

The ADRs under `docs/adr/` and the notes under `docs/notes/` say why things are the way they are.
