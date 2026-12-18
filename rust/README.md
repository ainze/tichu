# The Rust engine

One rules engine for serving and, as ADR-0050 lands, for training. Three crates:

- `core/` (`tichu-core`): rules, Featurizer, Action Space, nets, search, and the check tools in `core/src/bin`.
- `service/` (`tichu-service`): the web service below.
- `python/` (`tichu-py`): the module `tichu_rs` for Python. Build it with
  `python scripts/build_rust.py` and load it with `tichu_rust.load()`, which refuses a
  module built from other Rust source than this checkout's.

## The service

The bot service in Rust: the same `/act`, `/call`, `/health` and `/metrics` as
`src/tichu_inference`, with all five Difficulties. Medium, Hard and Master play what
Python plays. Grandmaster runs the Value Search of ADR-0049, but deals its imagined
hands with a ranges net (ADR-0051, `ranges.rs`) instead of at random, and plays them
out with an int8 net. The export dir must hold `ranges.safetensors` next to the four
nets; `scripts/train_ranges_net.py` trains it on self-play of the same net.

```text
core/src/
├── cards.rs, engine.rs     # rules: combinations, legal moves, round state, Bomb Windows
├── features.rs, actions.rs # net input (featurizer v8) and play indices (action space v1)
├── kernels.rs, net.rs      # float and int8 matrix code (AVX2 / AVX-512), the four nets
├── bot.rs, rule.rs         # one answer from the nets; the Easy bot
├── search.rs               # Value Search, all play-outs of a stage in one batch
├── ranges.rs, belief.rs    # the ranges net and dealing by it; weighing past moves
├── codec.rs                # the 14-byte action format of the frozen fixtures
├── wire.rs                 # JSON of the web API
└── bin/                    # netbench, replaybench, trace_check, answer_check, match, belief_test
service/src/main.rs         # the web service
python/src/lib.rs           # tichu_rs
```

Needs a CPU with AVX2. A new featurizer, action space or net shape needs code here too;
the service refuses weights with other version stamps.

## Build and run

`scripts/deploy.py` builds and deploys this image ([docs/deploy.md](../docs/deploy.md)). By hand:

```bash
docker build -f rust/Dockerfile --build-context models=data/export \
    --build-arg MODEL=cotrain_v8_rulesfix_iter37376 -t tichu-service-rust rust
docker run --rm -p 8000:8000 tichu-service-rust
```

Settings are environment variables, listed at the top of `service/src/main.rs`.

## Checks

The Python engine is retired (ADR-0050 phase 6). The rules are checked against its
frozen answers: `cargo test` replays `core/tests/data` (written at tag
`pre-phase-6`), and `tests/rust/test_goldens.py` compares the corpus build and the
drift rows. A rule change edits `core/` and the fixtures together, and the PR says
which answers moved and why.

```bash
python rust/export_weights.py <export-dir> w.safetensors
cd rust
cargo test --workspace --exclude tichu-py
cargo run --release --bin match -- --weights w.safetensors --deals 1000
cargo run --release --bin replaybench t.bin w.safetensors  # speed, no check
```
