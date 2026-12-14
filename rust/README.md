# tichu-service

The bot service in Rust: the same `/act`, `/call`, `/health` and `/metrics` as
`src/tichu_inference`, with all five Difficulties. Medium, Hard and Master play what
Python plays. Grandmaster runs the same Value Search (ADR-0049), but its imagined
deals and its int8 net differ from PyTorch's, so it picks a different move now and then.

```text
src/
├── cards.rs, engine.rs     # rules: combinations, legal moves, round state, Bomb Windows
├── features.rs, actions.rs # net input (featurizer v8) and play indices (action space v1)
├── kernels.rs, net.rs      # float and int8 matrix code (AVX2 / AVX-512), the four nets
├── bot.rs, rule.rs         # one answer from the nets; the Easy bot
├── search.rs               # Value Search, all play-outs of a stage in one batch
├── wire.rs, main.rs        # JSON and the web service
└── bin/                    # netbench, replaybench, trace_check, answer_check, match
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

Settings are environment variables, listed at the top of `src/main.rs`.

## Check against Python

```bash
python rust/export_weights.py <export-dir> w.safetensors
python rust/parity/trace.py t.bin --rounds 5000        # rules, features, masks
python rust/parity/answers.py a.jsonl --export <export-dir>  # moves, calls, play-outs
cd rust
cargo run --release --bin trace_check t.bin
cargo run --release --bin answer_check w.safetensors a.jsonl
cargo run --release --bin match -- --weights w.safetensors --deals 1000
cargo run --release --bin replaybench t.bin w.safetensors  # speed, no check
```
