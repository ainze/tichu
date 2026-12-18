"""Freeze the Python engine's answers into fixtures for `cargo test` (ADR-0050 phase 6).

    python rust/parity/make_fixtures.py rust/core/tests/data [--pool 20000]

Writes two files that `rust/core/tests/fixtures.rs` replays without Python:

* `trace.bin`: Rounds recorded by `trace.py` (legal actions with their Action
  Index and card cost, Feature Vector, play mask and next state, as checksums).
  From a pool of random Rounds it keeps a base sample plus enough Rounds to show
  every rare event `trace.py` counts (Bomb Windows, the Dragon owner bombing,
  Wish forcing a play, slams, ...) at least `--cover` times.
* `bsw.bin`: the BSW fixture games as `replay_bsw` takes them, with the Python
  replay's outcome for each Round: the refusal, or the final scores and per
  Decision the kind, seat, target and checksums of the Feature Vector and mask.
"""
import argparse
import io
import random
import struct
import sys
import zlib
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from trace import record  # noqa: E402

ROOT = Path(__file__).parents[2]


def traces(pool: int, base: int, cover: int, seed: int) -> tuple[bytes, Counter]:
    rng = random.Random(seed)
    rounds = []
    for _ in range(pool):
        buf, seen = io.BytesIO(), Counter()
        record(buf, rng, None, seen)
        rounds.append((buf.getvalue(), seen))
    keep = set(range(base))
    got = Counter()
    for i in keep:
        got.update(k for k in rounds[i][1] if rounds[i][1][k])
    events = {k for _, s in rounds for k in s} - {"steps", "rounds"}
    for ev in sorted(events):
        for i, (_, s) in enumerate(rounds):
            if got[ev] >= cover:
                break
            if s[ev] and i not in keep:
                keep.add(i)
                got.update(k for k in s if s[k])
    out = b"".join(rounds[i][0] for i in sorted(keep))
    total = Counter()
    for i in keep:
        total.update(rounds[i][1])
    return out, total


def bsw(data_dir: Path) -> bytes:
    import numpy as np
    from tichu_training.bsw.parser import parse_tch
    from tichu_training.bsw.replay import replay_game
    from tichu_training.bsw.rust_replay import round_input
    import tichu_rust

    rs = tichu_rust.load()
    out = io.BytesIO()
    n = 0
    for path in sorted(data_dir.glob("*.tch")):
        game = parse_tch(path.read_text(encoding="utf-8"), game_id=path.stem)
        for parsed, start, rep in replay_game(game):
            try:
                hands, scores, grand, tichu, schupfen, lines = round_input(parsed, start)
            except ValueError:
                continue
            out.write(struct.pack("<4Q2i2BH", *hands, *scores, grand, tichu, len(schupfen)))
            for s in schupfen:
                out.write(struct.pack("<3B", *s))
            out.write(struct.pack("<H", len(lines)))
            for code, seat, cards, arg in lines:
                out.write(struct.pack("<BBQh", code, seat, cards, arg))
            # The expected outcome is Python's. The Rust replay is only used to
            # lay the rows out, and must agree with Python before it is frozen.
            got = rs.replay_bsw([(hands, scores, grand, tichu, schupfen, lines)])[0]
            if rep.final_state is None:
                assert isinstance(got, str), f"{path.stem} round {parsed.round_index}"
                out.write(struct.pack("<B", 0))
            else:
                assert isinstance(got, dict)
                end = rep.final_state.public.scores
                assert tuple(got["scores"]) == tuple(end)
                out.write(struct.pack("<B2iI", 1, *end, len(got["kind"])))
                for i in range(len(got["kind"])):
                    out.write(struct.pack("<BBiII", int(got["kind"][i]), int(got["seat"][i]),
                                          int(got["target"][i]),
                                          zlib.crc32(np.ascontiguousarray(got["features"][i], "<f4").tobytes()),
                                          zlib.crc32(np.packbits(got["mask"][i]).tobytes())))
            n += 1
    print(f"bsw: {n} Rounds")
    return out.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--pool", type=int, default=20000)
    ap.add_argument("--base", type=int, default=300)
    ap.add_argument("--cover", type=int, default=30)
    ap.add_argument("--seed", type=int, default=50)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data, seen = traces(args.pool, args.base, args.cover, args.seed)
    (out / "trace.bin").write_bytes(data)
    print(f"trace: {len(data):,} bytes", dict(sorted(seen.items())))
    (out / "bsw.bin").write_bytes(bsw(ROOT / "tests" / "training" / "bsw" / "data"))


if __name__ == "__main__":
    main()
