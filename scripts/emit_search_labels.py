r"""Emit per-world search labels for the distillation learnability check, RESUMABLE.

See `tichu_training.search.search_labels`.

  python scripts/emit_search_labels.py \
      --export-dir C:\workbench\tichu\data\export\cotrain_v8_rulesfix_iter26496 \
      --out-dir C:\workbench\tichu\data\runs\search_learnability_iter26496\shards \
      --shards 200 --deals-per-shard 50 --worlds 32 --top-k 2 --workers 8
"""

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# Disjoint from the eval pools (0..), the value corpora (10M, 20M) and the
# November distillation set (30M).
SEED_BASE = 40_000_000

_AGENT = None


def _init(export_dir: str) -> None:
    global _AGENT
    import torch

    torch.set_num_threads(1)
    from tichu_training.ppo.pmcpa import build_export_agent

    _AGENT = build_export_agent(export_dir=export_dir)


def _emit_shard(task) -> tuple[int, int]:
    shard, deals, decisions, top_k, worlds, concurrency, seed_base, out_dir = task
    import numpy as np

    from tichu_eval.full_position_pool import generate_full_position_pool
    from tichu_training.search.search_labels import emit_search_labels

    out_path = Path(out_dir) / f"shard_{shard:05d}.npz"
    seed = seed_base + shard * deals
    items = emit_search_labels(
        _AGENT, generate_full_position_pool(seed, deals), seed=seed, worlds=worlds,
        top_k=top_k, decisions=decisions, concurrency=concurrency)
    col = (lambda k: np.stack([it[k] for it in items]))
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez(tmp, features=col("features"), mask=np.packbits(col("mask"), axis=1),
             cand=col("cand"), values=col("values"),
             phase=np.asarray([it["phase"] for it in items], dtype=np.int8),
             deal=np.asarray([seed + it["deal"] for it in items], dtype=np.int64))
    tmp.replace(out_path)
    return shard, len(items)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--shards", type=int, required=True)
    p.add_argument("--first-shard", type=int, default=0,
                   help="skip shards below this one (already emitted elsewhere)")
    p.add_argument("--deals-per-shard", type=int, default=50)
    p.add_argument("--decisions", type=int, default=6)
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--worlds", type=int, default=32)
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--seed-base", type=int, default=SEED_BASE)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(s, args.deals_per_shard, args.decisions, args.top_k, args.worlds,
              args.concurrency, args.seed_base, str(out_dir))
             for s in range(args.first_shard, args.shards)
             if not (out_dir / f"shard_{s:05d}.npz").exists()]
    print(f"{len(tasks)} of {args.shards} shards to emit", flush=True)
    t0 = time.monotonic()
    done = rows = 0
    # A fresh process per shard: every thread that runs a forward leaves ~1 MB
    # behind for the life of the process (~350 MB a shard), which ran the 2026-12-12
    # job's host out of memory.
    with mp.get_context("spawn").Pool(
            args.workers, initializer=_init, initargs=(args.export_dir,),
            maxtasksperchild=1) as pool:
        for shard, n in pool.imap_unordered(_emit_shard, tasks):
            done += 1
            rows += n
            el = time.monotonic() - t0
            print(f"shard {shard} done ({n} decisions) | {done}/{len(tasks)} | "
                  f"{rows:,} decisions | {el / 60:.1f} min | "
                  f"ETA {el / done * (len(tasks) - done) / 60:.0f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
