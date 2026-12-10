"""Benchmark: one GPU inference server shared by W CPU worker processes.

Answers "is the round trip cheap enough?" before building the real thing. Each
worker simulates a co-train rollout chunk: STEPS lockstep game steps, each doing
GAME_MS of pure-Python game logic, then ONE request carrying a batch of BATCH
rows (play features + perfect-info critic features) for the server, which runs the
real play net + critic on the GPU and writes the outputs back. Inputs and outputs
travel through pre-allocated shared-memory tensors; the pipe carries only the
row count and an "ok".

The server waits on all worker pipes at once and merges whatever requests are
ready into one GPU batch (cross-worker batching).

Reports per-worker wall vs its pure game-logic time (the difference is what the
round trips cost), and the server's batch statistics.

usage: inference_server_bench.py WORKERS STEPS BATCH GAME_MS [--split2]
  --split2: each worker runs two half-size groups and overlaps one group's
            round trip with the other group's game logic (pipelining).
"""
import sys, time, multiprocessing as mp
from multiprocessing.connection import wait

import torch


def _busy(ms: float) -> None:
    """Pure-Python CPU work for ~ms (GIL-held, like the engine)."""
    end = time.perf_counter() + ms / 1000.0
    x = 0
    while time.perf_counter() < end:
        for i in range(200):
            x += i * i
    return x


def server(conns, bufs, ready_evt, stop_evt):
    import yaml
    from tichu_training.cli import train_cotrain as cli
    from tichu_training.awr.value_baseline import ValueBaseline
    from tichu_training.perfect_info import PERFECT_INFO_DIM
    from tichu_training.ppo.cotrain import forward_play_model

    torch.set_num_threads(1)
    cfg = yaml.safe_load(open(r"C:\workbench\tichu\configs\cotrain_v8_rulesfix.yaml"))
    play = cli._build_models(cli._arch_cfg(cfg))["play"].cuda().eval()
    critic = ValueBaseline(PERFECT_INFO_DIM, hidden=int(cfg["critic"]["hidden"]),
                           depth=int(cfg["critic"]["depth"])).cuda().eval()
    ready_evt.set()
    batches, rows_total, gpu_s = 0, 0, 0.0
    open_conns = {c: i for i, c in enumerate(conns)}
    with torch.no_grad():
        while open_conns:
            ready = wait(list(open_conns))
            reqs = []
            for c in ready:
                try:
                    n = c.recv()
                except EOFError:
                    del open_conns[c]
                    continue
                if n is None:
                    del open_conns[c]
                    continue
                reqs.append((c, open_conns[c], n))
            if not reqs:
                continue
            t = time.perf_counter()
            feats = torch.cat([bufs[w][0][:n] for _c, w, n in reqs]).cuda(non_blocking=True)
            crit = torch.cat([bufs[w][1][:n] for _c, w, n in reqs]).cuda(non_blocking=True)
            skill = torch.full((feats.shape[0],), 9, dtype=torch.long, device="cuda")
            logits = forward_play_model(play, feats, skill)["play"]
            values = critic(crit).reshape(-1, 1)
            out = torch.cat([logits, values], dim=1).cpu()
            gpu_s += time.perf_counter() - t
            o = 0
            for c, w, n in reqs:
                bufs[w][2][:n].copy_(out[o:o + n])
                o += n
                c.send(True)
            batches += 1
            rows_total += feats.shape[0]
    print(f"server: {batches} GPU batches, mean {rows_total / max(1, batches):.0f} rows, "
          f"GPU+copy time {gpu_s:.2f}s", flush=True)


def worker(idx, conn, buf, steps, batch, game_ms, split2, start_evt, out_q):
    torch.set_num_threads(1)
    start_evt.wait()
    feats, crit, out = buf
    feats[:batch].normal_()
    crit[:batch].normal_()
    t0 = time.perf_counter()
    waiting = 0.0
    if not split2:
        for _ in range(steps):
            _busy(game_ms)
            conn.send(batch)
            t = time.perf_counter()
            conn.recv()
            waiting += time.perf_counter() - t
            _ = out[:batch, -1].sum()
    else:
        # Two groups of batch/2 games: while group A's request is out, do group B's
        # logic. Requests carry the group's rows; one in flight at a time.
        half = batch // 2
        _busy(game_ms / 2)          # group A logic for step 0
        for _ in range(steps):
            conn.send(half)         # A out
            _busy(game_ms / 2)      # B logic overlaps A's round trip
            t = time.perf_counter()
            conn.recv()             # A back
            waiting += time.perf_counter() - t
            conn.send(half)         # B out
            _busy(game_ms / 2)      # next step's A logic overlaps B's round trip
            t = time.perf_counter()
            conn.recv()
            waiting += time.perf_counter() - t
    wall = time.perf_counter() - t0
    conn.send(None)
    out_q.put((idx, wall, waiting))


def main():
    w, steps, batch, game_ms = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
    split2 = "--split2" in sys.argv
    from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM
    from tichu_training.perfect_info import PERFECT_INFO_DIM
    from tichu_training.ppo.policy import _PLAY_DIM

    ctx = mp.get_context("spawn")
    bufs = [(torch.zeros(batch, FEATURIZER_OUTPUT_DIM).share_memory_(),
             torch.zeros(batch, PERFECT_INFO_DIM).share_memory_(),
             torch.zeros(batch, _PLAY_DIM + 1).share_memory_()) for _ in range(w)]
    pipes = [ctx.Pipe() for _ in range(w)]
    ready, start, stop = ctx.Event(), ctx.Event(), ctx.Event()
    out_q = ctx.Queue()
    srv = ctx.Process(target=server, args=([p[0] for p in pipes], bufs, ready, stop))
    srv.start()
    ws = [ctx.Process(target=worker, args=(i, pipes[i][1], bufs[i], steps, batch, game_ms,
                                           split2, start, out_q)) for i in range(w)]
    for p in ws:
        p.start()
    ready.wait()
    time.sleep(3)  # let workers finish importing
    t0 = time.perf_counter()
    start.set()
    res = [out_q.get() for _ in range(w)]
    total = time.perf_counter() - t0
    for p in ws:
        p.join()
    srv.join()
    logic = steps * game_ms / 1000.0
    walls = sorted(r[1] for r in res)
    waits = sorted(r[2] for r in res)
    trips = steps * (2 if split2 else 1)
    print(f"workers={w} steps={steps} batch={batch} game_ms={game_ms} split2={split2}: "
          f"total {total:.2f}s | per-worker wall med {walls[len(walls) // 2]:.2f}s "
          f"(pure logic {logic:.2f}s) | waiting med {waits[len(waits) // 2]:.2f}s "
          f"= {1000 * waits[len(waits) // 2] / trips:.2f} ms per round trip", flush=True)


if __name__ == "__main__":
    main()
