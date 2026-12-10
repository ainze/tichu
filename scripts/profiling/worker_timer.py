"""One rollout chunk timed like a pool worker: weights load, net forward, rest.

Run 1 copy (no contention) or 10 copies at once (production contention).
Prints one JSON line.
"""
import json, sys, time, yaml, torch


def main():
    n, seed = int(sys.argv[1]), int(sys.argv[2])
    torch.set_num_threads(1)
    cfg = yaml.safe_load(open(r"C:\workbench\tichu\configs\cotrain_v8_rulesfix.yaml"))
    from tichu_training.cli import train_cotrain as cli
    from tichu_training.ppo import rollout_parallel as rp
    from tichu_eval.full_position_pool import generate_full_position_pool

    rp._init_worker(cli._arch_cfg(cfg), int(cfg["critic"]["hidden"]),
                    int(cfg["critic"]["depth"]), True)
    w = r"C:\workbench\tichu\data\runs\cotrain_v8_rulesfix\_rollout_weights.pt"
    pos = generate_full_position_pool(seed=seed, n=n)
    mk = lambda p: rp.RolloutTask(p, w, None, 0, 9, seed, True, True, True)
    rp._rollout_chunk(mk(pos[:2]))  # warm
    t = time.perf_counter()
    torch.load(w, map_location="cpu", weights_only=False)
    load = time.perf_counter() - t
    F = [0.0]
    orig = torch.nn.Module.__call__

    def timed(self, *a, **k):
        if timed.depth:
            return orig(self, *a, **k)
        timed.depth = 1
        t0 = time.perf_counter()
        try:
            return orig(self, *a, **k)
        finally:
            F[0] += time.perf_counter() - t0
            timed.depth = 0
    timed.depth = 0
    torch.nn.Module.__call__ = timed
    t = time.perf_counter()
    trajs = rp._rollout_chunk(mk(pos))
    wall = time.perf_counter() - t
    import pickle
    t = time.perf_counter()
    size = len(pickle.dumps(trajs))
    pk = time.perf_counter() - t
    print(json.dumps({"n": n, "wall": wall, "forward": F[0], "weights_load": load,
                      "pickle_s": pk, "pickle_mb": size / 2**20}))


if __name__ == "__main__":
    main()
