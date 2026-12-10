"""cProfile one rollout chunk exactly as a co-train worker runs it, single process.

Buckets self-time by source: engine (tichu_engine), featurizer, other training
Python (policy glue, rollout bookkeeping), torch (net inference), rest.
"""
import cProfile, pstats, sys, time, yaml, torch


def bucket(filename: str) -> str:
    f = filename.replace("\\", "/")
    if "/tichu_engine/" in f:
        return "engine (rules, legality, state)"
    if "featuriz" in f or "perfect_info" in f or "card_slots" in f or "rich_history" in f:
        return "featurizer"
    if "/torch/" in f or f.startswith("<built-in method torch") or "torch" in f and f.startswith("<"):
        return "torch (net forward)"
    if "/tichu_training/" in f or "/tichu_ml/" in f or "/tichu_eval/" in f:
        return "training glue (rollout, policy)"
    return "other (python builtins, numpy, etc)"


def main():
    n = int(sys.argv[1])
    torch.set_num_threads(1)  # as in a pool worker
    cfg = yaml.safe_load(open(r"C:\workbench\tichu\configs\cotrain_v8_rulesfix.yaml"))
    from tichu_training.cli import train_cotrain as cli
    from tichu_training.ppo import rollout_parallel as rp
    from tichu_eval.full_position_pool import generate_full_position_pool

    rp._init_worker(cli._arch_cfg(cfg), int(cfg["critic"]["hidden"]),
                    int(cfg["critic"]["depth"]), True)
    weights = r"C:\workbench\tichu\data\runs\cotrain_v8_rulesfix\_rollout_weights.pt"
    positions = generate_full_position_pool(seed=123456, n=n)
    task = rp.RolloutTask(positions, weights, None, 0, 9, 1, True, True, True)
    rp._rollout_chunk(rp.RolloutTask(positions[:4], weights, None, 0, 9, 1, True, True, True))
    prof = cProfile.Profile()
    t = time.perf_counter()
    prof.enable()
    trajs = rp._rollout_chunk(task)
    prof.disable()
    wall = time.perf_counter() - t
    st = pstats.Stats(prof)
    tot = {}
    for (fname, _line, func), (_cc, _nc, tt, _ct, _callers) in st.stats.items():
        key = fname
        if fname == "~":
            key = "<" + func + ">"
        b = bucket(key)
        tot[b] = tot.get(b, 0.0) + tt
    s = sum(tot.values())
    print(f"positions {n}  wall {wall:.2f}s  ({wall / n * 1000:.0f} ms/round, profiled)")
    for b, v in sorted(tot.items(), key=lambda kv: -kv[1]):
        print(f"  {b:40s} {v:7.2f}s  {100 * v / s:5.1f}%")
    st.sort_stats("tottime").print_stats(25)


if __name__ == "__main__":
    main()
