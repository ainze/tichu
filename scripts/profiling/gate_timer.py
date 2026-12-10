"""One greedy-gate tournament chunk timed like a gate worker (lockstep, MLAgent).

iter9728 export vs iter12160 export, seat-swapped, `play_positions_lockstep` as
`collect_pair_deltas(..., lockstep=True)` runs it in each pool worker. Splits wall
into net forward (`nn.Module.__call__`, TorchScript included) and the rest.
`--profile` adds a cProfile bucket split of the rest. Prints one JSON line.
"""
import json, sys, time, torch


def main():
    n, seed = int(sys.argv[1]), int(sys.argv[2])
    prof = "--profile" in sys.argv
    torch.set_num_threads(1)
    from tichu_training.ppo.pmcpa import build_export_agent
    from tichu_eval.full_position_pool import generate_full_position_pool
    from tichu_eval.lockstep import play_positions_lockstep

    a = build_export_agent(export_dir=r"C:\workbench\tichu\data\export\cotrain_v8_rulesfix_iter9728")
    b = build_export_agent(export_dir=r"C:\workbench\tichu\data\export\cotrain_v8_reanchor_all_iter12160")
    pos = generate_full_position_pool(seed=seed, n=n)
    play_positions_lockstep(a, b, pos[:4])  # warm
    F, calls = [0.0], [0]
    orig = torch.nn.Module.__call__

    def timed(self, *x, **k):
        if timed.depth:
            return orig(self, *x, **k)
        timed.depth = 1
        t0 = time.perf_counter()
        try:
            return orig(self, *x, **k)
        finally:
            F[0] += time.perf_counter() - t0
            calls[0] += 1
            timed.depth = 0
    timed.depth = 0
    torch.nn.Module.__call__ = timed
    if prof:
        import cProfile, pstats
        p = cProfile.Profile(); p.enable()
    t = time.perf_counter()
    play_positions_lockstep(a, b, pos)
    wall = time.perf_counter() - t
    out = {"n": n, "games": 2 * n, "wall": wall, "forward": F[0], "forward_calls": calls[0],
           "ms_per_game": 1000 * wall / (2 * n)}
    if prof:
        p.disable()
        tot = {}
        for (fname, _l, func), (_cc, _nc, tt, _ct, _c) in pstats.Stats(p).stats.items():
            f = (fname if fname != "~" else "<" + func + ">").replace("\\", "/")
            if "torch" in f:
                k = "torch"
            elif "/tichu_engine/" in f:
                k = "engine"
            elif "featuriz" in f or "rich_history" in f or "card_slots" in f:
                k = "featurizer"
            elif "/tichu_" in f:
                k = "agent/eval glue"
            else:
                k = "builtins/other"
            tot[k] = tot.get(k, 0.0) + tt
        s = sum(tot.values())
        out["cprofile_share"] = {k: round(v / s, 3) for k, v in sorted(tot.items(), key=lambda kv: -kv[1])}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
