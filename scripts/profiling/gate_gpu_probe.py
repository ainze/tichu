"""Probe: one gate opponent's tournament (4,096 deals x2, lockstep MLAgent) on a
pool of W workers, with each worker's TorchScript nets on DEVICE.

Mirrors `collect_pair_deltas(..., lockstep=True)`: one chunk of deals per worker,
iter9728 vs iter12160 exports. Pool start-up is excluded (timed after a warm
map) so the number is game play only. Also checks the deltas match the CPU run.

usage: gate_gpu_probe.py WORKERS DEVICE [N_DEALS]
"""
import sys, time, multiprocessing as mp

_W = {}
_A = r"C:\workbench\tichu\data\export\cotrain_v8_rulesfix_iter9728"
_B = r"C:\workbench\tichu\data\export\cotrain_v8_reanchor_all_iter12160"
_ATTRS = ("_module", "_schupfen", "_tichu_call", "_grand_call")


def _init(device):
    import torch
    sys.path.insert(0, __file__.rsplit("\\", 1)[0])
    from gpu_rollout_probe import OnDevice
    from tichu_training.ppo.pmcpa import build_export_agent

    torch.set_num_threads(1)
    agents = [build_export_agent(export_dir=_A), build_export_agent(export_dir=_B)]
    if device != "cpu":
        for ag in agents:
            for attr in _ATTRS:
                mod = getattr(ag, attr, None)
                if mod is not None:
                    setattr(ag, attr, OnDevice(mod, device))
    _W["agents"] = agents


def _chunk(positions):
    from tichu_eval.lockstep import play_positions_lockstep
    a, b = _W["agents"]
    t = time.perf_counter()
    totals, _bonus = play_positions_lockstep(a, b, positions)
    return time.perf_counter() - t, totals.tolist()


def main():
    w, device = int(sys.argv[1]), sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 4096
    from tichu_eval.full_position_pool import generate_full_position_pool
    pos = generate_full_position_pool(seed=1_000_000_000, n=n)
    cold = "--cold" in sys.argv
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(w, initializer=_init, initargs=(device,)) as pool:
        if not cold:
            pool.map(_chunk, [generate_full_position_pool(seed=7, n=2)] * w)  # warm
        t = time.perf_counter()
        res = pool.map(_chunk, [pos[i::w] for i in range(w)])
        wall = time.perf_counter() - t
        if cold:
            t2 = time.perf_counter()
            pool.map(_chunk, [pos[i::w] for i in range(w)])
            print(f"cold: pool start->first map done {time.perf_counter() - t0 - (time.perf_counter() - t2):.1f}s, "
                  f"first map {wall:.1f}s, second map {time.perf_counter() - t2:.1f}s", flush=True)
    totals = [x for _, tl in res for x in tl]
    print(f"{device} workers={w} deals={n}: {wall:.1f}s game play "
          f"({1000 * wall / (2 * n):.1f} ms/game wall), worker max {max(c for c, _ in res):.1f}s, "
          f"mean delta {sum(totals) / len(totals):+.2f}", flush=True)


if __name__ == "__main__":
    main()
