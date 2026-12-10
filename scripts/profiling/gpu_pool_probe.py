"""Probe: the co-train rollout pool (W processes) with each worker's nets on DEVICE.

Same per-worker game loop as `ParallelRollout` (lockstep collector, ~512/W games
per worker), but every worker runs its forwards on the GPU (shared by all
workers) instead of 1 CPU thread. Prints the wall time of each 512-game rollout.

usage: gpu_pool_probe.py WORKERS DEVICE [REPEATS]
"""
import sys, time, multiprocessing as mp

_W = {}


def _init(device):
    import torch, yaml
    sys.path.insert(0, __file__.rsplit("\\", 1)[0])
    from gpu_rollout_probe import OnDevice
    from tichu_training.cli import train_cotrain as cli
    from tichu_training.awr.value_baseline import ValueBaseline
    from tichu_training.perfect_info import PERFECT_INFO_DIM

    torch.set_num_threads(1)
    cfg = yaml.safe_load(open(r"C:\workbench\tichu\configs\cotrain_v8_rulesfix.yaml"))
    models = cli._build_models(cli._arch_cfg(cfg))
    critic = ValueBaseline(PERFECT_INFO_DIM, hidden=int(cfg["critic"]["hidden"]),
                           depth=int(cfg["critic"]["depth"]))
    state = torch.load(r"C:\workbench\tichu\data\runs\cotrain_v8_rulesfix\_rollout_weights.pt",
                       map_location="cpu", weights_only=False)
    for k, m in models.items():
        m.load_state_dict(state["models"][k])
    critic.load_state_dict(state["critic"])
    if device != "cpu":
        models = {k: OnDevice(m, device) for k, m in models.items()}
        critic = OnDevice(critic, device)
    _W.update(models=models, critic=critic)


def _chunk(args):
    positions, seed = args
    import torch
    from tichu_training.ppo.cotrain import BatchedCoTrainPolicy
    from tichu_training.ppo.rollout import collect_rollout
    m = _W["models"]
    pol = BatchedCoTrainPolicy(m["play"], m["schupfen"], m["tichu"], m["grand"], _W["critic"],
                               skill_decile=9, perfect_info=True,
                               generator=torch.Generator().manual_seed(seed),
                               train_wish=True, train_dragon=True)
    t = time.perf_counter()
    trajs = collect_rollout(positions, pol, opponent_policy=pol, learner_team=0,
                            skip_forced_play=True)
    return time.perf_counter() - t, sum(len(x.steps) for x in trajs)


def main():
    w, device = int(sys.argv[1]), sys.argv[2]
    repeats = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    from tichu_eval.full_position_pool import generate_full_position_pool
    with mp.get_context("spawn").Pool(w, initializer=_init, initargs=(device,)) as pool:
        pool.map(_chunk, [(generate_full_position_pool(seed=99, n=4), i) for i in range(w)])  # warm
        for r in range(repeats):
            pos = generate_full_position_pool(seed=r * 512, n=512)
            t = time.perf_counter()
            res = pool.map(_chunk, [(pos[i::w], r * 100 + i) for i in range(w)])
            wall = time.perf_counter() - t
            print(f"{device} workers={w} rep{r}: 512 games {wall:.2f}s  "
                  f"worker compute max {max(c for c, _ in res):.2f}s", flush=True)


if __name__ == "__main__":
    main()
