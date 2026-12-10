"""Probe: play a whole co-train rollout in ONE process with the nets on the GPU.

The collector already advances all its games in lockstep and batches every
decision tick into one forward, so a single process holding all 512 games gives
batches ~10x larger than a pool worker's. This wraps each net so inputs go to
the GPU and outputs come back to the CPU (sampling, bookkeeping unchanged), then
times the rollout and the share spent inside the nets. No training code changes.

usage: gpu_rollout_probe.py N_POSITIONS DEVICE [REPEATS]
"""
import sys, time, yaml, torch


class OnDevice(torch.nn.Module):
    """Run `inner` on `device`; move tensor inputs there and outputs back to CPU."""

    def __init__(self, inner, device):
        super().__init__()
        self.inner = inner.to(device).eval()
        self.device = device

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)

    def forward(self, *args, **kwargs):
        to = lambda v: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v
        out = self.inner(*[to(a) for a in args], **{k: to(v) for k, v in kwargs.items()})
        return _cpu(out)


def _cpu(out):
    if isinstance(out, torch.Tensor):
        return out.cpu()
    if isinstance(out, dict):
        return {k: _cpu(v) for k, v in out.items()}
    if isinstance(out, (tuple, list)):
        return type(out)(_cpu(v) for v in out)
    return out


def main():
    n, device = int(sys.argv[1]), sys.argv[2]
    repeats = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    torch.set_num_threads(1)
    cfg = yaml.safe_load(open(r"C:\workbench\tichu\configs\cotrain_v8_rulesfix.yaml"))
    from tichu_training.cli import train_cotrain as cli
    from tichu_training.awr.value_baseline import ValueBaseline
    from tichu_training.perfect_info import PERFECT_INFO_DIM
    from tichu_training.ppo.cotrain import BatchedCoTrainPolicy
    from tichu_training.ppo.rollout import collect_rollout
    from tichu_eval.full_position_pool import generate_full_position_pool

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

    for r in range(repeats):
        pos = generate_full_position_pool(seed=r * n, n=n)
        gen = torch.Generator().manual_seed(r)
        pol = BatchedCoTrainPolicy(models["play"], models["schupfen"], models["tichu"],
                                   models["grand"], critic, skill_decile=9, perfect_info=True,
                                   generator=gen, train_wish=True, train_dragon=True)
        F[0] = 0.0
        t = time.perf_counter()
        trajs = collect_rollout(pos, pol, opponent_policy=pol, learner_team=0, skip_forced_play=True)
        wall = time.perf_counter() - t
        steps = sum(len(x.steps) for x in trajs)
        print(f"{device} n={n} rep{r}: wall {wall:.2f}s  nets {F[0]:.2f}s ({100 * F[0] / wall:.0f}%)  "
              f"python {wall - F[0]:.2f}s  steps {steps}", flush=True)


if __name__ == "__main__":
    main()
