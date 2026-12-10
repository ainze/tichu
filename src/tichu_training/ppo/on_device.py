"""Run a net on another device behind an unchanged CPU-tensor interface.

The co-train rollout and the greedy gate drive their nets from CPU-side game code:
they build CPU feature tensors, call the module, and read the outputs back on the
CPU (sampling, masks, bookkeeping). `OnDevice` lets those same call sites use a GPU
copy of the net: inputs move to the device, outputs come back to the CPU, so nothing
else changes. Measured 2026-12-10 (docs/notes/2026-12-10-rust-cotrain-profile.md):
10 rollout workers sharing the GPU this way play a 512-game rollout in 2.6 s vs
4.4 s on one CPU thread each; a gate opponent's 8,192 games in 31 s vs 48 s.
"""

import torch

# The deployed MLAgent's net attributes (the same set `tichu_eval.lockstep` proxies).
AGENT_NET_ATTRS = ("_module", "_schupfen", "_tichu_call", "_grand_call")


def _to_cpu(out):
    if isinstance(out, torch.Tensor):
        return out.cpu()
    if isinstance(out, dict):
        return {k: _to_cpu(v) for k, v in out.items()}
    if isinstance(out, (tuple, list)):
        return type(out)(_to_cpu(v) for v in out)
    return out


class OnDevice(torch.nn.Module):
    """`inner` on `device`; tensor args move there, outputs (tensor / dict / tuple /
    list, nested) come back to the CPU. Attribute reads fall through to `inner`, so
    code that inspects the wrapped net (heads, flags) sees the real one."""

    def __init__(self, inner, device) -> None:
        super().__init__()
        self.inner = inner.to(device)
        self.device = torch.device(device)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)

    def forward(self, *args, **kwargs):
        def to(v):
            return v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v

        out = self.inner(*[to(a) for a in args], **{k: to(v) for k, v in kwargs.items()})
        return _to_cpu(out)


def resolve_device(device: str) -> str:
    """`device`, or "cpu" when CUDA was asked for but isn't available."""
    device = str(device or "cpu")
    if device != "cpu" and not torch.cuda.is_available():
        print(f"  device={device} requested but CUDA unavailable -> CPU", flush=True)
        return "cpu"
    return device


def agent_on_device(device: str, build):
    """Build an agent with `build()` and move its nets to `device` (spawn-safe when
    `build` is a module-level partial). `device == "cpu"` returns it untouched."""
    agent = build()
    if device != "cpu":
        for attr in AGENT_NET_ATTRS:
            net = getattr(agent, attr, None)
            if net is not None:
                setattr(agent, attr, OnDevice(net, device))
    return agent
