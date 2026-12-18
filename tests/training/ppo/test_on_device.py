"""OnDevice: a net on another device behind the unchanged CPU-tensor interface."""

import pytest
import torch

from tichu_training.ppo.on_device import OnDevice

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 3)
        self.flag = "seen-through"

    def forward(self, x, skill, mask=None):
        y = self.lin(x) + skill.unsqueeze(-1).float()
        return {"play": y, "pair": (y * 2, [y.sum(-1)]), "n": 3}


def test_cpu_wrap_is_a_passthrough_with_attribute_fallthrough():
    torch.manual_seed(0)
    net = _Net()
    x, s = torch.randn(5, 4), torch.full((5,), 9)
    want = net(x, s)
    got = OnDevice(net, "cpu")(x, s)
    assert torch.equal(got["play"], want["play"])
    assert got["n"] == 3
    assert OnDevice(net, "cpu").flag == "seen-through"


@cuda
def test_cuda_wrap_matches_cpu_and_returns_cpu_tensors():
    torch.manual_seed(0)
    net = _Net()
    x, s = torch.randn(5, 4), torch.full((5,), 9)
    want = net(x, s)
    got = OnDevice(net, "cuda")(x, s, mask=None)
    for a, b in [(got["play"], want["play"]), (got["pair"][0], want["pair"][0]),
                 (got["pair"][1][0], want["pair"][1][0])]:
        assert a.device.type == "cpu"
        assert torch.allclose(a, b, atol=1e-5)
    assert next(net.parameters()).device.type == "cuda"
