"""Lockstep batched play: many Rounds in threads, network forwards batched.

The greedy promotion gate plays thousands of Rounds with the deployed MLAgent, one
batch-1 forward per Decision — ~70% of the gate's wall time, ~40% of a co-train
run's. Lockstep play runs a chunk's Rounds concurrently and hands every pending
forward to ONE batched call, leaving the agent's decision logic untouched. These
tests pin the batcher's mechanics and that the gate's margins do not change.
"""

import threading

import numpy as np
import pytest
import torch

from tichu_eval.lockstep import LockstepBatcher, play_positions_lockstep


class _Recorder(torch.nn.Module):
    """Doubles its input and records each call's batch size."""

    def __init__(self):
        super().__init__()
        self.batch_sizes: list[int] = []

    def forward(self, x, skill):
        self.batch_sizes.append(x.shape[0])
        return {"out": x * 2 + skill.unsqueeze(1).float()}


def _run_threads(batcher, fn, n):
    results = [None] * n
    errors = [None] * n

    def body(i):
        try:
            results[i] = fn(i)
        except Exception as e:  # noqa: BLE001 - surfaced to the assertion
            errors[i] = e

    threads = [threading.Thread(target=batcher.run, args=(body, i)) for i in range(n)]
    batcher.expect(n)
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results, errors


def test_concurrent_calls_collapse_into_one_forward_per_round_of_requests():
    batcher = LockstepBatcher()
    rec = _Recorder()
    proxy = batcher.proxy(rec)

    def fn(i):
        outs = []
        for k in range(3):
            x = torch.full((1, 4), float(i * 10 + k))
            outs.append(proxy(x, torch.tensor([i]))["out"])
        return outs

    results, errors = _run_threads(batcher, fn, 8)
    assert errors == [None] * 8
    # 8 threads x 3 sequential calls = 3 batched forwards of 8 rows each.
    assert rec.batch_sizes == [8, 8, 8]
    for i, outs in enumerate(results):
        for k, out in enumerate(outs):
            assert out.shape == (1, 4)
            assert torch.equal(out, torch.full((1, 4), float(i * 10 + k) * 2 + i))


def test_a_thread_that_finishes_early_does_not_stall_the_rest():
    batcher = LockstepBatcher()
    rec = _Recorder()
    proxy = batcher.proxy(rec)

    def fn(i):
        for _ in range(i):  # thread i makes i calls; thread 0 makes none
            proxy(torch.zeros(1, 2), torch.tensor([0]))
        return i

    results, errors = _run_threads(batcher, fn, 5)
    assert errors == [None] * 5 and results == [0, 1, 2, 3, 4]
    assert rec.batch_sizes == [4, 3, 2, 1]


def test_different_modules_are_batched_separately():
    batcher = LockstepBatcher()
    a, b = _Recorder(), _Recorder()
    pa, pb = batcher.proxy(a), batcher.proxy(b)

    def fn(i):
        p = pa if i % 2 else pb
        return p(torch.ones(1, 3), torch.tensor([0]))["out"]

    _, errors = _run_threads(batcher, fn, 6)
    assert errors == [None] * 6
    assert a.batch_sizes == [3] and b.batch_sizes == [3]


def test_tuple_and_tensor_outputs_are_split_per_caller():
    batcher = LockstepBatcher()

    class Heads(torch.nn.Module):
        def forward(self, x, skill):
            return (x, x + 1, x + 2)

    class Single(torch.nn.Module):
        def forward(self, x, skill):
            return x.sum(dim=1, keepdim=True)

    ph, ps = batcher.proxy(Heads()), batcher.proxy(Single())

    def fn(i):
        x = torch.full((1, 2), float(i))
        return ph(x, torch.tensor([0])), ps(x, torch.tensor([0]))

    results, errors = _run_threads(batcher, fn, 4)
    assert errors == [None] * 4
    for i, (heads, single) in enumerate(results):
        assert isinstance(heads, tuple) and len(heads) == 3
        assert torch.equal(heads[2], torch.full((1, 2), i + 2.0))
        assert torch.equal(single, torch.tensor([[2.0 * i]]))


def test_a_failing_forward_raises_in_every_caller_and_frees_the_batch():
    batcher = LockstepBatcher()

    class Boom(torch.nn.Module):
        def forward(self, x, skill):
            raise RuntimeError("boom")

    p = batcher.proxy(Boom())

    def fn(i):
        p(torch.zeros(1, 1), torch.tensor([0]))

    _, errors = _run_threads(batcher, fn, 3)
    assert all(isinstance(e, RuntimeError) for e in errors)


def test_an_exception_outside_a_forward_does_not_deadlock_the_others():
    batcher = LockstepBatcher()
    rec = _Recorder()
    p = batcher.proxy(rec)

    def fn(i):
        if i == 0:
            raise ValueError("engine bug")
        return p(torch.zeros(1, 1), torch.tensor([0]))

    _, errors = _run_threads(batcher, fn, 3)
    assert isinstance(errors[0], ValueError) and errors[1:] == [None, None]
    assert rec.batch_sizes == [2]


# --- Parity with the serial gate ---------------------------------------------

from tichu_eval.full_position_pool import generate_full_position_pool  # noqa: E402
from tichu_training.bc.call_model import GrandTichuCallNetwork, TichuCallNetwork  # noqa: E402
from tichu_training.bc.heads import BCModel  # noqa: E402
from tichu_training.bc.schupfen_model import SchupfenNetwork  # noqa: E402
from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM as _D  # noqa: E402
from tichu_training.ppo.greedy_gate import export_live_models, greedy_pair_margins  # noqa: E402


def _tiny_models(seed: int) -> dict:
    # Same shapes as tests/training/ppo/test_greedy_gate.py; legal-mask trunk on,
    # like the live v7 policy, so the 3-argument forward is batched too.
    torch.manual_seed(seed)
    return {
        "play": BCModel(_D, skill_buckets=10, skill_dim=8, trunk_hidden=32, trunk_depth=1,
                        trunk_out_dim=16, head_hidden=16, use_legal_mask=True),
        "schupfen": SchupfenNetwork(_D, skill_dim=8, hidden=16),
        "tichu": TichuCallNetwork(_D, skill_dim=8, hidden=16),
        "grand": GrandTichuCallNetwork(_D, skill_dim=8, hidden=16),
    }


@pytest.fixture(scope="module")
def two_exports(tmp_path_factory):
    root = tmp_path_factory.mktemp("lockstep")
    return (export_live_models(_tiny_models(seed=0), root / "a"),
            export_live_models(_tiny_models(seed=1), root / "b"))


def test_lockstep_gate_margins_match_serial_exactly(two_exports):
    kw_a, kw_b = two_exports
    positions = generate_full_position_pool(seed=3, n=12)
    serial = greedy_pair_margins(kw_a, kw_b, positions, skill_decile=9, workers=1)
    lockstep = greedy_pair_margins(kw_a, kw_b, positions, skill_decile=9, workers=1,
                                   lockstep=True)
    np.testing.assert_array_equal(serial[0], lockstep[0])
    np.testing.assert_array_equal(serial[1], lockstep[1])
    assert np.any(serial[0] != 0)  # the two policies really differ


def test_lockstep_parallel_matches_serial(two_exports):
    kw_a, kw_b = two_exports
    positions = generate_full_position_pool(seed=4, n=10)
    serial = greedy_pair_margins(kw_a, kw_b, positions, skill_decile=9, workers=1)
    parallel = greedy_pair_margins(kw_a, kw_b, positions, skill_decile=9, workers=2,
                                   lockstep=True)
    np.testing.assert_array_equal(serial[0], parallel[0])
    np.testing.assert_array_equal(serial[1], parallel[1])


def test_play_positions_lockstep_returns_position_order(two_exports):
    from tichu_training.cli.check_cotrain import _build_agent
    from tichu_eval.tournament import _play_pair_full

    kw_a, kw_b = two_exports
    a = _build_agent("ml", skill_decile=9, **kw_a)
    b = _build_agent("ml", skill_decile=9, **kw_b)
    positions = generate_full_position_pool(seed=5, n=6)
    want = _play_pair_full(a, b, positions)
    got = play_positions_lockstep(a, b, positions)
    np.testing.assert_array_equal(want[0], got[0])
    np.testing.assert_array_equal(want[1], got[1])
