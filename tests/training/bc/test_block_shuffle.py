"""The block shuffle must lose no row, repeat no row, keep parallel arrays
aligned, and never ask the bundle for anything but contiguous block ranges."""

import numpy as np
import pytest

from tichu_training.bc.block_shuffle import iter_block_shuffled


def _run(count, batch_size, **kw):
    reads: list[tuple[int, int]] = []

    def read_rows(start, stop):
        reads.append((start, stop))
        ids = np.arange(start, stop, dtype=np.int64)
        return ids, ids * 10

    batches = list(iter_block_shuffled(count, read_rows, batch_size, **kw))
    return batches, reads


@pytest.mark.parametrize("count", [1, 7, 64, 1000, 1037])
def test_every_row_once_and_arrays_stay_aligned(count):
    batches, reads = _run(count, 16, seed=3, block_size=64, buffer_rows=256)
    ids = np.concatenate([b[0] for b in batches])
    assert sorted(ids.tolist()) == list(range(count))
    for a, b in batches:
        assert np.array_equal(b, a * 10)
    # Only whole blocks are read, each exactly once.
    assert sorted(reads) == [(s, min(s + 64, count)) for s in range(0, count, 64)]


def test_batches_are_full_except_the_last():
    batches, _ = _run(1037, 16, seed=0, block_size=64, buffer_rows=256)
    sizes = [len(b[0]) for b in batches]
    assert all(s == 16 for s in sizes[:-1])
    assert sizes[-1] == 1037 % 16
    dropped, _ = _run(1037, 16, seed=0, block_size=64, buffer_rows=256, drop_last=True)
    assert all(len(b[0]) == 16 for b in dropped)
    assert sum(len(b[0]) for b in dropped) == (1037 // 16) * 16


def test_order_is_seeded_and_actually_mixed():
    a, _ = _run(1000, 16, seed=1, block_size=64, buffer_rows=256)
    b, _ = _run(1000, 16, seed=1, block_size=64, buffer_rows=256)
    c, _ = _run(1000, 16, seed=2, block_size=64, buffer_rows=256)
    flat = lambda bs: np.concatenate([x[0] for x in bs]).tolist()
    assert flat(a) == flat(b)
    assert flat(a) != flat(c)
    # A batch draws from more than one block (rows are mixed across blocks).
    assert len({i // 64 for i in a[0][0].tolist()}) > 1
