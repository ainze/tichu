"""Two-level shuffle for bundles too large for the page cache.

A full row permutation over a memmapped bundle turns every row into a random
disk read. That was fine while the call and schupfen slices were a few GB; at
v8 each is ~63 GiB, more than the machine's RAM, and a fully random epoch
measured ~3.5 batches/s (about 7 h). The BC bundle solved the same problem
with a block shuffle (`MemmapBCDataset._iter_batches_shuffled`); this is the
same idea for the single-task bundles.

Rows are cut into contiguous blocks of `block_size`. The blocks are visited in
a seeded random order, `buffer_rows // block_size` at a time; each group is
read from disk contiguously into RAM, permuted there, and cut into batches.
Every row is yielded exactly once per epoch.
"""

from __future__ import annotations

from typing import Callable, Iterator, Sequence

import numpy as np

Arrays = tuple[np.ndarray, ...]


def iter_block_shuffled(
    count: int,
    read_rows: Callable[[int, int], Arrays],
    batch_size: int,
    *,
    seed: int,
    block_size: int = 65_536,
    buffer_rows: int = 1_048_576,
    drop_last: bool = False,
) -> Iterator[Arrays]:
    """Yield batches as tuples of arrays, in block-shuffled order.

    `read_rows(start, stop)` returns the bundle's parallel arrays for the
    contiguous row range `[start, stop)`; each must be an in-memory copy.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    rng = np.random.default_rng(seed)
    n_blocks = (count + block_size - 1) // block_size
    starts = rng.permutation(n_blocks).astype(np.int64) * block_size
    per_group = max(1, buffer_rows // block_size)

    carry: Arrays | None = None
    for g in range(0, n_blocks, per_group):
        parts: list[Arrays] = [] if carry is None else [carry]
        for start in starts[g : g + per_group]:
            parts.append(read_rows(int(start), int(min(start + block_size, count))))
        pool = _concat(parts)
        n = len(pool[0])
        order = rng.permutation(n)
        full = (n // batch_size) * batch_size
        for i in range(0, full, batch_size):
            idx = order[i : i + batch_size]
            yield tuple(a[idx] for a in pool)
        rest = order[full:]
        carry = tuple(a[rest] for a in pool) if len(rest) else None
    if carry is not None and not drop_last:
        yield carry


def _concat(parts: Sequence[Arrays]) -> Arrays:
    if len(parts) == 1:
        return parts[0]
    return tuple(np.concatenate(cols) for cols in zip(*parts))
