"""Datasets + training loop for the Tichu/Grand Tichu call networks.

`SyntheticCallDataset` mixes positives and negatives at a configurable rate
for the smoke path. The production source is the calls bundle `parse_bsw`
writes from its Rust replay (`call_materialised.MemmapCallDataset`).
"""

import csv
import hashlib
import logging
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from tichu_training.bc.call_model import CallNetwork


log = logging.getLogger("tichu_training.bc.call_training")


_DEFAULT_RECENCY_CUTOFF: int = 1855844
_DEFAULT_RECENCY_WEIGHT: float = 0.5
_NEUTRAL_SKILL_DECILE: int = 10  # matches ParquetBCDataset


@dataclass
class CallExample:
    features: np.ndarray
    target: int  # 0 = no-call, 1 = call
    skill_decile: int
    sample_weight: float = 1.0
    # game_id: stable key for game-level train/val splitting (string, hashed),
    # AND provenance carried into the materialised bundle meta (ADR-0020).
    # round_id is bundle provenance only. Empty/0 for synthetic / standalone.
    game_id: str = ""
    round_id: int = 0


class SyntheticCallDataset(Iterable[CallExample]):
    """Deterministic call examples; mixes positives at the requested rate."""

    def __init__(
        self,
        *,
        seed: int = 0,
        n_examples: int = 200,
        positive_rate: float = 0.3,
        feature_dim: int | None = None,
        skill_buckets: int = 10,
        binary_features: bool = False,
    ) -> None:
        if feature_dim is None:
            from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM
            feature_dim = FEATURIZER_OUTPUT_DIM
        self.seed = seed
        self.n_examples = n_examples
        self.positive_rate = positive_rate
        self.feature_dim = feature_dim
        self.skill_buckets = skill_buckets
        # 0/1 indicator columns + float continuous columns — the value
        # contract the materialised bundle's bit-packer requires. Mirrors
        # `SyntheticBCDataset`. Default False keeps the all-Gaussian features.
        self.binary_features = binary_features

    def __iter__(self) -> Iterator[CallExample]:
        rng = np.random.default_rng(self.seed)
        cont_idx = None
        if self.binary_features:
            from tichu_training.featurizer import CONTINUOUS_FEATURE_COLUMNS
            cont_idx = np.asarray(
                [c for c in CONTINUOUS_FEATURE_COLUMNS if c < self.feature_dim],
                dtype=np.intp,
            )
        for _ in range(self.n_examples):
            target = int(rng.random() < self.positive_rate)
            if self.binary_features:
                features = (rng.random(self.feature_dim) < 0.5).astype(np.float32)
                if cont_idx.size:
                    features[cont_idx] = rng.standard_normal(
                        cont_idx.size
                    ).astype(np.float32)
            else:
                features = rng.standard_normal(self.feature_dim).astype(np.float32)
            # 10% cold-start; otherwise rated.
            if rng.random() < 0.1:
                skill = self.skill_buckets
            else:
                skill = int(rng.integers(0, self.skill_buckets))
            yield CallExample(features=features, target=target, skill_decile=skill)


def _sample_weight(game_id: str, recency_cutoff: int, recency_weight: float) -> float:
    try:
        gid = int(game_id)
    except (TypeError, ValueError):
        return 1.0
    return 1.0 if gid >= recency_cutoff else recency_weight


def _stack(examples: Sequence[CallExample]) -> dict[str, torch.Tensor]:
    return {
        "features": torch.from_numpy(np.stack([e.features for e in examples])),
        "target": torch.tensor([e.target for e in examples], dtype=torch.long),
        "skill_decile": torch.tensor([e.skill_decile for e in examples], dtype=torch.long),
        "sample_weight": torch.tensor([e.sample_weight for e in examples], dtype=torch.float32),
    }


def _batched(it: Iterable[CallExample], batch_size: int) -> Iterator[list[CallExample]]:
    """Yield successive `batch_size`-sized lists from a possibly-streaming iterable.
    The last batch may be short; empty iterables yield nothing."""
    batch: list[CallExample] = []
    for ex in it:
        batch.append(ex)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def train_one_call_epoch(
    network: CallNetwork,
    examples: Iterable[CallExample],
    optimizer: torch.optim.Optimizer,
    *,
    batch_size: int,
    log_path: Path,
    desc: str | None = None,
) -> float:
    """One pass over `examples` (any `Iterable[CallExample]` — list, generator,
    or `ParquetCallDataset`). One pass = one epoch; multi-epoch is the caller's
    responsibility (re-iterate the source, or wrap in `list(...)` once).

    Shows a tqdm progress bar; the postfix is the rolling mean loss/accuracy
    over the last 100 batches. With a `Sized` container the bar shows ETA; for
    streaming sources the total is unknown so it shows rate + count only.
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not log_path.exists()
    step = _next_step(log_path)
    last_loss = float("inf")
    rows: list[dict[str, float]] = []

    # tqdm total: number of batches if examples has __len__, else None.
    try:
        n_examples = len(examples)  # type: ignore[arg-type]
        total_batches: int | None = (n_examples + batch_size - 1) // batch_size
    except TypeError:
        total_batches = None

    device = next(network.parameters()).device
    pbar = tqdm(
        _batched(examples, batch_size),
        total=total_batches, desc=desc or "train", unit="batch",
    )
    # Rolling window over the last 100 batches for a stable postfix readout.
    recent_loss: deque[float] = deque(maxlen=100)
    recent_acc: deque[float] = deque(maxlen=100)
    n_batches = 0
    for batch in pbar:
        tensors = {k: v.to(device) for k, v in _stack(batch).items()}
        logits = network(tensors["features"], tensors["skill_decile"])
        per_sample = F.cross_entropy(logits, tensors["target"], reduction="none")
        loss = (per_sample * tensors["sample_weight"]).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            pred = logits.argmax(dim=-1)
            acc = (pred == tensors["target"]).float().mean().item()
        batch_loss = float(loss.detach())
        rows.append({"step": step, "loss": batch_loss, "accuracy": acc})
        last_loss = batch_loss
        step += 1
        n_batches += 1
        recent_loss.append(batch_loss)
        recent_acc.append(acc)
        if n_batches % 10 == 0:
            pbar.set_postfix(
                loss=f"{sum(recent_loss) / len(recent_loss):.4f}",
                acc=f"{sum(recent_acc) / len(recent_acc):.3f}",
            )
    pbar.close()

    with log_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["step", "loss", "accuracy"])
        if new_file:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return last_loss


def _next_step(log_path: Path) -> int:
    if not log_path.exists():
        return 0
    with log_path.open("r", encoding="utf-8") as fh:
        return sum(1 for _ in fh) - 1


def calling_rate_by_decile(
    network: CallNetwork, examples: Sequence[CallExample]
) -> dict[int, float]:
    """Predicted P(call) > 0.5 → 1, grouped by skill_decile."""
    if not examples:
        return {}
    device = next(network.parameters()).device
    tensors = {k: v.to(device) for k, v in _stack(examples).items()}
    with torch.no_grad():
        probs = torch.softmax(network(tensors["features"], tensors["skill_decile"]), dim=-1)
        call_prob = probs[:, 1]
        calls = (call_prob > 0.5).long()
    by_decile: dict[int, list[int]] = defaultdict(list)
    deciles = tensors["skill_decile"].tolist()
    for d, c in zip(deciles, calls.tolist()):
        by_decile[int(d)].append(int(c))
    return {d: sum(v) / len(v) for d, v in by_decile.items()}


def split_examples_by_game(
    examples: Sequence[CallExample],
    *,
    val_frac: float,
    seed: int = 0,
) -> tuple[list[CallExample], list[CallExample]]:
    """Deterministic train/val split that keeps whole games on one side.

    Examples within a single game span all 4 seats and (for tichu) hands
    drawn from the same deal. Splitting at the example level would leak
    that within-game correlation into val. Hashing on `game_id` ensures
    every example from one game lands on the same side.

    `val_frac=0` returns `(all_examples, [])`. Examples with empty
    `game_id` (the synthetic dataset) all hash to the same bucket and
    so all land on one side.
    """
    if val_frac <= 0:
        return list(examples), []
    if val_frac >= 1:
        return [], list(examples)
    threshold = int(round(val_frac * 10_000))
    salt = str(seed).encode()
    train: list[CallExample] = []
    val: list[CallExample] = []
    for ex in examples:
        h = hashlib.blake2b(
            salt + b":" + ex.game_id.encode(), digest_size=4,
        ).digest()
        bucket = int.from_bytes(h, "big") % 10_000
        (val if bucket < threshold else train).append(ex)
    return train, val


def _binary_auc(probs: np.ndarray, labels: np.ndarray) -> float:
    """ROC-AUC via Mann-Whitney U with average-rank tie handling.

    Returns NaN when one class is absent (AUC undefined). No sklearn
    dependency — pure numpy.
    """
    n = probs.shape[0]
    n_pos = int(labels.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(probs, kind="stable")
    sorted_probs = probs[order]
    sorted_labels = labels[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_probs[j + 1] == sorted_probs[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2.0 + 1.0  # 1-indexed average rank
        i = j + 1
    sum_ranks_pos = float(ranks[sorted_labels == 1].sum())
    return (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def evaluate_call_examples(
    network: CallNetwork,
    examples: Sequence[CallExample],
    *,
    batch_size: int,
) -> dict[str, float]:
    """Unweighted val-set metrics: loss, accuracy, AUC, n, positive fraction.

    Loss is unweighted cross-entropy (recency weights are a training-time
    knob, not a held-out metric). AUC is the right call-quality signal
    given the heavy class imbalance — accuracy is dominated by the
    majority class.
    """
    if not examples:
        return {"n": 0.0, "loss": float("nan"), "accuracy": float("nan"),
                "auc": float("nan"), "pos_frac": float("nan")}
    device = next(network.parameters()).device
    network.eval()
    total_loss = 0.0
    total_correct = 0
    total_n = 0
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    with torch.no_grad():
        for batch in _batched(iter(examples), batch_size):
            tensors = {k: v.to(device) for k, v in _stack(batch).items()}
            logits = network(tensors["features"], tensors["skill_decile"])
            loss = F.cross_entropy(logits, tensors["target"], reduction="sum")
            pred = logits.argmax(dim=-1)
            probs = torch.softmax(logits, dim=-1)[:, 1]
            total_loss += float(loss.item())
            total_correct += int((pred == tensors["target"]).sum().item())
            total_n += int(tensors["target"].shape[0])
            all_probs.append(probs.cpu().numpy())
            all_labels.append(tensors["target"].cpu().numpy())
    network.train()
    probs_arr = np.concatenate(all_probs)
    labels_arr = np.concatenate(all_labels).astype(np.int64)
    return {
        "n": float(total_n),
        "loss": total_loss / total_n,
        "accuracy": total_correct / total_n,
        "auc": _binary_auc(probs_arr, labels_arr),
        "pos_frac": float(labels_arr.mean()),
    }


def write_calling_rate_csv(
    network: CallNetwork, examples: Sequence[CallExample], path: Path
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rates = calling_rate_by_decile(network, examples)
    by_decile_n: dict[int, int] = defaultdict(int)
    for e in examples:
        by_decile_n[e.skill_decile] += 1
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["decile", "n", "calling_rate"])
        writer.writeheader()
        for decile in sorted(rates.keys()):
            writer.writerow({
                "decile": decile,
                "n": by_decile_n[decile],
                "calling_rate": rates[decile],
            })


# ----------------------------------------------------------------------
# Streaming (memmap fast-path) variants — never materialise the slice.
# ----------------------------------------------------------------------

_VAL_BUCKETS = 10_000


def _val_bucket(game_id: np.ndarray, seed: int) -> np.ndarray:
    """Vectorised game-level hash → bucket in [0, _VAL_BUCKETS).

    The streaming analogue of `split_examples_by_game`: same game_id maps to
    the same bucket, so a game's rows never straddle the train/val boundary.
    Uses a splitmix64 finaliser on the u4 game_id rather than blake2b on the
    string repr, so the split differs from the materialised path's — fine for
    a fresh run, and far cheaper than 88M per-row hash calls. game_id 0 (the
    synthetic / empty sentinel) all lands in one bucket, matching the
    materialised path's "empty game_id all on one side" behaviour.
    """
    with np.errstate(over="ignore"):
        z = game_id.astype(np.uint64) + np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
        return (z % np.uint64(_VAL_BUCKETS)).astype(np.int64)


def train_one_call_epoch_batched(
    network: CallNetwork,
    batches: Iterable[dict],
    optimizer: torch.optim.Optimizer,
    *,
    log_path: Path,
    desc: str | None = None,
    total_batches: int | None = None,
    val_frac: float = 0.0,
    val_seed: int = 0,
) -> tuple[float, dict[str, float], dict[int, float], dict[int, int]]:
    """Streaming epoch over pre-stacked numpy batch dicts (the memmap fast
    path). Returns `(last_loss, val_metrics, calling_rate_by_decile,
    decile_counts)`.

    A game-level val holdout is carved per batch by a game_id hash fixed by
    `val_seed` (so the holdout is identical every epoch). Train rows get the
    usual weighted-CE step (one step.csv row per fired batch); the held-out
    rows are forwarded **in the same sweep** (no grad) to accumulate val
    metrics + calling-rate — so there is no second full pass over the slice.

    The val metrics are therefore an *online* estimate: each held-out row is
    scored by the net as it stood at that step, not by a single post-epoch
    snapshot. Early-epoch rows see a less-trained net, so the figure is a
    monitoring signal, not a precise held-out number. Calling-rate / decile
    counts are accumulated over ALL rows (train + val) seen in the sweep.
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not log_path.exists()
    step = _next_step(log_path)
    last_loss = float("inf")
    rows: list[dict[str, float]] = []
    threshold = int(round(val_frac * _VAL_BUCKETS)) if val_frac > 0 else 0
    device = next(network.parameters()).device

    # Online val + calling-rate accumulators (folded into the train sweep).
    v_loss = 0.0
    v_correct = 0
    v_n = 0
    v_probs: list[np.ndarray] = []
    v_labels: list[np.ndarray] = []
    called_by_decile: dict[int, int] = defaultdict(int)
    n_by_decile: dict[int, int] = defaultdict(int)

    def _accumulate_rate(deciles: np.ndarray, called: np.ndarray) -> None:
        for d in np.unique(deciles):
            m = deciles == d
            n_by_decile[int(d)] += int(m.sum())
            called_by_decile[int(d)] += int(called[m].sum())

    pbar = tqdm(batches, total=total_batches, desc=desc or "train", unit="batch")
    recent_loss: deque[float] = deque(maxlen=100)
    recent_acc: deque[float] = deque(maxlen=100)
    n_batches = 0
    for batch in pbar:
        if threshold > 0:
            buckets = _val_bucket(batch["game_id"], val_seed)
            train_np = buckets >= threshold
            val_np = ~train_np
        else:
            train_np = np.ones(batch["target"].shape[0], dtype=bool)
            val_np = np.zeros_like(train_np)

        # ---- train step on the train-side rows ----
        if train_np.any():
            feats = torch.from_numpy(np.ascontiguousarray(batch["features"][train_np])).to(device)
            target = torch.from_numpy(np.ascontiguousarray(batch["target"][train_np])).long().to(device)
            skill = torch.from_numpy(np.ascontiguousarray(batch["skill_decile"][train_np])).long().to(device)
            sw = torch.from_numpy(np.ascontiguousarray(batch["sample_weight"][train_np])).float().to(device)
            logits = network(feats, skill)
            per_sample = F.cross_entropy(logits, target, reduction="none")
            loss = (per_sample * sw).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                acc = (logits.argmax(dim=-1) == target).float().mean().item()
                tcalled = (torch.softmax(logits, dim=-1)[:, 1] > 0.5).cpu().numpy()
            _accumulate_rate(batch["skill_decile"][train_np], tcalled)
            batch_loss = float(loss.detach())
            rows.append({"step": step, "loss": batch_loss, "accuracy": acc})
            last_loss = batch_loss
            step += 1
            n_batches += 1
            recent_loss.append(batch_loss)
            recent_acc.append(acc)
            if n_batches % 10 == 0:
                pbar.set_postfix(
                    loss=f"{sum(recent_loss) / len(recent_loss):.4f}",
                    acc=f"{sum(recent_acc) / len(recent_acc):.3f}",
                )

        # ---- online val on the held-out rows (no grad, same sweep) ----
        if val_np.any():
            with torch.no_grad():
                vfeats = torch.from_numpy(np.ascontiguousarray(batch["features"][val_np])).to(device)
                vskill = torch.from_numpy(np.ascontiguousarray(batch["skill_decile"][val_np])).long().to(device)
                vt = torch.from_numpy(np.ascontiguousarray(batch["target"][val_np])).long().to(device)
                vlogits = network(vfeats, vskill)
                vprobs = torch.softmax(vlogits, dim=-1)[:, 1]
                v_loss += float(F.cross_entropy(vlogits, vt, reduction="sum").item())
                v_correct += int((vlogits.argmax(dim=-1) == vt).sum().item())
                v_n += int(vt.shape[0])
                vprobs_np = vprobs.cpu().numpy()
                v_probs.append(vprobs_np)
                v_labels.append(vt.cpu().numpy())
            _accumulate_rate(batch["skill_decile"][val_np], vprobs_np > 0.5)
    pbar.close()

    with log_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["step", "loss", "accuracy"])
        if new_file:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)

    rates = {
        d: (called_by_decile[d] / n_by_decile[d] if n_by_decile[d] else 0.0)
        for d in n_by_decile
    }
    if v_n == 0:
        metrics = {"n": 0.0, "loss": float("nan"), "accuracy": float("nan"),
                   "auc": float("nan"), "pos_frac": float("nan")}
    else:
        probs_arr = np.concatenate(v_probs)
        labels_arr = np.concatenate(v_labels).astype(np.int64)
        metrics = {
            "n": float(v_n),
            "loss": v_loss / v_n,
            "accuracy": v_correct / v_n,
            "auc": _binary_auc(probs_arr, labels_arr),
            "pos_frac": float(labels_arr.mean()),
        }
    return last_loss, metrics, rates, dict(n_by_decile)


def write_calling_rate_rows(
    path: Path, rates: dict[int, float], decile_counts: dict[int, int],
) -> None:
    """Write a calling-rate-by-decile CSV from pre-aggregated counts (the
    streaming path's analogue of `write_calling_rate_csv`)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["decile", "n", "calling_rate"])
        writer.writeheader()
        for decile in sorted(rates.keys()):
            writer.writerow({
                "decile": decile,
                "n": decile_counts.get(decile, 0),
                "calling_rate": rates[decile],
            })
