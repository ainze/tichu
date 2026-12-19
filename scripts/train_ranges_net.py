"""Train the ranges net (docs/notes/2026-12-14-belief-weighted-deals.md).

    python scripts/train_ranges_net.py data/ranges_v8/part*.bin --out data/ranges_v8/net [--independent]

The net deals the hidden cards slot by slot (Dragon, Phoenix, Mahjong, Dog, aces down to
2s): per slot a chance for each split of its unseen cards over the other three hands,
next seat first. Rows come from `belief_test gen`. With --independent a slot sees only
the position, not the hand room left nor the splits dealt before it.
"""
import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SLOTS, SPLITS, FEATURES = 17, 35, 965
HEAD = np.dtype([("deal", "<u4"), ("nnz", "<u2"), ("label", "u1", SLOTS),
                 ("room", "u1", (SLOTS, 3)), ("mask", "<u8", SLOTS)])
SPLIT = np.array([(a, b, n - a - b) for n in range(5) for a in range(n + 1) for b in range(n - a + 1)])


def load(paths):
    heads, index, value = [], [], []
    for path in paths:
        raw = Path(path).read_bytes()
        at, n = 0, len(raw)
        while at + HEAD.itemsize <= n:
            h = np.frombuffer(raw, HEAD, 1, at)
            at += HEAD.itemsize
            k = int(h["nnz"][0])
            f = np.frombuffer(raw, np.dtype([("i", "<u2"), ("v", "<f4")]), k, at)
            at += 6 * k
            heads.append(h)
            index.append(f["i"])
            value.append(f["v"])
    heads = np.concatenate(heads)
    offsets = np.concatenate([[0], np.cumsum([len(i) for i in index])])
    return heads, np.concatenate(index), np.concatenate(value), offsets


class RangesNet(nn.Module):
    def __init__(self, hidden=512, head=256, independent=False):
        super().__init__()
        self.independent = independent
        self.trunk = nn.Sequential(
            nn.Linear(FEATURES, hidden), nn.GELU(), nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden), nn.GELU(), nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden), nn.GELU(), nn.LayerNorm(hidden),
        )
        extra = SLOTS + (0 if independent else 3 + SLOTS * 3)
        self.head = nn.Sequential(
            nn.Linear(hidden + extra, head), nn.GELU(), nn.LayerNorm(head), nn.Linear(head, SPLITS),
        )

    def forward(self, x, room, before):
        """x [B, 965]; room [B, 17, 3] cards left per hand before each slot; before
        [B, 17, 51] the splits of the earlier slots. Returns logits [B, 17, 35]."""
        b = x.shape[0]
        h = self.trunk(x).unsqueeze(1).expand(b, SLOTS, -1)
        slot = torch.eye(SLOTS, device=x.device).expand(b, -1, -1)
        parts = [h, slot] if self.independent else [h, slot, room / 14.0, before / 4.0]
        return self.head(torch.cat(parts, -1))


def batch(heads, index, value, offsets, rows, device):
    starts, ends = offsets[rows], offsets[rows + 1]
    lens = ends - starts
    flat = np.concatenate([np.arange(s, e) for s, e in zip(starts, ends)])
    row_of = np.repeat(np.arange(len(rows)), lens)
    x = torch.zeros(len(rows), FEATURES, device=device)
    x[torch.from_numpy(row_of).to(device), torch.from_numpy(index[flat].astype(np.int64)).to(device)] = \
        torch.from_numpy(value[flat]).to(device)
    h = heads[rows]
    label = torch.from_numpy(h["label"].astype(np.int64)).to(device)
    room = torch.from_numpy(h["room"].astype(np.float32)).to(device)
    split = torch.from_numpy(SPLIT[h["label"]].astype(np.float32)).to(device)  # [B,17,3]
    earlier = torch.tril(torch.ones(SLOTS, SLOTS, device=device), -1)  # slot i sees j < i
    before = (earlier[None, :, :, None] * split[:, None, :, :]).reshape(len(rows), SLOTS, SLOTS * 3)
    bits = torch.from_numpy(np.ascontiguousarray(h["mask"]).view(np.int64)).to(device)
    mask = (bits[..., None] >> torch.arange(SPLITS, device=device)) & 1
    return x, room, before, label, mask.bool()


def uniform_nll(heads, rows):
    """NLL of the true splits if the unseen cards were dealt at random into the room left."""
    h = heads[rows]
    room = h["room"].astype(np.int64)
    s = SPLIT[h["label"]]
    lg = lambda n: np.vectorize(math.lgamma)(n + 1.0)
    comb = lambda n, k: lg(n) - lg(k) - lg(n - k)
    total = room.sum(-1)
    n = s.sum(-1)
    p = comb(room, s).sum(-1) - comb(total, n)
    return -p.sum(-1).mean()


def nll(model, data, rows, device, size=8192):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for i in range(0, len(rows), size):
            x, room, before, label, mask = batch(*data, rows[i:i + size], device)
            logits = model(x, room, before).masked_fill(~mask, -1e9)
            total += F.cross_entropy(logits.reshape(-1, SPLITS), label.reshape(-1), reduction="sum").item()
    model.train()
    return total / len(rows)


def export(state, path):
    """Write a state dict as safetensors for `rust/core/src/ranges.rs`."""
    header, blobs, offset = {}, [], 0
    for key, tensor in state.items():
        data = tensor.detach().to(torch.float32).cpu().contiguous().numpy().tobytes()
        header[key] = {"dtype": "F32", "shape": list(tensor.shape), "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    Path(path).write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--independent", action="store_true")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=3)
    a = ap.parse_args()
    device = "cuda"
    data = load(a.files)
    heads = data[0]
    held = heads["deal"] % 20 == 0
    train, val = np.flatnonzero(~held), np.flatnonzero(held)
    print(f"{len(heads)} rows, {len(val)} held out; uniform deal NLL {uniform_nll(heads, val):.4f} a row", flush=True)
    model = RangesNet(a.hidden, independent=a.independent).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(train) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)
    a.out.mkdir(parents=True, exist_ok=True)
    best, bad, log = float("inf"), 0, []
    rng = np.random.default_rng(0)
    for epoch in range(a.epochs):
        order = rng.permutation(train)
        for i in range(0, len(order) - a.batch + 1, a.batch):
            x, room, before, label, mask = batch(*data, order[i:i + a.batch], device)
            logits = model(x, room, before).masked_fill(~mask, -1e9)
            loss = F.cross_entropy(logits.reshape(-1, SPLITS), label.reshape(-1)) * SLOTS
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        v = nll(model, data, val, device)
        t = nll(model, data, train[:len(val)], device)
        log.append({"epoch": epoch, "train": t, "val": v})
        print(f"epoch {epoch}: train {t:.4f} val {v:.4f} NLL a row", flush=True)
        if v < best - 1e-4:
            best, bad = v, 0
            torch.save(model.state_dict(), a.out / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                break
    (a.out / "log.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()},
                                                 "uniform_val": uniform_nll(heads, val), "log": log}))
    model.load_state_dict(torch.load(a.out / "best.pt"))
    export(model.state_dict(), a.out / "net.safetensors")
    print(f"best val {best:.4f}")


if __name__ == "__main__":
    main()
