"""Train the ranges net on more rows than fit in memory as raw features (CPU, resumable).

    train_ranges_cpu.py pack  --dict DIR/pairs.npy NAME [NAME ...] --out DIR   (NAME.head/.idx/.val from convert.py)
    train_ranges_cpu.py check --dict DIR/pairs.npy NAME --packed DIR/NAME      (bit-exact round trip)
    train_ranges_cpu.py train --dict DIR/pairs.npy --data DIR/a --data DIR/b --out RUN
    train_ranges_cpu.py score --dict DIR/pairs.npy --data DIR/a --net best.pt [--rows held|N]

Same recipe as train_ranges_net.py. A row's non-zero features are (index, value) pairs of
which only ~36,000 differ, and only ~350 legal-split masks differ, so both are stored as
u2 codes: 0.3 KB a row instead of 0.8. The dictionary only grows, so packed files stay valid.
`train` checkpoints after every epoch and continues from RUN/state.pt when it exists.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from train_ranges_net import FEATURES, HEAD, RangesNet, SLOTS, SPLIT, SPLITS, export  # noqa: E402

ROW = np.dtype([("deal", "<u4"), ("nnz", "<u2"), ("label", "u1", SLOTS),
                ("room", "u1", (SLOTS, 3)), ("mask", "<u2", SLOTS)])
CHUNK = 20_000_000


def raw(name):
    return (np.memmap(name + ".head", HEAD, "r"), np.memmap(name + ".idx", "<u2", "r"),
            np.memmap(name + ".val", "<u4", "r"))


def grow(known, found):
    """Append unseen values to a dictionary, keeping the codes already given out."""
    known = np.concatenate([known, np.setdiff1d(found, known)])
    assert len(known) <= 65536, f"{len(known)} entries do not fit a u2 code"
    return known


def encode(known, values):
    order = np.argsort(known)
    code = order[np.searchsorted(known, values, sorter=order)]
    assert (known[code] == values).all()
    return code.astype("<u2")


def pack(names, dictionary, out):
    out.mkdir(parents=True, exist_ok=True)
    pairs, masks = np.zeros(0, "u8"), np.zeros(0, "u8")
    if dictionary.exists():
        d = np.load(dictionary, allow_pickle=False)
        pairs, masks = d["pairs"], d["masks"]
    for name in names:
        t = time.time()
        head, idx, val = raw(name)
        base = out / Path(name).name
        with open(f"{base}.code", "wb") as f:
            for i in range(0, len(idx), CHUNK):
                p = (idx[i:i + CHUNK].astype("u8") << np.uint64(32)) | val[i:i + CHUNK]
                pairs = grow(pairs, np.unique(p))
                f.write(encode(pairs, p).tobytes())
        rows = np.empty(len(head), ROW)
        for k in ("deal", "nnz", "label", "room"):
            rows[k] = head[k]
        mask = np.asarray(head["mask"])
        masks = grow(masks, np.unique(mask))
        rows["mask"] = encode(masks, mask.ravel()).reshape(mask.shape)
        rows.tofile(f"{base}.rows")
        assert int(rows["nnz"].sum(dtype=np.int64)) == len(idx)
        tmp = dictionary.with_name("tmp.npz")
        np.savez(tmp, pairs=pairs, masks=masks)
        os.replace(tmp, dictionary)
        print(f"{name}: {len(rows)} rows, {len(pairs)} pairs, {len(masks)} masks, {time.time() - t:.0f}s", flush=True)


def check(name, packed, dictionary):
    d = np.load(dictionary)
    head, idx, val = raw(name)
    rows, code = np.fromfile(packed + ".rows", ROW), np.memmap(packed + ".code", "<u2", "r")
    assert len(rows) == len(head) and len(code) == len(idx)
    for k in ("deal", "nnz", "label", "room"):
        assert (rows[k] == head[k]).all(), k
    assert (d["masks"][rows["mask"]] == head["mask"]).all()
    for i in range(0, len(idx), CHUNK):
        p = d["pairs"][code[i:i + CHUNK]]
        assert ((p >> np.uint64(32)) == idx[i:i + CHUNK]).all() and ((p & np.uint64(0xFFFFFFFF)) == val[i:i + CHUNK]).all()
    print(f"{name}: {len(rows)} rows and {len(idx)} features identical after packing")


class Data:
    """All packed parts in memory (~0.3 KB a row)."""

    def __init__(self, names, dictionary):
        d = np.load(dictionary)
        self.index = (d["pairs"] >> np.uint64(32)).astype(np.int64)
        self.value = (d["pairs"] & np.uint64(0xFFFFFFFF)).astype("<u4").view("<f4")
        self.masks = d["masks"].view(np.int64)
        n = [os.path.getsize(f"{p}.rows") // ROW.itemsize for p in names]
        m = [os.path.getsize(f"{p}.code") // 2 for p in names]
        self.row, self.code = np.empty(sum(n), ROW), np.empty(sum(m), "<u2")
        for k, p in enumerate(names):
            with open(f"{p}.rows", "rb") as f:
                f.readinto(self.row[sum(n[:k]):sum(n[:k + 1])])
            with open(f"{p}.code", "rb") as f:
                f.readinto(self.code[sum(m[:k]):sum(m[:k + 1])])
        self.start = np.concatenate([[0], np.cumsum(self.row["nnz"], dtype=np.int64)])
        assert self.start[-1] == len(self.code)

    def batch(self, rows):
        h = self.row[rows]
        lens = h["nnz"].astype(np.int64)
        first = np.repeat(self.start[rows] - (np.cumsum(lens) - lens), lens)
        code = self.code[first + np.arange(len(first))]
        x = np.zeros((len(rows), FEATURES), np.float32)
        x[np.repeat(np.arange(len(rows)), lens), self.index[code]] = self.value[code]
        split = torch.from_numpy(SPLIT[h["label"]].astype(np.float32))
        earlier = torch.tril(torch.ones(SLOTS, SLOTS), -1)
        before = (earlier[None, :, :, None] * split[:, None, :, :]).reshape(len(h), SLOTS, SLOTS * 3)
        mask = ((torch.from_numpy(self.masks[h["mask"]])[..., None] >> torch.arange(SPLITS)) & 1).bool()
        return (torch.from_numpy(x), torch.from_numpy(h["room"].astype(np.float32)), before,
                torch.from_numpy(h["label"].astype(np.int64)), mask)


def loss_sum(model, batch):
    x, room, before, label, mask = batch
    logits = model(x, room, before).masked_fill(~mask, -1e9)
    return F.cross_entropy(logits.reshape(-1, SPLITS), label.reshape(-1), reduction="sum")


def nll(model, data, rows, size=4096):
    model.eval()
    with torch.no_grad():
        total = sum(loss_sum(model, data.batch(rows[i:i + size])).item() for i in range(0, len(rows), size))
    model.train()
    return total / len(rows)


def held_out(deal):
    """The held-out rows of every earlier run: one deal in 20 of the original 250,000."""
    return (deal < 1_000_000) & (deal % 20 == 0)


def train(a):
    data = Data(a.data, a.dict)
    deal = data.row["deal"]
    held = held_out(deal)
    rows, val = np.flatnonzero(~held), np.flatnonzero(held)
    print(f"{len(deal)} rows, {len(rows)} train ({len(np.unique(deal[rows]))} deals), {len(val)} held out", flush=True)
    torch.manual_seed(0)
    model = RangesNet(a.hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, a.lr, total_steps=a.epochs * (len(rows) // a.batch), pct_start=0.05)
    rng = np.random.default_rng(0)
    a.out.mkdir(parents=True, exist_ok=True)
    state, log, best, bad = a.out / "state.pt", [], float("inf"), 0
    if state.exists() and not a.bench:
        s = torch.load(state, weights_only=False)
        assert s["n"] == len(rows), "state.pt belongs to other data"
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        rng.bit_generator.state = s["rng"]
        log, best, bad = s["log"], s["best"], s["bad"]
        print(f"continuing after epoch {len(log) - 1}", flush=True)
    for epoch in range(len(log), a.epochs):
        if bad >= a.patience:
            break
        t = time.time()
        order = rng.permutation(rows)
        for k, i in enumerate(range(0, len(order) - a.batch + 1, a.batch)):
            loss = loss_sum(model, data.batch(np.sort(order[i:i + a.batch]))) / a.batch
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if k + 1 == a.bench:
                print(f"{a.bench * a.batch / (time.time() - t):.0f} rows/s")
                return
        e = {"epoch": epoch, "train": nll(model, data, rows[:100_000]), "val": nll(model, data, val),
             "min": (time.time() - t) / 60}
        log.append(e)
        print(f"epoch {epoch}: train {e['train']:.4f} val {e['val']:.4f} NLL a row ({e['min']:.1f} min)", flush=True)
        if e["val"] < best - 1e-4:
            best, bad = e["val"], 0
            torch.save(model.state_dict(), a.out / "best.pt")
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "rng": rng.bit_generator.state, "log": log, "best": best, "bad": bad, "n": len(rows)},
                   a.out / "state.tmp")
        os.replace(a.out / "state.tmp", state)
        (a.out / "log.json").write_text(json.dumps(log))
    model.load_state_dict(torch.load(a.out / "best.pt"))
    export(model.state_dict(), a.out / "net.safetensors")
    print(f"done: best val {best:.4f}")


def score(a):
    model = RangesNet(a.hidden)
    model.load_state_dict(torch.load(a.net))
    data = Data(a.data, a.dict)
    rows = np.flatnonzero(held_out(data.row["deal"])) if a.rows == "held" else np.arange(min(int(a.rows), len(data.row)))
    print(f"{a.net} on {','.join(a.data)}: NLL {nll(model, data, rows):.4f} over {len(rows)} rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pack", "check", "train", "score"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--dict", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--packed")
    ap.add_argument("--data", action="append")
    ap.add_argument("--net")
    ap.add_argument("--rows", default="held")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--bench", type=int, default=0, help="time N steps and stop")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.mode == "pack":
        pack(a.names, a.dict, a.out)
    elif a.mode == "check":
        check(a.names[0], a.packed, a.dict)
    elif a.mode == "train":
        train(a)
    else:
        score(a)


if __name__ == "__main__":
    main()
