"""CPU ranges-net training on compact files (see convert.py), same recipe as scripts/train_ranges_net.py.

  train_cpu.py --data data/part1 [--data data/gen9001 ...] --frac 0.25 --out dir [--hidden 512]

Rows of deals with deal % 20 == 0 AND deal < 1_000_000 (the original set) are the fixed held-out set;
everything else is train. --frac picks a nested subset of TRAIN DEALS by a hash of the deal id.
--rows-cap N stops after N train rows (nested subset by hash order is by deal, so cap is approximate).
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).parent))
from train_ranges_net import RangesNet, SLOTS, SPLITS, FEATURES, SPLIT, HEAD, export

torch.set_num_threads(4)

class Data:
    def __init__(self, prefixes):
        self.p = []
        for pre in prefixes:
            off = np.load(pre + ".off.npy")
            head = np.memmap(pre + ".head", HEAD, "r")
            idx = np.memmap(pre + ".idx", np.uint16, "r")
            val = np.memmap(pre + ".val", np.float32, "r")
            assert len(head) == len(off) - 1
            self.p.append((head, idx, val, off))
        self.n = [len(p[0]) for p in self.p]
        self.start = np.concatenate([[0], np.cumsum(self.n)])
        self.deal = np.concatenate([np.asarray(p[0]["deal"]) for p in self.p])
    def rows(self, rows):
        """rows: sorted-or-not global ids -> (heads, idx list, val list) gathered per part."""
        part = np.searchsorted(self.start, rows, side="right") - 1
        h = np.empty(len(rows), HEAD); xs = np.zeros((len(rows), FEATURES), np.float32)
        for k in np.unique(part):
            sel = np.flatnonzero(part == k); r = rows[sel] - self.start[k]
            head, idx, val, off = self.p[k]
            h[sel] = head[r]
            s, e = off[r], off[r + 1]; ln = e - s
            flat = np.repeat(s - np.concatenate([[0], np.cumsum(ln)[:-1]]), ln) + np.arange(ln.sum())
            xs[np.repeat(sel, ln), idx[flat].astype(np.int64)] = val[flat]
        return h, xs

def make(h, xs):
    x = torch.from_numpy(xs)
    label = torch.from_numpy(h["label"].astype(np.int64))
    room = torch.from_numpy(h["room"].astype(np.float32))
    split = torch.from_numpy(SPLIT[h["label"]].astype(np.float32))
    earlier = torch.tril(torch.ones(SLOTS, SLOTS), -1)
    before = (earlier[None, :, :, None] * split[:, None, :, :]).reshape(len(h), SLOTS, SLOTS * 3)
    bits = torch.from_numpy(np.ascontiguousarray(h["mask"]).view(np.int64))
    mask = ((bits[..., None] >> torch.arange(SPLITS)) & 1).bool()
    return x, room, before, label, mask

def nll(model, data, rows, size=4096):
    model.eval(); tot = 0.0
    with torch.no_grad():
        for i in range(0, len(rows), size):
            x, room, before, label, mask = make(*data.rows(rows[i:i + size]))
            lg = model(x, room, before).masked_fill(~mask, -1e9)
            tot += F.cross_entropy(lg.reshape(-1, SPLITS), label.reshape(-1), reduction="sum").item()
    model.train(); return tot / len(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--max-minutes", type=float, default=1e9)
    ap.add_argument("--bench", type=int, default=0, help="time N steps and exit")
    a = ap.parse_args()
    data = Data(a.data)
    d = data.deal.astype(np.uint64)
    original = d < 1_000_000
    held = original & (d % 20 == 0)
    h = ((d * np.uint64(2654435761)) % np.uint64(2 ** 32)).astype(np.float64) / 2 ** 32
    train = np.flatnonzero(~held & (h < a.frac)); val = np.flatnonzero(held)
    print(f"{len(data.deal)} rows total, {len(train)} train rows ({len(np.unique(d[train]))} deals), {len(val)} held out", flush=True)
    torch.manual_seed(0)
    model = RangesNet(a.hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(train) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=max(steps, 1), pct_start=0.05)
    a.out.mkdir(parents=True, exist_ok=True)
    best, bad, log = float("inf"), 0, []
    rng = np.random.default_rng(0); t0 = time.time(); trs = np.sort(train[:0])
    for epoch in range(a.epochs):
        order = rng.permutation(train)
        for k, i in enumerate(range(0, len(order) - a.batch + 1, a.batch)):
            x, room, before, label, mask = make(*data.rows(np.sort(order[i:i + a.batch])))
            lg = model(x, room, before).masked_fill(~mask, -1e9)
            loss = F.cross_entropy(lg.reshape(-1, SPLITS), label.reshape(-1)) * SLOTS
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if a.bench and k + 1 == a.bench:
                print(f"{a.bench} steps of {a.batch}: {time.time() - t0:.1f}s -> {a.bench * a.batch / (time.time() - t0):.0f} rows/s"); return
        sub = np.sort(train[:100000]) if len(train) >= 100000 else np.sort(train)
        # train NLL on a fixed sample of train rows (first 100k train rows by id), same size as held-out
        v = nll(model, data, val); t = nll(model, data, sub)
        log.append({"epoch": epoch, "train": t, "val": v, "min": (time.time() - t0) / 60})
        print(f"epoch {epoch}: train {t:.4f} val {v:.4f} NLL a row  ({(time.time()-t0)/60:.1f} min)", flush=True)
        if v < best - 1e-4:
            best, bad = v, 0; torch.save(model.state_dict(), a.out / "best.pt")
            best_log = log[-1]
        else:
            bad += 1
            if bad >= a.patience: break
        if (time.time() - t0) / 60 > a.max_minutes:
            print("time cap hit", flush=True); break
    (a.out / "log.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "n_train_rows": len(train),
        "best": best_log, "log": log}))
    model.load_state_dict(torch.load(a.out / "best.pt"))
    export(model.state_dict(), a.out / "net.safetensors")
    print(f"best val {best:.4f} train {best_log['train']:.4f}")

if __name__ == "__main__":
    main()
