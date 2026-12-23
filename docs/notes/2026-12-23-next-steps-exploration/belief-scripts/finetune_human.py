"""Fine-tune a ranges net on human rows; evaluate on game-held-out human rows before and after.
finetune_human.py --init best.pt --hidden 512 --train data/h_train --eval data/h_eval --out dir [--lr 1e-4]"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, ".")
from train_cpu import Data, nll, make
from train_ranges_net import RangesNet, SPLITS, SLOTS, export
ap = argparse.ArgumentParser()
ap.add_argument("--init", required=True); ap.add_argument("--hidden", type=int, default=512)
ap.add_argument("--train", required=True); ap.add_argument("--eval", required=True)
ap.add_argument("--out", type=Path, required=True); ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--patience", type=int, default=2)
ap.add_argument("--batch", type=int, default=4096)
a = ap.parse_args()
torch.set_num_threads(4); torch.manual_seed(0)
tr, ev = Data([a.train]), Data([a.eval])
trr, evr = np.arange(tr.n[0]), np.arange(ev.n[0])
m = RangesNet(a.hidden); m.load_state_dict(torch.load(a.init))
before = nll(m, ev, evr); print(f"eval rows {len(evr)} train rows {len(trr)}; before: {before:.4f}", flush=True)
opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
a.out.mkdir(parents=True, exist_ok=True)
best, bad, rng, log = before, 0, np.random.default_rng(0), []
for ep in range(a.epochs):
    order = rng.permutation(trr)
    for i in range(0, len(order) - a.batch + 1, a.batch):
        x, room, bef, label, mask = make(*tr.rows(np.sort(order[i:i + a.batch])))
        lg = m(x, room, bef).masked_fill(~mask, -1e9)
        loss = F.cross_entropy(lg.reshape(-1, SPLITS), label.reshape(-1)) * SLOTS
        opt.zero_grad(); loss.backward(); opt.step()
    v = nll(m, ev, evr); log.append(v); print(f"epoch {ep}: eval {v:.4f}", flush=True)
    if v < best - 1e-4: best, bad = v, 0; torch.save(m.state_dict(), a.out / "best.pt")
    else:
        bad += 1
        if bad >= a.patience: break
(a.out / "log.json").write_text(json.dumps({"before": before, "best": best, "log": log}))
print(f"before {before:.4f} after {best:.4f}")
