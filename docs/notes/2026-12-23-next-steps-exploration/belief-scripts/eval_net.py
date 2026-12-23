"""NLL a row of a trained net on the first N rows of a compact data file. eval_net.py best.pt hidden prefix N"""
import sys, numpy as np, torch
sys.path.insert(0, ".")
from train_cpu import Data, nll
from train_ranges_net import RangesNet
pt, hidden, pre, n = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
m = RangesNet(hidden); m.load_state_dict(torch.load(pt)); 
d = Data([pre]); rows = np.arange(min(n, d.n[0]))
print(pt, pre, f"NLL {nll(m, d, rows):.4f} over {len(rows)} rows")
