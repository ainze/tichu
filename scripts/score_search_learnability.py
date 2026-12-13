r"""Pick the best fine-tune on the select deals, score it once on the sealed deals.

Reads the fits that `train_search_distill --test-digit 5` wrote below --fits-dir,
takes the epoch with the highest select-half gain, and reports on the sealed deals:
`G_net` (points per Decision over the policy's own move, on the 32-world means) and
`G_search` (a 16-world search's gain on the worlds that did not pick the move), both
with a deal-clustered 95% CI, and the pre-registered decision
(docs/notes/2026-12-12-search-learnability-preregistration.md).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
for p in (_ROOT, _ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def clustered(x, deal):
    """Mean and deal-clustered 95% half-width."""
    _, inv = np.unique(deal, return_inverse=True)
    se = np.sqrt((np.bincount(inv, x - x.mean()) ** 2).sum()) / len(x)
    return float(x.mean()), float(1.96 * se)


def net_choice(policy, data, idx, n_actions, device, skill_decile=9):
    """(candidate the net ranks highest, whether its overall top move is a candidate)."""
    import torch

    net = torch.jit.load(str(policy), map_location=device).eval()
    picks, scored = [], []
    with torch.no_grad():
        for i in range(0, len(idx), 8192):
            j = idx[i:i + 8192]
            x = torch.from_numpy(data["features"][j].astype(np.float32)).to(device)
            m = torch.from_numpy(np.unpackbits(data["mask"][j], axis=1)[:, :n_actions]).to(device)
            skill = torch.full((len(j),), skill_decile, dtype=torch.long, device=device)
            c = torch.from_numpy(data["cand"][j].astype(np.int64)).to(device)
            logits = net(x, skill, m.float())["play"].masked_fill(~m.bool(), float("-inf"))
            g = logits.gather(1, c.clamp(min=0)).masked_fill(c < 0, float("-inf"))
            picks.append(g.argmax(1).cpu().numpy())
            scored.append((logits.argmax(1)[:, None] == c).any(1).cpu().numpy())
    return np.concatenate(picks), np.concatenate(scored)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shards", required=True)
    ap.add_argument("--export-dir", required=True)
    ap.add_argument("--fits-dir", required=True)
    ap.add_argument("--test-digit", type=int, default=5)
    args = ap.parse_args(argv)

    import torch

    from tichu_training.search.search_labels import stability

    device = "cuda" if torch.cuda.is_available() else "cpu"
    files = sorted(f for f in Path(args.shards).glob("shard_*.npz") if ".tmp" not in f.name)
    cols = {k: [] for k in ("features", "mask", "cand", "values", "deal")}
    for f in files:
        d = np.load(f)
        keep = d["deal"] % 10 == args.test_digit
        for k in cols:
            cols[k].append(d[k][keep])
    data = {k: np.concatenate(v) for k, v in cols.items()}
    deal, idx = data["deal"], np.arange(len(data["deal"]))

    fits = []
    for report in sorted(Path(args.fits_dir).glob("*/report.json")):
        for ev in json.loads(report.read_text())["history"]:
            fits.append((ev["gain_pts_per_decision"], ev["gain_se"], report.parent.name, ev["epoch"]))
    select_gain, select_se, name, epoch = max(fits)
    n_actions = None
    net = torch.jit.load(str(Path(args.export_dir) / "policy.pt"), map_location=device)
    for w in range(data["mask"].shape[1] * 8, data["mask"].shape[1] * 8 - 8, -1):
        try:
            net(torch.zeros(1, data["features"].shape[1], device=device),
                torch.full((1,), 9, device=device), torch.ones(1, w, device=device))
            n_actions = w
            break
        except Exception:  # noqa: BLE001 - width probe
            continue

    base, _ = net_choice(Path(args.export_dir) / "policy.pt", data, idx, n_actions, device)
    picks, scored = net_choice(Path(args.fits_dir) / name / f"epoch_{epoch}" / "policy.pt",
                               data, idx, n_actions, device)
    adv = np.nan_to_num(data["values"] - data["values"][:, :1]).mean(axis=2)
    gain = adv[idx, picks]
    g_net, hw_net = clustered(gain, deal)
    g_search, hw_search = clustered(stability(data["values"], 16)["per_decision"], deal)
    if g_net - hw_net <= 0:
        verdict = "CI reaches 0: do not distill from this signal; serve search directly"
    elif g_net >= 0.3 * g_search:
        verdict = "at least 30% of G_search: build distillation"
    else:
        verdict = "weak: compare label cost with serving search directly"
    out = {
        "chosen": f"{name}/epoch_{epoch}", "fits_tried": len(fits),
        "select_gain": select_gain, "select_se": select_se,
        "test_decisions": len(idx), "test_deals": len(np.unique(deal)),
        "anchor_disagrees_with_policy_move": float((base != 0).mean()),
        "g_net": g_net, "g_net_ci": [g_net - hw_net, g_net + hw_net],
        "g_search": g_search, "g_search_ci": [g_search - hw_search, g_search + hw_search],
        "share": g_net / g_search, "flip_rate": float((picks != 0).mean()),
        "gain_per_flip": float(gain[picks != 0].mean()) if (picks != 0).any() else None,
        "top_move_unscored": float((~scored).mean()), "verdict": verdict,
    }
    (Path(args.fits_dir) / "test_score.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
