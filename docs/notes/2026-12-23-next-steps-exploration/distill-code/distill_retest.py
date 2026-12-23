r"""Distillation retest with ranges-net labels (exploration 2026-12-17, throwaway).

Reads the rows `rust/src/bin/labels.rs` writes.

  python distill_retest.py parity --labels L... --export-dir E
  python distill_retest.py gate   --labels L...
  python distill_retest.py train  --labels L... --export-dir E --out-dir O --lr --kl
  python distill_retest.py score  --labels L... --export-dir E --fits-dir F
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

FEATURES, ACTIONS, CANDS = 965, 1809, 3
SELECT, SEALED = 0, 5  # deal % 10


def read(paths, worlds=32):
    rows = {k: [] for k in ("deal", "seat", "ncards", "ncand", "played", "cand", "values", "real")}
    f_ptr, f_idx, f_val, l_ptr, l_idx = [0], [], [], [0], []
    for p in paths:
        b = Path(p).read_bytes()
        at = 0
        while at < len(b):
            deal, seat, ncards, ncand, nf, nl, played = np.frombuffer(b, "<u4", 1, at)[0], b[at + 4], b[at + 5], b[at + 6], \
                int(np.frombuffer(b, "<u2", 1, at + 7)[0]), int(np.frombuffer(b, "<u2", 1, at + 9)[0]), \
                float(np.frombuffer(b, "<f4", 1, at + 11)[0])
            at += 15
            cand = np.frombuffer(b, "<u2", 3, at).astype(np.int64)
            at += 6
            values = np.frombuffer(b, "<f4", 3 * worlds, at).reshape(3, worlds)
            at += 12 * worlds
            real = np.frombuffer(b, "<f4", 3, at)
            at += 12
            fv = np.frombuffer(b, np.dtype([("i", "<u2"), ("v", "<f4")]), nf, at)
            at += 6 * nf
            lg = np.frombuffer(b, "<u2", nl, at)
            at += 2 * nl
            for k, x in (("deal", deal), ("seat", seat), ("ncards", ncards), ("ncand", ncand), ("played", played),
                         ("cand", np.where(cand == 0xFFFF, -1, cand)), ("values", values), ("real", real)):
                rows[k].append(x)
            f_idx.append(fv["i"].astype(np.int32)); f_val.append(fv["v"].copy()); f_ptr.append(f_ptr[-1] + nf)
            l_idx.append(lg.astype(np.int32)); l_ptr.append(l_ptr[-1] + nl)
    d = {k: np.asarray(v) for k, v in rows.items()}
    d["deal"] = d["deal"].astype(np.int64)
    d["f_ptr"], d["f_idx"], d["f_val"] = np.asarray(f_ptr), np.concatenate(f_idx), np.concatenate(f_val)
    d["l_ptr"], d["l_idx"] = np.asarray(l_ptr), np.concatenate(l_idx)
    return d


def dense(d, idx):
    """Features (n, 965) float32 and legal mask (n, 1809) bool for rows idx."""
    n = len(idx)
    x = np.zeros((n, FEATURES), np.float32)
    m = np.zeros((n, ACTIONS), bool)
    for j, r in enumerate(idx):
        a, b = d["f_ptr"][r], d["f_ptr"][r + 1]
        x[j, d["f_idx"][a:b]] = d["f_val"][a:b]
        a, b = d["l_ptr"][r], d["l_ptr"][r + 1]
        m[j, d["l_idx"][a:b]] = True
    return x, m


def clustered(x, deal):
    """Mean and deal-clustered 95% half-width."""
    x = np.asarray(x, float)
    if len(x) == 0:
        return float("nan"), float("nan")
    _, inv = np.unique(deal, return_inverse=True)
    se = np.sqrt((np.bincount(inv, x - x.mean()) ** 2).sum()) / len(x)
    return float(x.mean()), float(1.96 * se)


def ci(x, deal):
    m, h = clustered(x, deal)
    return [round(m, 3), round(m - h, 3), round(m + h, 3)]


def served_override(values, min_lead=10.0, min_t=2.5):
    """Index of the candidate the served rule picks (lead >= 10, paired t >= 2.5, best mean)."""
    n = values.shape[2]
    diff = values - values[:, :1]  # (N, 3, W)
    mean = diff.mean(2)
    sd = diff.std(2, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(sd > 0, mean / (sd / np.sqrt(n)), np.where(mean > 0, np.inf, 0))
    ok = (mean >= min_lead) & (t >= min_t) & ~np.isnan(mean)
    ok[:, 0] = False
    score = np.where(ok, mean, -np.inf)
    pick = score.argmax(1)
    return np.where(ok.any(1), pick, 0)


def cmd_gate(a):
    d = read(a.labels)
    v, real, deal = d["values"], d["real"], d["deal"]
    n = len(deal)
    pick = served_override(v)
    ov = pick != 0
    rows = np.arange(n)
    g_real = real[rows, pick] - real[:, 0]
    g_imag = np.nanmean(v[rows, pick] - v[:, 0], axis=1)
    mean = np.where(np.isnan(v[:, :, 0]), -np.inf, v.mean(2))
    am = mean.argmax(1)
    out = {
        "decisions": int(n), "deals": int(len(np.unique(deal))),
        "real_equals_played_rate": float((real[:, 0] == d["played"]).mean()),
        "served_rule": {"override_rate": float(ov.mean()), "overrides": int(ov.sum()),
                         "real_gain_per_override": ci(g_real[ov], deal[ov]),
                         "imagined_gain_per_override_same_deals": ci(g_imag[ov], deal[ov]),
                         "real_gain_per_decision": ci(g_real, deal)},
        "argmax_of_mean": {"override_rate": float((am != 0).mean()),
                           "real_gain_per_override": ci((real[rows, am] - real[:, 0])[am != 0], deal[am != 0])},
        "alternatives_real_minus_policy": ci(np.nan_to_num(real[:, 1] - real[:, 0]), deal),
    }
    # Fresh check of the imagined price on held-out deals: pick with 16, price on the other 16.
    pick16 = served_override(v[:, :, :16])
    o16 = pick16 != 0
    out["served_rule_16_fresh"] = {
        "override_rate": float(o16.mean()),
        "fresh_imagined_gain_per_override": ci((v[rows, pick16, 16:] - v[:, 0, 16:]).mean(1)[o16], deal[o16]),
        "real_gain_per_override": ci((real[rows, pick16] - real[:, 0])[o16], deal[o16]),
    }
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


def load_net(path, device="cpu"):
    import torch
    stamps = {"featurizer_version": b"", "action_space_version": b"", "use_legal_mask": b""}
    net = torch.jit.load(str(path), map_location=device, _extra_files=stamps)
    net.eval()
    return net, stamps


def logits_of(net, x, m, decile=9):
    import torch
    xt = torch.from_numpy(x)
    mt = torch.from_numpy(m)
    skill = torch.full((len(x),), decile, dtype=torch.long)
    lg = net(xt, skill, mt.float())["play"]
    return lg.masked_fill(~mt, float("-inf"))


def cmd_parity(a):
    import torch
    torch.set_num_threads(4)
    d = read(a.labels)
    net, stamps = load_net(Path(a.export_dir) / "policy.pt")
    print({k: v.decode() for k, v in stamps.items()})
    idx = np.arange(min(len(d["deal"]), a.rows))
    agree = []
    with torch.no_grad():
        for i in range(0, len(idx), 512):
            x, m = dense(d, idx[i:i + 512])
            lg = logits_of(net, x, m)
            agree.append((lg.argmax(1).numpy() == d["cand"][idx[i:i + 512], 0]))
            c = torch.from_numpy(d["cand"][idx[i:i + 512]])
            g = lg.gather(1, c.clamp(min=0)).masked_fill(c < 0, float("-inf"))
            agree[-1] = np.stack([agree[-1], g.argmax(1).numpy() == 0], 1)
    agree = np.concatenate(agree)
    out = {"rows": len(idx), "top_equals_cand0": float(agree[:, 0].mean()),
           "cand0_best_scored": float(agree[:, 1].mean()),
           "candidate_counts": np.bincount(d["ncand"]).tolist(),
           "real_equals_played": float((d["real"][:, 0] == d["played"]).mean())}
    print(json.dumps(out))
    if a.out:
        Path(a.out).write_text(json.dumps(out))


def evaluate(net, anchor, d, idx, adv, radv, torch):
    picks, tops, kls = [], [], []
    with torch.no_grad():
        for i in range(0, len(idx), 2048):
            j = idx[i:i + 2048]
            x, m = dense(d, j)
            new = logits_of(net, x, m)
            old = logits_of(anchor, x, m)
            c = torch.from_numpy(d["cand"][j])
            g = new.gather(1, c.clamp(min=0)).masked_fill(c < 0, float("-inf"))
            picks.append(g.argmax(1).numpy())
            top = new.argmax(1).numpy()
            tops.append(np.stack([top != d["cand"][j, 0], (top[:, None] != d["cand"][j]).all(1)], 1))
            lo, ln = old.log_softmax(1), new.log_softmax(1)
            kls.append((lo.exp() * (lo - ln).nan_to_num(0.0, 0.0, 0.0)).sum(1).numpy())
    pick = np.concatenate(picks)
    top = np.concatenate(tops)
    rows = np.arange(len(idx))
    deal = d["deal"][idx]
    gi = adv[idx][rows, pick] * 100
    gr = radv[idx][rows, pick]
    fl = pick != 0
    return {"imagined_gain": ci(gi, deal), "real_gain": ci(gr, deal),
            "flip_rate": float(fl.mean()),
            "real_gain_per_flip": ci(gr[fl], deal[fl]) if fl.any() else None,
            "imagined_gain_per_flip": ci(gi[fl], deal[fl]) if fl.any() else None,
            "top_move_changed": float(top[:, 0].mean()), "top_move_unscored": float(top[:, 1].mean()),
            "kl": float(np.concatenate(kls).mean())}, pick


def advantages(d):
    v = d["values"]
    pad = np.isnan(v[:, :, 0])
    q = np.where(pad, np.nan, np.nan_to_num(v).mean(2) / 100.0).astype(np.float32)
    adv = np.where(~pad, np.nan_to_num(q) - q[:, :1], 0.0).astype(np.float32)
    radv = np.where(~pad, np.nan_to_num(d["real"]) - d["real"][:, :1], 0.0)
    return adv, radv


def cmd_train(a):
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(0)
    d = read(a.labels)
    adv, radv = advantages(d)
    digit = d["deal"] % 10
    train_idx = np.flatnonzero((digit != SELECT) & (digit != SEALED))
    sel_idx = np.flatnonzero(digit == SELECT)
    print(f"{len(d['deal']):,} decisions | train {len(train_idx):,} select {len(sel_idx):,}", flush=True)
    export = Path(a.export_dir)
    model, stamps = load_net(export / "policy.pt")
    anchor, _ = load_net(export / "policy.pt")
    for p in anchor.parameters():
        p.requires_grad_(False)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    steps = max(1, len(train_idx) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps, pct_start=0.1)
    rng = np.random.default_rng(0)
    history = []
    for epoch in range(a.epochs):
        perm = rng.permutation(train_idx)
        t0 = time.monotonic()
        for s in range(steps):
            j = np.sort(perm[s * a.batch:(s + 1) * a.batch])
            x, m = dense(d, j)
            new = logits_of(model, x, m)
            with torch.no_grad():
                old = logits_of(anchor, x, m)
            c = torch.from_numpy(d["cand"][j])
            g = new.gather(1, c.clamp(min=0)).masked_fill(c < 0, float("-inf"))
            p_c = g.softmax(1)
            gain = (p_c * torch.from_numpy(adv[j]).clamp(-a.clip, a.clip)).sum(1).mean()
            lo, ln = old.log_softmax(1), new.log_softmax(1)
            kl = (lo.exp() * (lo - ln).nan_to_num(0.0, 0.0, 0.0)).sum(1).mean()
            loss = -gain + a.kl * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        ev, _ = evaluate(model, anchor, d, sel_idx, adv, radv, torch)
        ev["epoch"] = epoch + 1
        ev["secs"] = round(time.monotonic() - t0)
        history.append(ev)
        print(json.dumps(ev), flush=True)
        ep = out_dir / f"epoch_{epoch + 1}"
        ep.mkdir(exist_ok=True)
        torch.jit.save(model, str(ep / "policy.pt"), _extra_files=dict(stamps))
    (out_dir / "report.json").write_text(json.dumps({"args": vars(a), "history": history}, indent=1))


def cmd_score(a):
    """Score one fit (--fit DIR/epoch_K) on the sealed deals, once."""
    import torch
    torch.set_num_threads(4)
    d = read(a.labels)
    adv, radv = advantages(d)
    idx = np.flatnonzero(d["deal"] % 10 == SEALED)
    anchor, _ = load_net(Path(a.export_dir) / "policy.pt")
    out = {"fit": a.fit, "sealed_decisions": int(len(idx)), "sealed_deals": int(len(np.unique(d["deal"][idx])))}
    net, _ = load_net(Path(a.fit) / "policy.pt")
    ev, _ = evaluate(net, anchor, d, idx, adv, radv, torch)
    out.update(ev)
    pick = served_override(d["values"][idx])
    rows = np.arange(len(idx))
    out["search32_served_rule_real_gain_per_decision"] = ci(radv[idx][rows, pick], d["deal"][idx])
    out["search32_served_rule_imagined_gain_per_decision"] = ci(adv[idx][rows, pick] * 100, d["deal"][idx])
    print(json.dumps(out, indent=1))
    Path(a.out).write_text(json.dumps(out, indent=1))


def cmd_select(a):
    """The pre-registered choice (RESULTS.md): best select-half real-hand gain per
    Decision; if its own interval holds 0, best imagined gain instead. Runner-up: same lr,
    the smallest grid KL at least 3x the chosen one, best epoch by the same criterion."""
    fits = []
    for rep in sorted(Path(a.fits_dir).glob("*/report.json")):
        r = json.loads(rep.read_text())
        for ev in r["history"]:
            fits.append({"dir": str(rep.parent / f"epoch_{ev['epoch']}"), "lr": r["args"]["lr"],
                         "kl": r["args"]["kl"], "epoch": ev["epoch"], "real": ev["real_gain"],
                         "imagined": ev["imagined_gain"], "flip_rate": ev["flip_rate"]})
    best = max(fits, key=lambda f: f["real"][0])
    crit = "real"
    if best["real"][1] <= 0:
        crit = "imagined"
        best = max(fits, key=lambda f: f["imagined"][0])
    need = 3 * best["kl"] - 1e-12
    kls = sorted({f["kl"] for f in fits if f["lr"] == best["lr"] and f["kl"] >= need})
    runner = None
    if kls:
        pool = [f for f in fits if f["lr"] == best["lr"] and f["kl"] == kls[0]]
        runner = max(pool, key=lambda f: f[crit][0])
    out = {"criterion": crit, "chosen": best, "runner_up": runner,
           "runner_up_needs_kl": None if runner else 3 * best["kl"], "entries": len(fits)}
    print(json.dumps(out, indent=1))
    Path(a.out).write_text(json.dumps(out, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--labels", nargs="+")
    ap.add_argument("--fits-dir")
    ap.add_argument("--export-dir")
    ap.add_argument("--out-dir")
    ap.add_argument("--out")
    ap.add_argument("--fit")
    ap.add_argument("--rows", type=int, default=5000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--kl", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--clip", type=float, default=3.0)
    a = ap.parse_args(argv)
    {"gate": cmd_gate, "parity": cmd_parity, "train": cmd_train, "score": cmd_score,
     "select": cmd_select}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
