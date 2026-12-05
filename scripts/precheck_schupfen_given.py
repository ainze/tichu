r"""Issue #102 / ADR-0046 point 4 pre-check: does telling the net which three
cards the acting seat GAVE in the Schupfen improve move prediction or Tichu-call
prediction — i.e. does `schupfen_given[3][56]` earn 168 dims in featurizer v8?

The net cannot infer these cards: `own_hand` is the post-exchange hand, and
`played_by` only reveals a given card once its receiver plays it.

Method mirrors `precheck_rich_history.py` / `precheck_trick_stakes.py`:
  * Slice: decile-9 seats. PLAY rows are non-forced Play Decisions (|legal| > 1),
    scored as masked multiclass over the Action Space. CALL rows are the Tichu
    call at the seat's first non-Pass Play (ADR-0018), own-bit masked, scored as
    binary cross-entropy.
  * Base features: the v8 Feature Vector (797), rounds replayed from the real
    round-start game score, exactly as the v8 corpus will be.
  * Split: by GAME, three-way; val drives early stopping.
  * Arms:
      base            797
      +given          797 + 168
      +given_PLACEBO  797 + 168, the given block row-shuffled (same width, same
                      marginals, no row-wise information)
      +given_partner  797 + 56 (the to_partner plane only — attribution)
  * Slice reported separately: rows where the seat gave its PARTNER a Dragon,
    Phoenix, Dog, Mahjong or an Ace — where any lift should concentrate.

Pre-registered bar (same as the rich-history pre-check): `+given` must clear
+1% relative NLL on non-forced play rows AND beat the placebo by a clear margin
in every seed. The call-row result is reported and can add to a greenlight but
cannot rescue a play-row null on its own unless it clears the same bar.

  $env:PYTHONPATH = "<worktree>\src"
  python scripts/precheck_schupfen_given.py `
      --archive C:\workbench\tichu\data\archive.zst `
      --ratings C:\workbench\tichu\data\ratings_full.parquet `
      --limit-games 20000 --workers 10 `
      --cache <dir>\precheck_schupfen_given.npz --out precheck_schupfen_given.json
  python scripts/precheck_schupfen_given.py --smoke
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass

import numpy as np

log = logging.getLogger("precheck_schupfen_given")

GIVEN_DIM = 3 * 56
PARTNER_PLANE = slice(56, 112)  # [to_next, to_partner, to_previous]


@dataclass
class Collected:
    # Play rows (non-forced).
    X: np.ndarray        # (N, 797)  v8 Feature Vector
    G: np.ndarray        # (N, 168)  schupfen_given block
    mask: np.ndarray     # (N, A/8)  bit-packed legal mask
    y: np.ndarray        # (N,)      Action-Space index the human played
    games: np.ndarray    # (N,)      game ordinal, for the by-game split
    power: np.ndarray    # (N,)      gave partner a special card or an Ace
    # Tichu-call rows.
    cX: np.ndarray
    cG: np.ndarray
    cy: np.ndarray
    cgames: np.ndarray
    cpower: np.ndarray
    n_actions: int


_FIELDS = ("X", "G", "mask", "y", "games", "power", "cX", "cG", "cy", "cgames", "cpower")


def save_cache(path: str, d: Collected) -> None:
    np.savez_compressed(
        path, n_actions=np.array([d.n_actions]), **{f: getattr(d, f) for f in _FIELDS},
    )


def load_cache(path: str) -> Collected:
    with np.load(path) as z:
        return Collected(n_actions=int(z["n_actions"][0]), **{f: z[f] for f in _FIELDS})


# --------------------------------------------------------------------------- #
# Collection (parallel: one engine replay per game is the cost).
# --------------------------------------------------------------------------- #

_SKILL: dict[str, int] = {}
_DECILE = 9


def _init_worker(ratings: str | None, decile: int) -> None:
    global _SKILL, _DECILE
    _SKILL = _load_skill_lookup(ratings)
    _DECILE = decile


def _given_block(private) -> tuple[np.ndarray, bool]:
    from tichu_engine.cards import Card, SpecialCard
    from tichu_training.card_slots import card_slot

    block = np.zeros(GIVEN_DIM, dtype=np.float32)
    for direction, card in enumerate(private.schupfen_given):
        if card is not None:
            block[direction * 56 + card_slot(card)] = 1.0
    to_partner = private.schupfen_given[1]
    power = isinstance(to_partner, SpecialCard) or (
        isinstance(to_partner, Card) and to_partner.rank == 14
    )
    return block, bool(power)


def _collect_batch(batch: list[tuple[int, str, str]]) -> dict:
    """Replay a batch of games; return decile rows. Games with no seat in the
    decile are skipped before the replay."""
    from tichu_training.action_space import legal_mask, play_intent_index
    from tichu_training.bsw.parser import parse_tch
    from tichu_training.bsw.replay import replay_game
    from tichu_training.featurizer import featurize, mask_self_tichu_call

    out = {k: [] for k in _FIELDS}
    n_actions = 0
    used = 0
    incomplete_given = 0
    for ordinal, stem, text in batch:
        try:
            game = parse_tch(text, game_id=stem)
        except Exception:  # noqa: BLE001
            continue
        if not game.rounds:
            continue
        if not any(_SKILL.get(h, -1) == _DECILE for h in game.rounds[0].handles):
            continue
        used += 1
        try:
            replays = list(replay_game(game))
        except Exception:  # noqa: BLE001
            continue
        for parsed_round, _start, replay in replays:
            if replay.final_state is None:
                continue
            callers = parsed_round.tichu_callers
            first_play_seen: set[int] = set()
            for (parsed_action, concrete), pre_state, cached in zip(
                replay.decisions, replay.pre_decision_states, replay.legal_actions_at,
            ):
                if pre_state is None or parsed_action.kind not in ("play", "pass"):
                    continue
                player = parsed_action.player
                if not 0 <= player < 4:
                    continue
                if _SKILL.get(parsed_round.handles[player], -1) != _DECILE:
                    continue
                private = pre_state.private_view(player)

                # Tichu-call row: the seat's first non-Pass Play (ADR-0018).
                if parsed_action.kind == "play" and player not in first_play_seen:
                    first_play_seen.add(player)
                    block, power = _given_block(private)
                    feats = featurize(private)
                    mask_self_tichu_call(feats)
                    out["cX"].append(feats)
                    out["cG"].append(block)
                    out["cy"].append(int(player in callers))
                    out["cgames"].append(ordinal)
                    out["cpower"].append(power)

                # Play row: non-forced only.
                try:
                    target = play_intent_index(concrete)
                    m = legal_mask("play", pre_state, player, cached_actions=cached)
                except Exception:  # noqa: BLE001
                    continue
                if int(m.sum()) <= 1 or not m[target]:
                    continue
                block, power = _given_block(private)
                if block.sum() != 3:
                    incomplete_given += 1
                n_actions = len(m)
                out["X"].append(featurize(private))
                out["G"].append(block)
                out["mask"].append(np.packbits(np.asarray(m, dtype=bool)))
                out["y"].append(target)
                out["games"].append(ordinal)
                out["power"].append(power)
    return {"rows": out, "n_actions": n_actions, "used": used,
            "incomplete_given": incomplete_given}


def collect_rows(archive: str, ratings: str | None, decile: int,
                 limit_games: int, workers: int, max_scan: int | None) -> Collected:
    from tichu_training.bsw.archive import iter_archive

    acc = {k: [] for k in _FIELDS}
    n_actions = 0
    used = 0
    incomplete = 0
    scanned = 0
    batch: list[tuple[int, str, str]] = []
    pending = set()

    def drain(done):
        nonlocal n_actions, used, incomplete
        for fut in done:
            res = fut.result()
            for k in _FIELDS:
                acc[k].extend(res["rows"][k])
            n_actions = max(n_actions, res["n_actions"])
            used += res["used"]
            incomplete += res["incomplete_given"]

    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker, initargs=(ratings, decile),
    ) as pool:
        for stem, text in iter_archive(archive, game_ids=None):
            scanned += 1
            batch.append((scanned, stem, text))
            if len(batch) >= 64:
                pending.add(pool.submit(_collect_batch, batch))
                batch = []
                if len(pending) >= workers * 3:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    drain(done)
                    if scanned % 6400 < 64:
                        log.info("scanned %d games, used %d, play rows %d, call rows %d",
                                 scanned, used, len(acc["y"]), len(acc["cy"]))
            if used >= limit_games or (max_scan and scanned >= max_scan):
                break
        if batch:
            pending.add(pool.submit(_collect_batch, batch))
        drain(pending)

    if not acc["y"]:
        raise SystemExit(f"no decile-{decile} rows collected")
    log.info("scanned %d games, used %d; play rows %d (given block incomplete on %d); "
             "call rows %d", scanned, used, len(acc["y"]), incomplete, len(acc["cy"]))
    return Collected(
        X=np.asarray(acc["X"], dtype=np.float32),
        G=np.asarray(acc["G"], dtype=np.float32),
        mask=np.asarray(acc["mask"], dtype=np.uint8),
        y=np.asarray(acc["y"], dtype=np.int64),
        games=np.asarray(acc["games"], dtype=np.int64),
        power=np.asarray(acc["power"], dtype=bool),
        cX=np.asarray(acc["cX"], dtype=np.float32),
        cG=np.asarray(acc["cG"], dtype=np.float32),
        cy=np.asarray(acc["cy"], dtype=np.int64),
        cgames=np.asarray(acc["cgames"], dtype=np.int64),
        cpower=np.asarray(acc["cpower"], dtype=bool),
        n_actions=n_actions,
    )


def _load_skill_lookup(ratings: str | None) -> dict[str, int]:
    if not ratings:
        return {}
    import pyarrow.parquet as pq

    t = pq.read_table(ratings, columns=["player_handle", "skill_decile"])
    return {
        h: int(d)
        for h, d in zip(t.column("player_handle").to_pylist(),
                        t.column("skill_decile").to_pylist())
        if h and d is not None
    }


# --------------------------------------------------------------------------- #
# Fit / eval
# --------------------------------------------------------------------------- #

def by_game_split3(games: np.ndarray, val_frac: float, test_frac: float, seed: int):
    uniq = np.unique(games)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n_val = max(1, int(len(uniq) * val_frac))
    n_test = max(1, int(len(uniq) * test_frac))
    is_val = np.isin(games, uniq[:n_val])
    is_test = np.isin(games, uniq[n_val:n_val + n_test])
    return ~(is_val | is_test), is_val, is_test


def _fit(feats, y, mask_packed, n_out, tr, va, te, slice_te, *, hidden, epochs,
         seed, patience=4):
    """Early-stopped 2-layer MLP. `mask_packed` set → masked multiclass (play);
    None → binary (call). Returns test NLL / top-1 overall and on the slice."""
    import torch

    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    binary = mask_packed is None
    net = torch.nn.Sequential(
        torch.nn.Linear(feats.shape[1], hidden), torch.nn.GELU(),
        torch.nn.Linear(hidden, hidden), torch.nn.GELU(),
        torch.nn.Linear(hidden, 1 if binary else n_out),
    ).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)

    def unpack(idx):
        if binary:
            return None
        m = np.unpackbits(mask_packed[idx], axis=1, count=n_out).astype(bool)
        return torch.as_tensor(m, device=dev)

    def tensors(idx):
        return (torch.as_tensor(feats[idx], device=dev), unpack(idx),
                torch.as_tensor(y[idx], device=dev))

    xtr, mtr, ytr = tensors(tr)
    xva, mva, yva = tensors(va)
    xte, mte, yte = tensors(te)

    def row_loss(x, m, t):
        out = net(x)
        if binary:
            return torch.nn.functional.binary_cross_entropy_with_logits(
                out.squeeze(1), t.float(), reduction="none"), out
        out = out.masked_fill(~m, float("-inf"))
        return torch.nn.functional.cross_entropy(out, t, reduction="none"), out

    best_val, best_state, bad = float("inf"), None, 0
    bs = 4096
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(xtr.shape[0], device=dev)
        for i in range(0, xtr.shape[0], bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            row_loss(xtr[idx], None if binary else mtr[idx], ytr[idx])[0].mean().backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val = float(row_loss(xva, mva, yva)[0].mean())
        if val < best_val - 1e-5:
            best_val, bad = val, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        losses, out = row_loss(xte, mte, yte)
        if binary:
            correct = ((out.squeeze(1) > 0).long() == yte).float()
        else:
            correct = (out.argmax(dim=1) == yte).float()
        sl = torch.as_tensor(slice_te, device=dev)
        res = {"nll": float(losses.mean()), "top1": float(correct.mean())}
        if int(sl.sum()) > 0:
            res["slice_nll"] = float(losses[sl].mean())
            res["slice_top1"] = float(correct[sl].mean())
            res["slice_n"] = int(sl.sum())
    return res


def run_task(name, X, G, y, games, power, mask_packed, n_out, *, hidden, epochs,
             n_seeds, test_frac, seed0) -> dict:
    rng = np.random.default_rng(seed0)
    shuffled = G[rng.permutation(len(G))]
    builders = {
        "base": lambda: X,
        "+given": lambda: np.concatenate([X, G], axis=1),
        "+given_PLACEBO": lambda: np.concatenate([X, shuffled], axis=1),
        "+given_partner": lambda: np.concatenate([X, G[:, PARTNER_PLANE]], axis=1),
    }
    per_arm: dict[str, list[dict]] = {}
    for arm, build in builders.items():
        feats = build()
        runs = []
        for s in range(n_seeds):
            tr, va, te = by_game_split3(games, 0.1, test_frac, seed0 + s)
            runs.append(_fit(feats, y, mask_packed, n_out, tr, va, te, power[te],
                             hidden=hidden, epochs=epochs, seed=seed0 + s))
        per_arm[arm] = runs
        log.info("[%s] %-15s nll=%.4f top1=%.4f  slice_nll=%.4f (n~%d)", name, arm,
                 np.mean([r["nll"] for r in runs]), np.mean([r["top1"] for r in runs]),
                 np.mean([r.get("slice_nll", np.nan) for r in runs]),
                 int(np.mean([r.get("slice_n", 0) for r in runs])))
        del feats

    out: dict[str, dict] = {"rows": int(len(y)), "slice_rows": int(power.sum()),
                            "positive_rate": float(np.mean(y)) if mask_packed is None else None}
    base = per_arm["base"]
    for arm, runs in per_arm.items():
        d = {k: {"mean": float(np.mean([r[k] for r in runs])),
                 "std": float(np.std([r[k] for r in runs])),
                 "per_seed": [float(r[k]) for r in runs]}
             for k in ("nll", "top1", "slice_nll", "slice_top1") if k in runs[0]}
        if arm != "base":
            for key in ("nll", "slice_nll"):
                if key in runs[0]:
                    rel = [(b[key] - r[key]) / b[key] for b, r in zip(base, runs)]
                    d[f"{key}_rel_improvement"] = {
                        "mean": float(np.mean(rel)), "per_seed": [float(x) for x in rel]}
            d["top1_delta"] = float(np.mean([r["top1"] - b["top1"] for b, r in zip(base, runs)]))
        out[arm] = d
    return out


def _synthetic(n=8000, d=797, a=40, seed=0) -> Collected:
    """Plumbing smoke: one given-block column drives both labels, so `+given`
    must beat base and the PLACEBO must not."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)).astype(np.float32)
    G = (rng.random((n, GIVEN_DIM)) < 0.02).astype(np.float32)
    G[:, 60] = rng.random(n) < 0.5
    mask = rng.random((n, a)) < 0.5
    mask[:, 0] = True
    mask[:, 1] = True
    y = np.where(G[:, 60] > 0, 0, 1)
    flip = rng.random(n) < 0.15
    y = np.where(flip, 1 - y, y).astype(np.int64)
    games = rng.integers(0, n // 8, n).astype(np.int64)
    power = G[:, 60] > 0
    return Collected(X=X, G=G, mask=np.packbits(mask, axis=1), y=y, games=games,
                     power=power, cX=X, cG=G, cy=(y == 0).astype(np.int64),
                     cgames=games, cpower=power, n_actions=a)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive")
    p.add_argument("--ratings")
    p.add_argument("--decile", type=int, default=9)
    p.add_argument("--limit-games", type=int, default=20000,
                   help="games WITH a decile seat to replay")
    p.add_argument("--max-scan", type=int, default=None)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--max-play-rows", type=int, default=450000)
    p.add_argument("--cache")
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--n-seeds", type=int, default=3)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--out", default="precheck_schupfen_given.json")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--collect-only", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    if args.smoke:
        data = _synthetic()
    elif args.cache and os.path.exists(args.cache):
        data = load_cache(args.cache)
        log.info("loaded cache %s", args.cache)
    else:
        if not args.archive:
            raise SystemExit("--archive is required (or use --smoke)")
        data = collect_rows(args.archive, args.ratings, args.decile,
                            args.limit_games, args.workers, args.max_scan)
        if args.cache:
            save_cache(args.cache, data)
            log.info("cached -> %s", args.cache)
    if args.collect_only:
        return

    # Cap play rows by dropping whole games from the tail (keeps the game split).
    if len(data.y) > args.max_play_rows:
        keep = data.games <= np.sort(data.games)[args.max_play_rows]
        for f in ("X", "G", "mask", "y", "games", "power"):
            setattr(data, f, getattr(data, f)[keep])

    log.info("play rows=%d (slice %d)  call rows=%d (slice %d, positive %.3f)  dims=%d",
             len(data.y), int(data.power.sum()), len(data.cy), int(data.cpower.sum()),
             float(data.cy.mean()), data.X.shape[1])
    kw = dict(hidden=args.hidden, epochs=args.epochs, n_seeds=args.n_seeds,
              test_frac=args.test_frac, seed0=args.seed0)
    results = {
        "play": run_task("play", data.X, data.G, data.y, data.games, data.power,
                         data.mask, data.n_actions, **kw),
        "tichu_call": run_task("call", data.cX, data.cG, data.cy, data.cgames,
                               data.cpower, None, 1, **kw),
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    log.info("wrote %s", args.out)
    for task in ("play", "tichu_call"):
        g, pl = results[task]["+given"], results[task]["+given_PLACEBO"]
        log.info("VERDICT INPUTS [%s]: given rel-NLL %+.4f %s | placebo rel-NLL %+.4f %s",
                 task, g["nll_rel_improvement"]["mean"],
                 [round(x, 4) for x in g["nll_rel_improvement"]["per_seed"]],
                 pl["nll_rel_improvement"]["mean"],
                 [round(x, 4) for x in pl["nll_rel_improvement"]["per_seed"]])


if __name__ == "__main__":
    main()
