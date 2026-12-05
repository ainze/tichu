r"""Classify BSW bombs played onto an empty trick (review note 2026-12-05, E1/E3).

For each replayed bomb interrupt whose pre-state trick is empty, walk back to the
play that topped the trick just closed and record: the bomber's role (final
passer, earlier passer, trick owner, other), whether the closed trick held the
Dragon, and which parsed kinds sit between that play and the bomb. Also reports
how many rounds replay to the BSW round score (`final - start == ergebnis`),
split by whether the round has an empty-trick bomb.

    python scripts/probe_final_pass_bombs.py --archive C:\workbench\tichu\data\archive.zst --games 1500
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from tichu_engine.cards import DRAGON
from tichu_engine.legality import BombInterrupt, _cards_in
from tichu_training.bsw.archive import iter_archive
from tichu_training.bsw.parser import parse_tch
from tichu_training.bsw.replay import replay_game


def classify(res, i):
    bomb_pa = res.decisions[i][0]
    passes, between = [], []
    owner = dragon = None
    for j in range(i - 1, -1, -1):
        pa, act = res.decisions[j]
        if pa.kind == "play":
            owner = pa.player
            cards = _cards_in(act.bomb if isinstance(act, BombInterrupt) else act)
            dragon = DRAGON in cards
            break
        between.append(pa.kind)
        if pa.kind == "pass":
            passes.append(pa.player)
    final_passer = passes[0] if passes else None
    if bomb_pa.player == final_passer:
        role = "final_passer"
    elif bomb_pa.player == owner:
        role = "owner"
    elif bomb_pa.player in passes:
        role = "earlier_passer"
    else:
        role = "other"
    return role, bool(dragon), tuple(sorted(set(between) - {"pass"}))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True)
    ap.add_argument("--games", type=int, default=1500)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    c: Counter = Counter()
    roles: Counter = Counter()
    between: Counter = Counter()
    for gi, (game_id, text) in enumerate(iter_archive(Path(args.archive))):
        if gi >= args.games:
            break
        try:
            game = parse_tch(text, game_id=game_id)
        except Exception:  # noqa: BLE001
            continue
        for rnd, start, res in replay_game(game):
            c["rounds"] += 1
            if res.illegal_action is not None or res.final_state is None:
                c["rounds_illegal"] += 1
                continue
            empty_bombs = 0
            for i, ((pa, act), st) in enumerate(zip(res.decisions, res.pre_decision_states)):
                if isinstance(act, BombInterrupt) and st is not None:
                    c["bombs"] += 1
                    if st.public.trick.top_combination is None:
                        empty_bombs += 1
                        role, dragon, btw = classify(res, i)
                        roles[(role, "dragon" if dragon else "normal")] += 1
                        between[btw] += 1
            c["bombs_empty_trick"] += empty_bombs
            fs = res.final_state.public.scores
            match = (fs[0] - start[0], fs[1] - start[1]) == tuple(rnd.ergebnis)
            key = "with_empty_bomb" if empty_bombs else "without_empty_bomb"
            c[f"rounds_{key}"] += 1
            c[f"rounds_{key}_score_match"] += int(match)
    out = dict(c)
    out["roles"] = {f"{r}/{d}": n for (r, d), n in sorted(roles.items())}
    out["kinds_between_close_and_bomb"] = {"|".join(k) or "-": n for k, n in between.items()}
    print(json.dumps(out, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
