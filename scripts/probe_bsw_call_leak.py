"""Size two BC-data rule issues in the BSW replay (review note 2026-12-05).

S3: before the fix, `_build_initial_state` put the round's final Tichu callers
into the state from the start, so a Play row before a call already showed the
caller. `play_rows_seeing_future_call` counts Play rows that come before a call
in the parsed stream (what the old replay leaked); `play_rows_state_shows_future_call`
counts Play rows whose replayed STATE actually shows a caller that has not called
yet (0 after the fix). Also counts Tichu calls logged after the caller's first
card and rounds whose replayed score matches the BSW log.

E3: the engine allows a bomb onto an empty trick for "BSW parity", which the
rulebook forbids. Count replayed bomb interrupts whose trick was empty.

    python scripts/probe_bsw_call_leak.py --archive C:\\workbench\\tichu\\data\\archive.zst --games 3000
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from tichu_engine.legality import BombInterrupt, Combination, Pass
from tichu_training.bsw.archive import iter_archive
from tichu_training.bsw.parser import parse_tch
from tichu_training.bsw.replay import replay_game

_PLAY_TYPES = (Pass,) + tuple(getattr(Combination, "__args__", ()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True)
    ap.add_argument("--games", type=int, default=3000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    c: Counter = Counter()
    examples: list = []
    for gi, (game_id, text) in enumerate(iter_archive(Path(args.archive))):
        if gi >= args.games:
            break
        try:
            game = parse_tch(text, game_id=game_id)
        except Exception:  # noqa: BLE001
            c["parse_fail"] += 1
            continue
        for parsed_round, _start, res in replay_game(game):
            c["rounds"] += 1
            if res.illegal_action is not None:
                c["rounds_illegal"] += 1
            # call position of each seat in the decision stream
            call_at: dict[int, int] = {}
            first_card_at: dict[int, int] = {}
            for i, (pa, _act) in enumerate(res.decisions):
                if pa.kind == "tichu" and pa.player not in call_at:
                    call_at[pa.player] = i
                if pa.kind == "play" and pa.player not in first_card_at:
                    first_card_at[pa.player] = i
            c["tichu_after_first_card"] += sum(
                1 for s, k in call_at.items() if k > first_card_at.get(s, 10**9))
            if res.final_state is not None and res.illegal_action is None:
                c["rounds_score_match"] += int(
                    res.final_state.public.scores == parsed_round.ergebnis)
            if call_at:
                c["rounds_with_tichu"] += 1
            for i, ((pa, act), st) in enumerate(zip(res.decisions, res.pre_decision_states)):
                if st is None:
                    continue
                if isinstance(act, BombInterrupt):
                    c["bomb_interrupts"] += 1
                    if st.public.trick.top_combination is None:
                        c["bomb_interrupts_empty_trick"] += 1
                        if len(examples) < 5:
                            examples.append((game_id, parsed_round.round_index, i, pa.player))
                    continue
                if not isinstance(act, _PLAY_TYPES):
                    continue
                c["play_rows"] += 1
                future = [s for s, k in call_at.items() if k > i]
                if set(future) & set(st.public.tichu_callers):
                    c["play_rows_state_shows_future_call"] += 1
                if future:
                    c["play_rows_seeing_future_call"] += 1
                    if pa.player in future:
                        c["play_rows_seeing_own_future_call"] += 1
    out = dict(c)
    pr = max(out.get("play_rows", 0), 1)
    out["share_play_rows_seeing_future_call"] = out.get("play_rows_seeing_future_call", 0) / pr
    out["share_play_rows_seeing_own_future_call"] = out.get("play_rows_seeing_own_future_call", 0) / pr
    out["empty_trick_bomb_examples"] = examples
    print(json.dumps(out, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
