"""Write recorded human rounds (BSW) as lines of JSON for `belief_test rounds`.

    python rust/parity/human_rounds.py <archive.zst> <out.jsonl> --rounds 1500 --seed 0

One random round of each random game. Steps are [seat, action], with the action as
`trace.encode` writes it, in hex, or "T" for a Tichu call. Rounds that the engine does
not replay to the recorded score are left out.
"""
import argparse
import json
import random
from pathlib import Path

import tichu_training.bsw.replay as replay
from tichu_engine.legality import BombInterrupt
from tichu_training.bsw.archive import iter_archive, list_game_ids
from tichu_training.bsw.parser import parse_tch
from tichu_training.bsw.records import pre_schupfen_tichu_callers, rounds_with_start_scores
from trace import bits, encode, seats


def record(parsed, start):
    """Every engine step of the round, the ones the log leaves out included."""
    steps, engine_step, add_caller = [], replay.step, replay._with_tichu_caller

    def step(state, action):
        bomb = isinstance(action, BombInterrupt)
        steps.append([action.player if bomb else state.public.current_player, encode(action).hex()])
        return engine_step(state, action)

    def call(state, seat):
        if seat not in state.public.tichu_callers:
            steps.append([seat, "T"])
        return add_caller(state, seat)

    replay.step, replay._with_tichu_caller = step, call
    try:
        res = replay.replay_round(parsed, start_scores=start)
    finally:
        replay.step, replay._with_tichu_caller = engine_step, add_caller
    if res.illegal_action is not None or res.round_scores != tuple(parsed.ergebnis):
        return None
    return {"hands": [bits(h) for h in parsed.start_hands], "scores": list(start),
            "grand": seats(parsed.grand_tichu_callers),
            "tichu": seats(pre_schupfen_tichu_callers(parsed)), "steps": steps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--rounds", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    ids = set(rng.sample(list_game_ids(a.archive), int(a.rounds * 1.5)))
    n = dropped = 0
    with a.out.open("w") as out:
        for game_id, text in iter_archive(a.archive, game_ids=ids):
            try:
                rounds = list(rounds_with_start_scores(parse_tch(text, game_id=game_id)))
                row = record(*rng.choice(rounds)) if rounds else None
            except Exception:  # a log the parser or the engine refuses
                row = None
            if row is None:
                dropped += 1
                continue
            out.write(json.dumps({"game": game_id, **row}) + "\n")
            n += 1
    print(f"{n} rounds written, {dropped} left out")


if __name__ == "__main__":
    main()
