"""Replay recorded human Rounds (BSW) in Python and Rust side by side.

    python rust/parity/human_check.py <archive.zst> --games 100000 --workers 4 [--seed 0]

Python's lenient replay (`tichu_training.bsw.replay`) chooses every action, as it
does for the training corpus; the Rust module (`tichu_rust.load()`) is driven in
step. At every engine step it compares the seat asked, the legal actions, the
Feature Vector and the state after the step (`trace.state_bytes`). Bomb Windows the
log does not show are declined in Rust, since the log does not say who declined.
Rounds Python's own replay refuses are counted, not checked.
"""
import argparse
import json
import random
import sys
import time
import zlib
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import tichu_training.bsw.replay as replay  # noqa: E402
import trace  # noqa: E402
from tichu_engine.legality import BombInterrupt, Pass, legal_actions_for  # noqa: E402
from tichu_engine.state import SchupfenPending  # noqa: E402
from tichu_training.bsw.archive import iter_archive, list_game_ids  # noqa: E402
from tichu_training.bsw.parser import parse_tch  # noqa: E402
from tichu_training.bsw.records import pre_schupfen_tichu_callers, rounds_with_start_scores  # noqa: E402
from tichu_training.featurizer import featurize  # noqa: E402

PASS = trace.encode(Pass())


class Mismatch(Exception):
    def __init__(self, category, detail=""):
        super().__init__(category)
        self.category, self.detail = category, detail


def crc(state) -> int:
    return zlib.crc32(trace.state_bytes(state))


def check_round(rs, parsed, start, counts=None):
    """Raise Mismatch at the first difference on the path the replay took; return
    the steps checked, or None when Python's replay refuses the round.

    The replay tries steps it then throws away (`_sync_for`) and builds some states
    itself (a Tichu call, the closing state of a final-pass bomb), so the Rust
    Round for each Python state is looked up by the state's checksum, and only
    differences on the final path count."""
    counts = Counter() if counts is None else counts
    first = rs.Round([trace.bits(h) for h in parsed.start_hands], start,
                     trace.seats(parsed.grand_tichu_callers),
                     trace.seats(pre_schupfen_tichu_callers(parsed)))
    rounds = {first.checksum(): first}   # Rust Rounds by state checksum
    parent = {}                           # output checksum -> (input checksum, error)
    notes = {}                            # output checksum -> what was unusual
    engine_step, add_caller = replay.step, replay._with_tichu_caller

    def register(r):
        rounds.setdefault(r.checksum(), r)
        if r.next_actor()[1]:  # also the Round with the window declined
            d = r.copy()
            while d.next_actor()[1] and not d.done:
                d.apply(PASS)
            rounds.setdefault(d.checksum(), d)

    def check(state, action, out):
        key = crc(state)
        if key not in rounds:
            return Mismatch("no Rust Round at this position")
        r = rounds[key].copy()
        bomb = isinstance(action, BombInterrupt)
        seat = action.player if bomb else state.public.current_player
        while r.next_actor()[1] and not (bomb and r.next_actor()[0] == seat):
            if r.apply(PASS):
                return Mismatch("rust ended the round in a window")
        actor, in_window = r.next_actor()
        if bomb and actor != seat:  # a human bomb outside a Bomb Window
            try:
                done = r.interrupt(trace.encode(action))
            except ValueError as e:
                return Mismatch("rust refuses the bomb", str(e))
            return after(r, done, out, "bomb outside a window")
        if actor != seat:
            return Mismatch("seat asked", f"python {seat} rust {actor}")
        private = state.private_view(seat)
        pending = state.public.pending_decision
        if not bomb and not in_window:
            legal = [] if isinstance(pending, SchupfenPending) else legal_actions_for(private)
            if sorted(r.legal()) != sorted(trace.encode(a) for a in legal):
                return Mismatch("legal actions")
            if not np.array_equal(r.features(seat), featurize(private)):
                return Mismatch("feature vector")
        try:
            done = r.apply(trace.encode(action))
        except ValueError as e:
            return Mismatch("rust refuses the action", str(e))
        return after(r, done, out)

    def after(r, done, out, note=None):
        register(r)
        if crc(out[0]) not in rounds:
            return Mismatch("state after the step")
        if done != out[2]:
            return Mismatch("round over", f"python {out[2]} rust {done}")
        if note:
            notes[crc(out[0])] = note
        return None

    def step(state, action):
        out = engine_step(state, action)
        parent.setdefault(crc(out[0]), (crc(state), check(state, action, out)))
        return out

    def call(state, seat):
        new = add_caller(state, seat)
        r = rounds.get(crc(state))
        if r is not None:
            r = r.copy()
            r.call_tichu(seat)
            register(r)
        parent.setdefault(crc(new), (crc(state), None if r else Mismatch("no Rust Round at a call")))
        return new

    replay.step, replay._with_tichu_caller = step, call
    try:
        res = replay.replay_round(parsed, start_scores=start)
    finally:
        replay.step, replay._with_tichu_caller = engine_step, add_caller
    if res.illegal_action is not None:
        return None
    # Walk back from the final state; a state built outside `step` (the closing
    # state of a final-pass bomb) is found among the Rust Rounds directly.
    path, key, seen = [], crc(res.final_state), set()
    while key in parent and key not in seen:
        seen.add(key)
        if key in notes:
            counts[notes[key]] += 1
        prev, err = parent[key]
        path.append(err)
        key = prev
    for err in reversed(path):
        if err is not None:
            raise err
    if crc(res.final_state) not in rounds:
        raise Mismatch("final state")
    return len(path)


def work(job):
    archive, ids = job
    import tichu_rust
    rs = tichu_rust.load()
    c, examples = Counter(), {}
    for game_id, text in iter_archive(Path(archive), game_ids=set(ids)):
        try:
            rounds = list(rounds_with_start_scores(parse_tch(text, game_id=game_id)))
        except Exception:
            c["game the parser refuses"] += 1
            continue
        for i, (parsed, start) in enumerate(rounds):
            try:
                steps = check_round(rs, parsed, start, c)
            except Mismatch as m:
                c[m.category] += 1
                examples.setdefault(m.category, []).append(f"{game_id} round {i}: {m.detail}")
                continue
            except Exception as e:  # Python's replay itself failed
                c["python replay error"] += 1
                examples.setdefault("python replay error", []).append(f"{game_id} round {i}: {e!r}")
                continue
            if steps is None:
                c["python replay refuses"] += 1
            else:
                c["rounds the same"] += 1
                c["steps"] += steps
    return c, {k: v[:5] for k, v in examples.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive")
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="write the totals and examples as JSON here")
    a = ap.parse_args()
    ids = list_game_ids(Path(a.archive))
    random.Random(a.seed).shuffle(ids)
    ids = ids[:a.games]
    chunks = [(a.archive, ids[i:i + 200]) for i in range(0, len(ids), 200)]
    total, examples, t0 = Counter(), {}, time.time()
    with Pool(a.workers) as pool:
        for k, (c, ex) in enumerate(pool.imap_unordered(work, chunks), 1):
            total.update(c)
            for cat, v in ex.items():
                examples.setdefault(cat, []).extend(v[:5 - len(examples.get(cat, []))])
            if k % 10 == 0 or k == len(chunks):
                print(f"[{time.time() - t0:.0f}s] {k}/{len(chunks)} chunks {dict(total)}", flush=True)
    print(json.dumps({"totals": dict(total), "examples": examples}, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps({"totals": dict(total), "examples": examples}, indent=1))


if __name__ == "__main__":
    main()
