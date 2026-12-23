"""Sharded human_rounds: python human_shard.py ARCHIVE OUT_PREFIX SHARD NSHARD ROUNDS_TOTAL [EXCLUDE_JSONL]
Disjoint game slices of one seeded shuffle; one random round per game; output lines carry the game id."""
import json, random, sys
from pathlib import Path
sys.path.insert(0, "/j/human/code/rust/parity")
from human_rounds import record
from tichu_training.bsw.archive import iter_archive, list_game_ids
from tichu_training.bsw.parser import parse_tch
from tichu_training.bsw.records import rounds_with_start_scores
archive, outp, k, n, total = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
exclude = set()
if len(sys.argv) > 6:
    exclude = {json.loads(l)["game"] for l in open(sys.argv[6])}
ids = [i for i in list_game_ids(archive) if i not in exclude]
random.Random(20261217).shuffle(ids)
ids = ids[:int(total * 1.35)]
mine = set(ids[k::n])
rng = random.Random(1000 + k)
done = dropped = 0
with open(f"{outp}.{k}.jsonl", "w") as out:
    for gid, text in iter_archive(archive, game_ids=mine):
        try:
            rounds = list(rounds_with_start_scores(parse_tch(text, game_id=gid)))
            row = record(*rng.choice(rounds)) if rounds else None
        except Exception:
            row = None
        if row is None:
            dropped += 1; continue
        out.write(json.dumps({"game": gid, **row}) + "\n"); done += 1
        if done % 2000 == 0: print(done, dropped, flush=True)
print("done", done, "dropped", dropped)
