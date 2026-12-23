import json, zlib, glob
tr = open("human/h_train.jsonl", "w"); ev = open("human/h_eval.jsonl", "w"); n = [0, 0]
games = {}
for f in sorted(glob.glob("human/shard.*.jsonl")):
    for line in open(f):
        g = json.loads(line)["game"]
        k = 1 if zlib.crc32(str(g).encode()) % 20 == 0 else 0
        (ev if k else tr).write(line); n[k] += 1
        games.setdefault(k, set()).add(g)
print("train rounds", n[0], "eval rounds", n[1], "games overlap", len(games[0] & games[1]))
