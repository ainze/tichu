"""Convert a belief_test gen .bin into compact memory-mappable files: NAME.head (packed 210 B rows),
NAME.idx (u2), NAME.val (f4), NAME.off (i8, n+1). Usage: convert.py in.bin outprefix [deal_offset]"""
import sys, numpy as np, mmap
SLOTS = 17
HEAD = np.dtype([("deal", "<u4"), ("nnz", "<u2"), ("label", "u1", SLOTS),
                 ("room", "u1", (SLOTS, 3)), ("mask", "<u8", SLOTS)])
src, out = sys.argv[1], sys.argv[2]
add = int(sys.argv[3]) if len(sys.argv) > 3 else 0
f = open(src, "rb"); mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
n = len(mm); at = 0
fh, fi, fv = open(out + ".head", "wb"), open(out + ".idx", "wb"), open(out + ".val", "wb")
offs = [0]; tot = 0
KV = np.dtype([("i", "<u2"), ("v", "<f4")])
heads, idxs, vals = [], [], []
def flush():
    global heads, idxs, vals
    if heads:
        fh.write(np.concatenate(heads).tobytes()); fi.write(np.concatenate(idxs).tobytes()); fv.write(np.concatenate(vals).tobytes())
    heads, idxs, vals = [], [], []
rows = 0
while at + HEAD.itemsize <= n:
    h = np.frombuffer(mm, HEAD, 1, at).copy(); at += HEAD.itemsize
    k = int(h["nnz"][0])
    kv = np.frombuffer(mm, KV, k, at); at += 6 * k
    h["deal"] += add
    heads.append(h); idxs.append(kv["i"].copy()); vals.append(kv["v"].copy())
    tot += k; offs.append(tot); rows += 1
    if rows % 100000 == 0: flush(); print(rows, flush=True)
flush()
np.save(out + ".off.npy", np.array(offs, dtype=np.int64))
print("rows", rows, "nnz", tot, "trailing bytes", n - at)
