import numpy as np, sys
pts = [(118731,12.9992),(237483,12.5813),(474979,12.1284),(949969,11.3243),(1899988,10.6558),(3899970,10.0191)]
extra = [tuple(map(float, a.split(","))) for a in sys.argv[1:]]
pts += extra
N = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
def rows(n_total): return n_total * 0.95  # train rows from total rows
targets = {"20M total rows": rows(20e6), "200M total rows": rows(200e6)}

def powfit(n, v):
    best = None
    for a in np.linspace(0.02, 2.0, 991):
        X = np.c_[np.ones_like(n, dtype=float), (n/1e6) ** (-a)]
        c, *_ = np.linalg.lstsq(X, v, rcond=None)
        r = ((X @ c - v) ** 2).sum()
        if c[1] > 0 and c[0] >= 0 and (best is None or r < best[0]): best = (r, c[0], c[1], a)
    return best
for name, mask in (("all points", N > 0), ("N>=475k", N >= 4e5), ("N>=950k", N >= 9e5)):
    n, v = N[mask], y[mask]
    print("==", name, len(n))
    r, E, A, a = powfit(n, v)
    print(" power law E=%.2f A=%.2f a=%.2f rms %.3f ->" % (E, A, a, np.sqrt(r/len(n))), {k: round(E + A * (t/1e6) ** (-a), 2) for k, t in targets.items()})
    X = np.c_[np.ones(len(n)), -np.log(n/1e6)]
    c, *_ = np.linalg.lstsq(X, v, rcond=None)
    rms = np.sqrt(((X @ c - v) ** 2).mean())
    print(" log-linear a=%.2f b=%.3f rms %.3f ->" % (c[0], c[1], rms), {k: round(c[0] - c[1] * np.log(t/1e6), 2) for k, t in targets.items()})
