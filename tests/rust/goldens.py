"""Frozen answers of the retired Python engine (ADR-0050 phase 6).

`rust/parity/make_goldens.py` (tag `pre-phase-6`) wrote them while the Python engine existed,
from outputs that were checked equal between the two engines. The Rust tests
compare against these files, so they keep an outside reference."""
import gzip
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"


def canon(v):
    """A JSON-safe, order-stable stand-in for a value; arrays by dtype, shape and crc32."""
    if isinstance(v, np.ndarray):
        return f"{v.dtype}{list(v.shape)}:{zlib.crc32(np.ascontiguousarray(v).tobytes())}"
    if isinstance(v, np.generic):
        return canon(v.item())
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, (list, tuple)):
        return [canon(x) for x in v]
    if isinstance(v, (set, frozenset)):
        return sorted((canon(x) for x in v), key=repr)
    if isinstance(v, dict):
        return {str(k): canon(x) for k, x in v.items()}
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if hasattr(v, "__dict__"):
        return {k: canon(x) for k, x in vars(v).items()}
    return repr(v)


def digest(v) -> str:
    return hashlib.sha1(json.dumps(canon(v), sort_keys=True).encode()).hexdigest()[:16]


def save(name: str, obj) -> None:
    with gzip.open(DATA / f"{name}.json.gz", "wt", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True)


def load(name: str):
    with gzip.open(DATA / f"{name}.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)
