"""The Rust engine for Python (ADR-0050).

`load()` imports the compiled module `tichu_rs` and refuses one built from other
Rust source than the code next to it: a stale build would silently play by old
rules. Build it with `python scripts/build_rust.py`.
"""
from __future__ import annotations

import importlib
from pathlib import Path

RUST_DIR = Path(__file__).resolve().parents[2] / "rust"
_HASHED_DIRS = ("core/src", "python/src")


class StaleBuild(ImportError):
    """The compiled module does not match the Rust source in this checkout."""


def source_hash(rust_dir: Path = RUST_DIR) -> str:
    """FNV-1a 64 over every `.rs` file of `core/src` and `python/src`, as
    `rust/python/build.rs` computes it at build time."""
    files = []
    for d in _HASHED_DIRS:
        files += [(p.relative_to(rust_dir).as_posix(), p) for p in (rust_dir / d).rglob("*.rs")]
    h = 0xCBF29CE484222325
    for name, path in sorted(files):
        for chunk in (name.encode(), b"\0", path.read_bytes().replace(b"\r", b""), b"\0"):
            for b in chunk:
                h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def load(check: bool = True):
    """The `tichu_rs` module. With `check`, raise `StaleBuild` when it was built
    from other Rust source, or when the source is not in this checkout."""
    try:
        mod = importlib.import_module("tichu_rust.tichu_rs")
    except ImportError as e:
        raise ImportError("tichu_rs is not built: run `python scripts/build_rust.py`") from e
    if check:
        if not (RUST_DIR / "core").is_dir():
            raise StaleBuild(f"no Rust source at {RUST_DIR} to check the build against")
        want = source_hash()
        if mod.SOURCE_HASH != want:
            raise StaleBuild(
                f"tichu_rs was built from other Rust source ({mod.SOURCE_HASH}, source is {want}): "
                "run `python scripts/build_rust.py`")
    from tichu_training.action_space import ACTION_SPACE_VERSION
    from tichu_training.featurizer import FEATURIZER_VERSION
    if (mod.FEATURIZER_VERSION, mod.ACTION_SPACE_VERSION) != (FEATURIZER_VERSION, ACTION_SPACE_VERSION):
        raise StaleBuild(
            f"tichu_rs speaks featurizer {mod.FEATURIZER_VERSION} / action space "
            f"{mod.ACTION_SPACE_VERSION}; Python has {FEATURIZER_VERSION} / {ACTION_SPACE_VERSION}")
    return mod
