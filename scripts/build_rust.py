"""Build the Rust engine module and put it where `tichu_rust.load()` finds it.

    python scripts/build_rust.py [--debug]

Runs `cargo build -p tichu-py` in `rust/` and copies the library to
`src/tichu_rust/tichu_rs.pyd` (Windows) or `tichu_rs.abi3.so` (Linux). Needs
Rust (https://rustup.rs); no pip install.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    profile = "debug" if a.debug else "release"
    cmd = ["cargo", "build", "-p", "tichu-py"] + ([] if a.debug else ["--release"])
    subprocess.run(cmd, cwd=ROOT / "rust", check=True)
    target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "rust" / "target")) / profile
    if sys.platform == "win32":
        src, dst = target / "tichu_rs.dll", "tichu_rs.pyd"
    elif sys.platform == "darwin":
        src, dst = target / "libtichu_rs.dylib", "tichu_rs.abi3.so"
    else:
        src, dst = target / "libtichu_rs.so", "tichu_rs.abi3.so"
    out = ROOT / "src" / "tichu_rust" / dst
    shutil.copyfile(src, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
