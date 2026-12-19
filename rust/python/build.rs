//! Stamp the module with a hash of the Rust source it was built from, so Python can
//! refuse a module that is older or newer than the code next to it.
//! `src/tichu_rust/__init__.py` computes the same hash; keep the two in step.
use std::path::{Path, PathBuf};

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
    let mut all = Vec::new();
    for dir in ["core/src", "python/src"] {
        files(&root.join(dir), &mut all);
        println!("cargo:rerun-if-changed={}", root.join(dir).display());
    }
    let mut named: Vec<(String, PathBuf)> = all
        .into_iter()
        .map(|p| (p.strip_prefix(&root).unwrap().to_string_lossy().replace('\\', "/"), p))
        .collect();
    named.sort();
    // FNV-1a, 64 bit, over "path\0content\0" with line endings normalised.
    let mut h: u64 = 0xcbf29ce484222325;
    let mut eat = |bytes: &[u8]| {
        for b in bytes {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    for (name, path) in named {
        let text: Vec<u8> = std::fs::read(path).unwrap().into_iter().filter(|b| *b != b'\r').collect();
        eat(name.as_bytes());
        eat(&[0]);
        eat(&text);
        eat(&[0]);
    }
    println!("cargo:rustc-env=TICHU_SOURCE_HASH={h:016x}");
}
