"""Play a bot of the Rust service against a Python export, at the same table.

    python scripts/bridge_match.py --url http://127.0.0.1:8000 --difficulty grandmaster \
        --export DIR --featurizer v7 --pool data/full_position_pool_s0_n49152.parquet \
        --start 20000 --deals 5000 --workers 10 --out result.json

The Rust side answers every Decision through /act and /call, as the website asks it;
the Python side is an `MLAgent` built as `run_featurizer_ab` builds it, with the
featurizer it was trained on, so an older export (v7) plays as it did in the gate. Deals are seat-swapped and the interval is
the paired bootstrap. Positive means the Rust bot scores more a round.
"""
import argparse
import http.client
import json
import sys
import time
from functools import partial
from pathlib import Path
from urllib.parse import urlparse

import tichu_inference.ml_agent  # noqa: F401  registers the `ml` agent
from tichu_engine.legality import legal_actions_for
from tichu_eval.full_position_pool import load_full_position_pool
from tichu_eval.tournament import run_full_tournament
from tichu_inference.codec import action_to_json, private_state_to_json
from tichu_ml.agent import Agent
from tichu_training.cli.cross_version_tournament import _export_paths, build_versioned_ml_agent


def _canonical(blob):
    """An action's JSON with card lists in one order, so equal moves compare equal."""
    if isinstance(blob, dict):
        return {k: (sorted(v) if k == "cards" else _canonical(v)) for k, v in blob.items()}
    if isinstance(blob, list):
        return sorted((_canonical(x) for x in blob), key=lambda x: json.dumps(x, sort_keys=True))
    return blob


class RustAgent(Agent):
    """A Difficulty of the Rust service. Moves are matched to the legal ones."""

    def __init__(self, url: str, difficulty: str) -> None:
        self._host = urlparse(url).netloc
        self._difficulty = difficulty
        self._conn = None
        self.outcomes: dict[str, int] = {}

    def _post(self, path: str, body: dict) -> dict:
        data = json.dumps(body)
        for attempt in range(5):
            try:
                if self._conn is None:
                    self._conn = http.client.HTTPConnection(self._host, timeout=600)
                self._conn.request("POST", path, data, {"Content-Type": "application/json"})
                res = self._conn.getresponse()
                text = res.read()
                if res.status != 200:
                    raise RuntimeError(f"{path} {res.status}: {text[:300]!r}")
                return json.loads(text)
            except (OSError, http.client.HTTPException):
                self._conn = None
                time.sleep(1 + attempt)
        raise RuntimeError(f"{path}: the service did not answer")

    def act(self, private_state):
        legal = list(legal_actions_for(private_state))
        if len(legal) == 1:
            return legal[0]
        answer = self._post("/act", {"difficulty": self._difficulty,
                                     "private_state": private_state_to_json(private_state)})
        outcome = answer.get("search") or "none"
        self.outcomes[outcome] = self.outcomes.get(outcome, 0) + 1
        if answer.get("fallback_used"):
            raise RuntimeError("the service fell back to the rule bot")
        want = _canonical(answer["action"])
        for action in legal:
            if _canonical(action_to_json(action)) == want:
                return action
        raise RuntimeError(f"the service played a move that is not legal here: {answer['action']}")

    def should_call(self, private_state, kind: str) -> bool:
        answer = self._post("/call", {"difficulty": self._difficulty, "kind": kind,
                                      "private_state": private_state_to_json(private_state)})
        return bool(answer["call"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--difficulty", default="grandmaster")
    ap.add_argument("--export", required=True, help="the Python side's export dir")
    ap.add_argument("--featurizer", default="v8")
    ap.add_argument("--pool", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--deals", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    rust, python = f"rust-{args.difficulty}", f"python-{Path(args.export).name}"
    builders = {
        rust: partial(RustAgent, args.url, args.difficulty),
        python: partial(build_versioned_ml_agent, args.featurizer, skill_decile=9,
                        **_export_paths(args.export)),
    }
    positions = load_full_position_pool(Path(args.pool))[args.start:args.start + args.deals]
    print(f"{rust} vs {python} ({args.featurizer}): {len(positions)} deals from row "
          f"{args.start}, {args.workers} workers", flush=True)
    started = time.time()
    r = run_full_tournament(builders, positions, seed=args.seed, workers=args.workers,
                            paired=True)
    lo, hi = r.ci(rust, python)
    plo, phi = r.play_ci(rust, python)
    out = {"rust": rust, "python": python, "deals": len(positions), "start": args.start,
           "mean": r.mean(rust, python), "ci": [lo, hi], "n": r.n(rust, python),
           "play_mean": r.play_mean(rust, python), "play_ci": [plo, phi],
           "call_bonus": r.mean(rust, python) - r.play_mean(rust, python),
           "seconds": round(time.time() - started)}
    print(json.dumps(out), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
