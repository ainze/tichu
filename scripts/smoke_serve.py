"""Smoke-test a serve config by playing full Rounds through its HTTP endpoints.

    python scripts/smoke_serve.py --config configs/serve_cotrain_v8_iter12160.yaml \
        --pool C:\\...\\data\\full_position_pool_s0_n2000.parquet --n-deals 25

Builds the app from the config (in process, no socket) and plays `--n-deals`
full Rounds in which every Decision of all four seats goes over the wire:
`POST /act` for Play, Wish, Dragon give and Schupfen, `POST /call` for the Tichu
and Grand Tichu calls. Each answer is compared with the same agent asked directly
on the un-serialised state, so a field the codec drops or distorts shows up as a
mismatch. Runs with `require_v8` on, so a post-exchange request without
`schupfen_given` fails.

Exit code 0 only if every request returned 200, none used the fallback, and every
wire answer equals the direct answer.
"""

import argparse
import collections
import sys
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from tichu_eval.full_position_pool import load_full_position_pool
from tichu_eval.play_full import play_full_round
from tichu_inference.app import _registry_for_test, create_app
from tichu_inference.codec import action_to_json, private_state_to_json


class _WireAgent:
    """Asks the service over HTTP and checks it against the direct answer."""

    def __init__(self, client, agent, difficulty, stats):
        self._client, self._agent, self._difficulty, self._stats = client, agent, difficulty, stats

    def _post(self, path, ps, **extra):
        r = self._client.post(path, json={
            "difficulty": self._difficulty, "private_state": private_state_to_json(ps), **extra})
        self._stats["requests"] += 1
        if r.status_code != 200:
            self._stats["http_errors"] += 1
            self._stats.setdefault("first_error", f"{path} {r.status_code}: {r.text[:300]}")
            return None
        return r.json()

    def act(self, ps):
        body = self._post("/act", ps)
        direct = self._agent.act(ps)
        if body is not None:
            self._stats["fallbacks"] += bool(body["fallback_used"])
            if body["action"] != action_to_json(direct):
                self._stats["mismatches"] += 1
                self._stats.setdefault("first_mismatch", f"/act wire={body['action']} direct={action_to_json(direct)}")
        return direct

    def should_call(self, ps, kind):
        body = self._post("/call", ps, kind=kind)
        direct = bool(self._agent.should_call(ps, kind))
        self._stats[f"{kind}_calls"] += direct
        if body is not None and bool(body["call"]) != direct:
            self._stats["mismatches"] += 1
            self._stats.setdefault("first_mismatch", f"/call {kind} wire={body['call']} direct={direct}")
        return direct

    def __getattr__(self, name):  # anything else the driver reads off an agent
        return getattr(self._agent, name)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--n-deals", type=int, default=25)
    ap.add_argument("--difficulty", default="master")
    args = ap.parse_args(argv)

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    config["require_v8"] = True
    app = create_app(config)
    client = TestClient(app)
    health = client.get("/health").json()
    print("health:", health, flush=True)

    stats = collections.Counter()
    agent = _registry_for_test(app)[args.difficulty]
    wire = _WireAgent(client, agent, args.difficulty, stats)
    for pos in load_full_position_pool(Path(args.pool))[: args.n_deals]:
        play_full_round([wire] * 4, pos.state, pos.grand_prefixes)
        stats["rounds"] += 1
    print({k: stats[k] for k in ("rounds", "requests", "http_errors", "fallbacks", "mismatches",
                                 "tichu_calls", "grand_calls")}, flush=True)
    for k in ("first_error", "first_mismatch"):
        if k in stats:
            print(k + ":", stats[k])
    ok = not (stats["http_errors"] or stats["fallbacks"] or stats["mismatches"])
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
