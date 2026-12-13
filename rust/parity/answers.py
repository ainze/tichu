"""Record the Python bots' answers, for `answer_check` to compare with Rust's.

    python rust/parity/answers.py <out.jsonl> --export DIR --rounds 40 --seed 0

Every Decision of some bot rounds becomes one line: the wire state and the
answers at Skill Deciles 3, 6 and 9. Some on-turn plays also get a search: the
candidates, the imagined deals, and what each candidate scored in each deal when
played out with the full net. Python breaks ties between equal moves by set order;
here the legal moves are sorted first, as Rust does.
"""
import argparse
import json
import random

import tichu_inference.ml_agent as ml
from tichu_engine.deck import fresh_deck
from tichu_engine.legality import is_bomb_window_seat, legal_actions_for
from tichu_eval.play_full import play_full_round
from tichu_inference.codec import action_to_json, card_to_id, private_state_to_json
from tichu_training.ppo.pmcpa import build_export_agent
from tichu_training.search.blunder_miner import candidate_alternatives
from tichu_training.search.determinize import sample_uniform_world
from tichu_training.search.value_search import ValueSearchAgent
from trace import encode


def sort_key(action):
    b = encode(action)
    return (*b[:6], int.from_bytes(b[6:], "little"))


ml.legal_actions_for = lambda ps: sorted(legal_actions_for(ps), key=sort_key)


class Recorder:
    """The agent, noting every answer it is asked for."""

    def __init__(self, agents, out, rng, search_share):
        self.agents, self.out, self.rng, self.search_share = agents, out, rng, search_share
        self.search = ValueSearchAgent(
            agents[9], None, worlds=8, top_k=2, depth=None, sampler="uniform", concurrency=64)

    def write(self, ps, **row):
        self.out.write(json.dumps({"state": private_state_to_json(ps), **row}) + "\n")

    def act(self, ps):
        answers = {d: a.act(ps) for d, a in self.agents.items()}
        assert not any(a.last_fallback_used for a in self.agents.values())
        row = {"act": {str(d): action_to_json(a) for d, a in answers.items()}}
        chosen = answers[9]
        if (ps.public.pending_decision is None and len(legal_actions_for(ps)) > 1
                and not is_bomb_window_seat(ps.public, ps.player)
                and self.rng.random() < self.search_share):
            moves = [chosen, *candidate_alternatives(self.agents[9], ps, chosen, top_k=2)]
            worlds = [sample_uniform_world(ps, self.rng) for _ in range(8)]
            row["search"] = {
                "moves": [action_to_json(m) for m in moves],
                "worlds": [[[card_to_id(c) for c in h] for h in w.hands] for w in worlds],
                "values": self.search._play_out(ps, moves, worlds).tolist()}
        self.write(ps, **row)
        return chosen

    def should_call(self, ps, kind):
        answers = {d: a.should_call(ps, kind) for d, a in self.agents.items()}
        self.write(ps, kind=kind, call={str(d): a for d, a in answers.items()})
        return answers[9]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--export", required=True)
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--search-share", type=float, default=0.1)
    args = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    agents = {d: build_export_agent(export_dir=args.export, skill_decile=d) for d in (3, 6, 9)}
    rng = random.Random(args.seed)
    with open(args.out, "w") as out:
        seat = Recorder(agents, out, rng, args.search_share)
        for _ in range(args.rounds):
            deck = list(fresh_deck())
            rng.shuffle(deck)
            hands = [deck[i * 14:i * 14 + 14] for i in range(4)]
            scores = (rng.randrange(0, 200) * 5, rng.randrange(0, 200) * 5)
            from tichu_engine.state import schupfen_start_state
            state = schupfen_start_state(tuple(map(frozenset, hands)), start_scores=scores)
            play_full_round([seat] * 4, state, [frozenset(h[:8]) for h in hands])


if __name__ == "__main__":
    main()
