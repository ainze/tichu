"""The co-train rollout with the Rust engine playing the Rounds (ADR-0050 phase 4).

`collect_rollout_rust` returns what `rollout.collect_rollout` returns: one
`Trajectory` per learner-team seat per Round, the same steps with the same
fields, sampled from the same nets with the same samplers. Rust (`tichu_rs.Table`)
plays every Round and hands out the Decisions that need a net, grouped by net and
team; this module forwards each group once, samples, records the learner's steps
and answers with the sampled choices. Forced Play Decisions are played without a
step, as `skip_forced_play=True` does.

The two differ only in the order random numbers are drawn and in which of several
equal-cost cards a sampled Intent is played with, so runs are statistically
equivalent, not identical.
"""
from __future__ import annotations

import numpy as np
import torch

from tichu_engine.card_slots import card_slot
from tichu_training.ppo.cotrain import sample_schupfen
from tichu_training.ppo.policy import trunk_play_masks
from tichu_training.ppo.rollout import Trajectory, TrajectoryStep
from tichu_training.bc.heads import forward_play_model

_HEADS = {0: "play", 1: "wish", 2: "dragon"}
_OUT = {"play": "play", "wish": "wish", "dragon": "dragon_assignment"}


def _bits(cards) -> int:
    out = 0
    for c in cards:
        out |= 1 << card_slot(c)
    return out


def _slots(bits: np.ndarray) -> np.ndarray:
    """(B, k) uint64 card bit sets -> (B, k, 56) float32."""
    b = np.ascontiguousarray(bits, dtype="<u8").view(np.uint8).reshape(*bits.shape, 8)
    return np.unpackbits(b, axis=-1, bitorder="little")[..., :56].astype(np.float32)


def _critic_input(features: torch.Tensor, hands: np.ndarray, seats: np.ndarray) -> torch.Tensor:
    """`featurize_perfect_info`: the Feature Vector, then the next / partner /
    previous seats' true hands on a (3, 56) grid."""
    rel = (seats[:, None] + np.arange(1, 4)[None, :]) % 4
    opp = np.take_along_axis(hands, rel.astype(np.int64), axis=1)
    grid = _slots(opp).reshape(len(seats), -1)
    return torch.cat([features, torch.from_numpy(grid)], dim=1)


def supports(policy) -> bool:
    """Whether `policy` decides every Decision itself (the Rust rollout has no
    frozen seat agents to fall back on)."""
    return all(getattr(policy, m, None) is not None for m in (
        "act_schupfen_batch", "act_call_batch", "act_wish_batch", "act_dragon_batch"))


class _Nets:
    def __init__(self, policy):
        self.play = policy.play_model
        self.schupfen = policy.schupfen_model
        self.calls = policy.call_models
        self.critic = policy.critic
        self.skill = int(policy._skill)
        self.perfect_info = bool(policy._perfect_info)
        self.gen = policy._gen
        # A net behind `OnDevice` is called here on its device directly, and
        # sampled there: only the chosen indices come back, not [B, 1809] logits.
        self.play_on, self.device = _unwrap(self.play)
        self.calls_on = {k: _unwrap(m)[0] for k, m in self.calls.items()}
        if self.device.type == "cpu":
            self.dev_gen = self.gen
        else:
            seed = int(torch.randint(0, 2**62, (1,), generator=self.gen))
            self.dev_gen = torch.Generator(device=self.device).manual_seed(seed)


def _unwrap(model):
    from tichu_training.ppo.on_device import OnDevice

    if isinstance(model, OnDevice):
        return model.inner, model.device
    return model, torch.device("cpu")


def _sample(logits: torch.Tensor, legal: torch.Tensor | None, gen) -> tuple[torch.Tensor, torch.Tensor]:
    """One index per row from softmax(logits) over the legal entries, and its
    log-probability: `policy.sample_masked`'s distribution, drawn by Gumbel-max
    (one uniform per entry; `torch.multinomial` on wide CPU rows was half the
    rollout's time)."""
    if legal is not None:
        logits = logits.masked_fill(~legal, float("-inf"))
    logp = torch.log_softmax(logits, dim=-1)
    u = torch.rand(logp.shape, generator=gen, device=logp.device).clamp_(min=1e-12)
    idx = torch.argmax(logp - torch.log(-torch.log(u)), dim=-1)
    return idx, logp.gather(-1, idx.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def _decide(nets: _Nets, g: dict):
    """Sample the group's Decisions. Returns (choices for Rust, per-row
    (decision_type, intent, logprob, value, features, mask, critic, window))."""
    net, n = g["net"], len(g["rounds"])
    features = torch.from_numpy(g["features"])
    crit_in = (_critic_input(features, g["hands"], g["seats"]) if nets.perfect_info else features)
    skill = torch.full((n,), nets.skill, dtype=torch.long)
    values = nets.critic(crit_in).reshape(-1).float()
    rows = []
    if net == "policy":
        legal = torch.from_numpy(g["legal"])
        window = torch.from_numpy(g["window"])
        head = g["head"]
        trunk = trunk_play_masks(legal, window)
        trunk[torch.from_numpy(head != 0)] = False  # zeros off a Play (wish / Dragon)
        dev = nets.device
        legal_d = legal.to(dev, non_blocking=True)
        out = forward_play_model(nets.play_on, features.to(dev, non_blocking=True),
                                 skill.to(dev), trunk.to(dev, non_blocking=True))
        choice = torch.empty(n, dtype=torch.long)
        logp = torch.empty(n)
        for h, name in _HEADS.items():
            sel = torch.from_numpy(np.nonzero(head == h)[0])
            if len(sel) == 0:
                continue
            sel_d = sel.to(dev)
            logits = out[_OUT[name]][sel_d].float()
            idx, lp = _sample(logits, legal_d[sel_d] if name == "play" else None, nets.dev_gen)
            choice[sel], logp[sel] = idx.cpu(), lp.cpu()
        cl, ll, vl, wl = choice.tolist(), logp.tolist(), values.tolist(), g["window"].tolist()
        for r in range(n):
            name = _HEADS[int(head[r])]
            play = name == "play"
            rows.append((name, cl[r], ll[r], vl[r], features[r], legal[r] if play else None,
                         crit_in[r] if nets.perfect_info else None, wl[r] if play else False))
        return choice.numpy().astype(np.int64), rows
    if net == "schupfen":
        hand_masks = torch.from_numpy(_slots(g["hands"][np.arange(n), g["seats"]]) > 0)
        heads = torch.stack(nets.schupfen(features, skill), dim=1).float()
        idx, lp = sample_schupfen(heads, hand_masks, generator=nets.gen)
        ll, vl = lp.tolist(), values.tolist()
        for r in range(n):
            rows.append(("schupfen", idx[r], ll[r], vl[r], features[r],
                         hand_masks[r], crit_in[r] if nets.perfect_info else None, False))
        return idx.numpy().astype(np.int64), rows
    call_logits = nets.calls_on[net](features.to(nets.device), skill.to(nets.device)).float()
    idx, lp = _sample(call_logits, None, nets.dev_gen)
    idx, lp = idx.cpu(), lp.cpu()
    il, ll, vl = idx.tolist(), lp.tolist(), values.tolist()
    for r in range(n):
        rows.append((net, il[r], ll[r], vl[r], features[r], None,
                     crit_in[r] if nets.perfect_info else None, False))
    return idx.numpy().astype(np.int64), rows


def collect_rollout_rust(positions, policy, *, opponent_policy=None, learner_team: int = 0,
                         skip_forced_play: bool = True, keep_table: list | None = None
                         ) -> list[Trajectory]:
    """`rollout.collect_rollout` on the Rust engine; see the module docstring.
    `keep_table` (a list) receives the played Table, for checks of its logs."""
    import tichu_rust

    if not skip_forced_play:
        raise ValueError("the Rust rollout always skips forced Play Decisions")
    opponent_policy = policy if opponent_policy is None else opponent_policy
    for p in (policy, opponent_policy):
        if not supports(p):
            raise ValueError("the Rust rollout needs a policy with every head "
                             "(cotrain_wish and cotrain_dragon on)")
    rs = tichu_rust.load()
    nets = (_Nets(policy), _Nets(opponent_policy))
    hands, prefixes, scores, agents = [], [], [], []
    seating = tuple(0 if s % 2 == learner_team else 1 for s in range(4))
    for pos in positions:
        hands.append([_bits(h) for h in pos.state.hands])
        prefixes.append([_bits(h) for h in pos.grand_prefixes])
        scores.append(tuple(pos.state.public.scores))
        agents.append(seating)
    table = rs.Table(hands, prefixes, scores, agents)
    learner_seats = [s for s in range(4) if s % 2 == learner_team]
    trajs = [{s: Trajectory(seat=s, team=learner_team) for s in learner_seats} for _ in positions]
    while groups := table.asks_full():
        answers = []
        for g in groups:
            choices, rows = _decide(nets[g["agent"]], g)
            answers.append(choices)
            if g["agent"] != 0:
                continue
            for r, (kind, intent, lp, value, feats, mask, crit, window) in enumerate(rows):
                trajs[int(g["rounds"][r])][int(g["seats"][r])].steps.append(TrajectoryStep(
                    intent, lp, value, feats, mask, crit, decision_type=kind, bomb_window=window))
        table.answer_choices(answers)
    if keep_table is not None:
        keep_table.append(table)
    out = table.outcomes()
    result = []
    for i, by_seat in enumerate(trajs):
        reward = float(out[i, learner_team] - out[i, 1 - learner_team])
        for t in by_seat.values():
            t.reward = reward
            result.append(t)
    return result


class RustRollout:
    """`rollout_parallel.ParallelRollout`'s interface with the Rust engine in this
    process (config `rollout_engine: rust`): the nets live on `device`, each
    `collect` loads the saved weights and plays every position in one Table. It
    has no worker pool (`pool` is None), so a gate that shared the rollout pool
    plays on its own or through `greedy_engine: rust`."""

    pool = None

    def __init__(self, arch_cfg: dict, *, critic_hidden: int, critic_depth: int = 1,
                 skill_decile: int, perfect_info: bool, train_wish: bool = False,
                 train_dragon: bool = False, skip_forced_play: bool = True,
                 device: str = "cpu", **_unused) -> None:
        from tichu_training.awr.value_baseline import ValueBaseline
        from tichu_training.cli.train_cotrain import _build_models
        from tichu_training.featurizer import FEATURIZER_OUTPUT_DIM
        from tichu_training.perfect_info import PERFECT_INFO_DIM

        if not (train_wish and train_dragon and skip_forced_play):
            raise ValueError("rollout_engine: rust needs cotrain_wish, cotrain_dragon and "
                             "skip_forced_play on")
        self._arch_cfg, self._device = arch_cfg, str(device)
        self._skill, self._perfect_info = int(skill_decile), bool(perfect_info)
        dim = PERFECT_INFO_DIM if perfect_info else FEATURIZER_OUTPUT_DIM
        self._critic_args = (dim, int(critic_hidden), int(critic_depth))
        self._sets = {}
        self._build = lambda: (
            {k: m.to(self._device).eval() for k, m in _build_models(arch_cfg).items()},
            ValueBaseline(dim, hidden=int(critic_hidden), depth=int(critic_depth)).to(self._device).eval())

    def _policy(self, name: str, path: str, seed: int, *, critic=None):
        from tichu_training.ppo.cotrain import BatchedCoTrainPolicy
        from tichu_training.ppo.on_device import OnDevice

        if name not in self._sets:
            self._sets[name] = self._build()
        models, own_critic = self._sets[name]
        state = torch.load(path, map_location="cpu", weights_only=False)
        for key, module in models.items():
            module.load_state_dict(state["models"][key])
        if critic is None:
            own_critic.load_state_dict(state["critic"])
            critic = own_critic
        wrap = (lambda m: m) if self._device == "cpu" else (lambda m: OnDevice(m, self._device))
        return BatchedCoTrainPolicy(
            wrap(models["play"]), wrap(models["schupfen"]), wrap(models["tichu"]),
            wrap(models["grand"]), wrap(critic), skill_decile=self._skill,
            perfect_info=self._perfect_info, generator=torch.Generator().manual_seed(int(seed)),
            train_wish=True, train_dragon=True), critic

    def collect(self, positions, weights_path: str, *, learner_team: int, base_seed: int,
                opp_weights_path: str | None = None):
        learner, critic = self._policy("learner", weights_path, base_seed)
        opponent = learner
        if opp_weights_path is not None:
            from tichu_training.ppo.opponent_files import load_opponent_weights
            load_opponent_weights(opp_weights_path)  # the featurizer-version check
            # The opponent's choices are not recorded: its critic is the learner's.
            opponent, _ = self._policy("opponent", opp_weights_path, base_seed + 7919,
                                       critic=critic)
        return collect_rollout_rust(list(positions), learner, opponent_policy=opponent,
                                    learner_team=learner_team)

    def close(self) -> None:
        self._sets.clear()
