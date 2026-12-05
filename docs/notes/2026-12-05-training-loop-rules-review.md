# Training-loop rules review (2026-12-05)

Full review of the rules as trained (engine + co-train rollout + BC replay) against the
official rulebook (`documentation/98-tichu-rulebook.pdf`, incl. its FAQ), the served path
(`tichu_inference`), and the website engine (`tichu-nuxt` main checkout, `server/games/tichu`).
Read-only review; nothing in the code was changed.

Evidence labels: **[script]** reproduced by a script; **[read]** read in code by me;
**[agent]** from one subagent's reading only, not re-checked.

## TL;DR

- The **engine is rule-correct** on everything checked except bomb timing. Enumeration
  matches an independent brute-force oracle on 120 hands; 1,500 fuzzed rounds (random
  play, random out-of-turn bombs) kept card conservation, terminated, and summed to
  100 card points (200 on a double victory) ± call bonuses.
- The recurring problem is **not the rules engine but the glue**: three train/serve skews
  and one BC leak. Their strength impact is **unmeasured** (sizing steps below).
  1. **A Tichu call wipes every seat's schupfen features for the rest of the round** in
     co-train, the gate and `play_full` A/Bs. Serving always sends them. Since 2026-06-16 (v6).
  2. **Bomb Window trunk mask differs by the Pass bit**: the rollout includes Pass, while BC,
     the gate (MLAgent) and serving exclude it.
  3. **BC replay shows every Tichu call of the round from the round start**, before it is made.
- The **website** has its own deviations: bots get bomb polls only when a human is next,
  framed as their own turn; and it does not give away a Dragon-won last trick (the rulebook
  FAQ says it must, as Python does).

## 1. Train ↔ gate/serve skews (highest priority)

| # | Finding | Evidence | Where | Effect |
|---|---|---|---|---|
| S1 | A Tichu call rebuilds the state as `GameState(hands, public)`, dropping `schupfen_received`. `schupfen_given` is derived from it, so both go to `None` for **all four seats** for the rest of the round. | [script] | `ppo/rollout.py:555`, `tichu_eval/play_full.py:348` (`_with_callers`; also used by `drift_human`, `pmcpa`, `blunder_miner`, `full_state_value`) | Every co-train and gate decision after any Tichu call has 336 dims zeroed. Serving populates them. Every v6–v8 lineage, every promotion gate and every ship A/B (incl. iter-12160's +3.2) was measured in the wiped condition. Grand injection is safe (it runs before the exchange). |
| S2 | At a Bomb Window, the trunk legal mask is {bombs + Pass} in the rollout but {bombs} in `action_space.legal_mask`. | [script] | rollout `ppo/policy.py:73-80`; serve/gate `ml_agent.py:98-119` → `action_space.py:539-548`; BC `bc/dataset.py:371` | The learner's window steps (and their KL anchor) use an input BC, the gate and serving never present. Sampling is over the same legal set; only the trunk input differs. ADR-0045 §1 says "{Pass + bombs}", so the ADR and the serving code disagree. |
| S3 | BC replay starts each round with the round's final `tichu_callers` / `grand_tichu_callers`; calls are pass-through, not stepped. | [read] | `bsw/replay.py:320-336`; `bc/call_emit.py:145` documents it | BC play rows see a seat flagged as a Tichu caller before it has called; the call head masks only its own bit. This shapes every lineage's KL anchor. The window is small (a call happens at the caller's first play), but it covers exactly the early-round rows. |
| S4 | Co-train always starts at 0-0. The v8 `team_scores` feature is the game score; serving sends real scores. | [read] | `full_position_pool.py:68`, `rollout.py:486` | RL never conditions on the score (known, open). |
| S5 | The serving codec silently defaults missing `round_points_by_player`, `played_cards_by_player`, `lead_summary`, `pass_stats` to zero, and `require_v8` is off in the served config. | [agent] | `codec.py:296,313-328`; `configs/serve_cotrain_v8_iter12160.yaml` | A client omission is invisible. v8 still reads lead/pass stats. |
| S6 | Serving does not force `current_player = player` for v8 at Schupfen, Wish, Dragon give or Grand; training always has seat-to-act = me there. | [agent] | `ml_agent.py:316` | Safe only if the client sends it right; this is the same shape as the old Schupfen skew. |
| S7 | The served iter-12160 Dragon head was never co-trained (`cotrain_dragon` came after the export). | [agent] | a364065 | Its Dragon gives are BC/RuleAgent-quality. |
| S8 | `documentation/INFERENCE_API.md` is stale and wrong: it documents v5/224 dims, `leader` = "seat that leads", `passes` = "this trick", cumulative `scores`, and `as_rank` 2..14. | [agent] | — | This doc wording is the root of the earlier starter-as-leader bug. |

## 2. Engine vs official rulebook

| # | Rule (rulebook FAQ) | Engine | Training contract (ADR-0045) |
|---|---|---|---|
| E1 | "When 3 players pass in turn order, any player may bomb before the trick is considered over." | **Not modelled**: the trick resolves inside `step()` on the final pass (`engine.py:755-759`). | Not offered. |
| E2 | "You may bomb your own trick." | Allowed (`legal_bomb_interrupts` excludes only the current player; [script]). | Not offered: `bomb_window_queue` excludes the actor. |
| E3 | Bombs only "on a card combination on the table" (not on an empty trick or the Dog). | **Allows empty-trick pre-empt bombs** (`legality.py:201-202`, "BSW parity"). | Never offered (`legality.py:217`). Serving accepts them. **Issue #110 is wrong to call these legal.** |
| E4 | Before his turn, the player to act may bomb out of turn *without* fulfilling the wish. | Engine allows a BombInterrupt only for non-current seats. | The seat to act is excluded from windows, so under an active wish it can never use this escape. |
| E5 | Tichu any time before the first card (incl. before schupfen). | n/a (calls are injected) | Asked only at the first non-Pass play (ADR-0018, deliberate). The partner-signal value of an early call is never learned. |
| E6 | Engine latent: `step()` does not check `pending_decision` for a `BombInterrupt`, so a bomb during a pending Dragon give or wish would overwrite it. No driver reaches this. | [read] `engine.py:56-59` | — |
| E7 | Phoenix single on the Mahjong (`as_rank` 1.5 → 1) is not in the action catalogue: it is dropped from the mask (legal but unreachable). | [agent] `action_space.py:380-383` | Consistent between rollout and serving. |

Verified correct against the rulebook:
- **Combinations:** all types, Phoenix rules, 3333+Phoenix rejected, straight flush is always a bomb, Mahjong=1 in straights.
- **Beating:** Phoenix single 1.5 on a lead or top+0.5 when following, never over the Dragon.
- **Wish on turn:** forced including a bomb or Phoenix straight; a Phoenix stand-in doesn't count; cleared on a natural fulfilment.
- **Passing:** a passer may re-enter after a new play.
- **Who leads:** when the trick winner is out, the next active seat; the Dog goes to the partner, or to the partner's right if the partner is out.
- **Dragon give:** includes the round's last trick; the winner decides even after going out.
- **Round end:** at 3 out; a double victory ends it immediately for 200.
- **Scoring:** the tailender's hand goes to the opponents and their tricks to first-out; Tichu ±100, Grand ±200.
- **Schupfen:** directions correct; the Mahjong holder leads after the exchange.

Not covered by my scripts:
- The oracle checks **enumeration only**, not `_beats` or the follow/wish filters (those were checked by reading).
- The fuzzer checks totals, not **who** receives points (the tailender transfer and Dragon recipient were checked by reading).

## 3. Website (tichu-nuxt main) vs training

The deployed branch is unconfirmed: `arena/*` branches carry a different Bomb Window contract.

| # | Finding | Evidence |
|---|---|---|
| W1 | Bots are bomb-polled only when the next actor is human or there is none. The poll is in absolute seat order, runs after Passes too, and includes the trick owner. Training asks after every Play, in turn order from the player, excluding the player and the next seat. | [read] `match-runner.ts:669-794` |
| W2 | The poll is "framed to the service as the seat's own turn" (`currentPlayer: seat`). The model therefore sees an on-turn state with a full follow mask (wish-filtered, possibly without Pass), and any non-bomb answer is a silent decline. | [read] `server/bot/client.ts:186-213` |
| W3 | **Dragon on the round's last trick is credited to the Dragon's team, with no give.** The rulebook FAQ says it "is still given away if won by the Dragon" (Python is right). This is a website scoring bug. | [read] `apply.ts:866-881` |
| W4 | An out-of-turn bomb containing the wished rank clears the wish in Python but not on the website. The rulebook ("the wish remains in force until someone fulfils it") is ambiguous: **decision needed**. | [agent] `apply.ts:394`, `engine.py:694` |
| W5 | The website lets humans call Tichu any time (incl. the grand window and schupfen), and runs to 1000 points. Bots are offered calls only at their first on-turn play, re-decide the play after calling, and are asked Grand by all seats. | [agent] |

## 4. Plan

### Step 0 — size what we have (no retraining)
1. **S1 size.** Take the share of rounds with at least one Tichu call (drift benchmark), then run a paired `play_full` A/B of the iter-12160 champion vs. itself, with and without the wipe. That says whether the +3.2 ship number holds under serving conditions.
2. **S2 size.** On a snapshot of window decisions, count how often the Pass-vs-bomb argmax flips with the Pass bit on vs. off. That decides which side to change (rollout to match BC/serving, or all to match ADR-0045).
3. **S3 size.** Using the call positions in the replay stream, count the BC play rows that see a call before it was made.
4. **E3 in BC.** Count the BSW bomb interrupts on an empty trick and inspect a few. If they are replay mis-syncs, they are rule-violating BC labels.

### Step 1 — point fixes (each test-first, one PR each)
1. **S1 — FIXED (2026-12-05, uncommitted):** `_maybe_solicit_tichu`, `_inject_callers` and `_with_callers` now use `dataclasses.replace(state, public=...)`; regression tests `test_tichu_call_keeps_every_seats_schupfen_provenance` in `tests/training/ppo/test_rollout.py` and `tests/eval/test_play_full.py`. This changes the game for the paused v8 run: re-baseline the champion afterwards.
2. **S2:** a single mask function shared by the rollout, BC and MLAgent, following the result of 0.2.
3. **S3:** step calls in the replay at their logged position (or strip `tichu_callers` until the call), then re-materialise at the next featurizer bump.
4. **S5/S6:** turn on strict codec validation (no silent zeros, `require_v8` on), and have the server force `current_player = player` for Schupfen, Wish, Dragon and Grand.
5. **E6:** reject a `BombInterrupt` while a decision is pending. **E3:** disallow empty-trick bombs outside BSW replay (behind a replay-only flag).
6. **W3** (tichu-nuxt): give the Dragon on the last trick. **W4:** decide the wish rule and align both engines. **W1/W2:** ship the honest Bomb Window poll that ADR-0045 §8 already requires before serving a window-trained model.
7. **S8:** rewrite `INFERENCE_API.md` from the codec (v8 fields, leader = current winner, round-start scores).

### Step 2 — the structural fix (prevents the next mismatch)
A **parity harness** in CI:
- **Recorded games.** Replay recorded website games (the arena log / match replay) through the Python engine, asserting at every step: identical legal sets, identical trick/leader/pending state, identical final scores.
- **Wire vs engine state.** At every decision, assert that `featurize(decode(wire_state)) == featurize(engine.private_view(seat))`.
- **Driver states.** For a few hundred seeded rounds, assert that the state any driver (rollout, `play_full`, gate) hands the featurizer equals the engine's own `private_view`. This would have caught S1, the starter-as-leader bug, `team_scores`, and the Schupfen `current_player` skew.

### Step 3 — training improvements (after fixes and a re-baseline)
- **Re-baseline first.** S1 and S2 corrupt the gate's view, so past "flat" verdicts near the margin may move. This is the same lesson as the gate CI bug.
- **Score-aware starts.** Seed `start_scores` from a realistic game-score distribution, and optionally a game-level reward (win probability to 1000). The feature already exists; co-train never exercises it.
- **Greedy vs. sampling opponents.** The learner best-responds to sampling opponents but is scored greedy. Try greedy or low-temperature opponents and partner in the rollout.
- **Co-train the Dragon head before the next export (S7),** and make the dead `ppo.pbrs` config key fail loudly instead of being ignored.
- **Bomb timing (E1/E2/E4)** only if BSW shows humans use those moments. #110's probe of the extra after-Pass and empty-trick windows already found no gap, and E1 (after the final pass) needs an engine change before it can be probed at all.
- **Not re-proposed** (closed with evidence): call heads, PBRS, pMCPA, piKL, vine, from-random, belief EV, trunk capacity.

## Artifacts
- **Combination oracle (enumeration only):** `oracle_combos.py`, in the session scratchpad.
- **Round fuzzer:** `fuzz_rounds.py`.
- **S1 reproduction:** `check_schupfen_drop.py`.
