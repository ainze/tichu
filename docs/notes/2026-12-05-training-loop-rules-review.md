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
  and one BC leak. Step 0 sized them (section 4): all three are small for the current
  champion. The one sizable data problem is E1, below.
  1. **A Tichu call wipes every seat's schupfen features for the rest of the round** in
     co-train, the gate and `play_full` A/Bs. Serving always sends them. Since 2026-06-16 (v6).
     *Fixed (82793b8).*
  2. **Bomb Window trunk mask differs by the Pass bit**: the rollout includes Pass, while BC,
     the gate (MLAgent) and serving exclude it. *Fixed (2026-12-05, step 1.2).*
  3. **BC replay shows every Tichu call of the round from the round start**, before it is made.
     *Fixed in the replay (2026-12-05, step 1.3); the corpus needs re-materialising.*
- The **website** has its own deviations: bots get bomb polls only when a human is next,
  framed as their own turn; and it does not give away a Dragon-won last trick (the rulebook
  FAQ says it must, as Python does).
- **Bombs after the final pass (E1) are real and mis-replayed.** 42% of BSW out-of-turn bombs
  (133/319) land on an empty trick; every one inspected is a bomb right after the third pass,
  the moment the engine does not model. BC records them with the wrong trick winner, and
  training can never make this move. *Fixed (2026-12-05, ADR-0047, step 1.5).*

## 1. Train ↔ gate/serve skews (highest priority)

| # | Finding | Evidence | Where | Effect |
|---|---|---|---|---|
| S1 | A Tichu call rebuilds the state as `GameState(hands, public)`, dropping `schupfen_received`. `schupfen_given` is derived from it, so both go to `None` for **all four seats** for the rest of the round. | [script] | `ppo/rollout.py:555`, `tichu_eval/play_full.py:348` (`_with_callers`; also used by `drift_human`, `pmcpa`, `blunder_miner`, `full_state_value`) | Every co-train and gate decision after any Tichu call has 336 dims zeroed. Serving populates them. Every v6–v8 lineage, every promotion gate and every ship A/B (incl. iter-12160's +3.2) was measured in the wiped condition. Grand injection is safe (it runs before the exchange). **Fixed in 82793b8.** Sized: −0.20/round, CI [−2.60, +2.13] (step 0.1). |
| S2 | At a Bomb Window, the trunk legal mask is {bombs + Pass} in the rollout but {bombs} in `action_space.legal_mask`. | [script] | rollout `ppo/policy.py:73-80`; serve/gate `ml_agent.py:98-119` → `action_space.py:539-548`; BC `bc/dataset.py:371` | The learner's window steps (and their KL anchor) use an input BC, the gate and serving never present. Sampling is over the same legal set; only the trunk input differs. ADR-0045 §1 says "{Pass + bombs}", so the ADR and the serving code disagree. Sized: 0.72% of window decisions flip (step 0.2). **Fixed (step 1.2).** |
| S3 | BC replay starts each round with the round's final `tichu_callers` / `grand_tichu_callers`; calls are pass-through, not stepped. | [read] | `bsw/replay.py:320-336`; `bc/call_emit.py:145` documents it | BC play rows see a seat flagged as a Tichu caller before it has called; the call head masks only its own bit. This shapes every lineage's KL anchor. The window is small (a call happens at the caller's first play), but it covers exactly the early-round rows. Sized: 3.6% of BC play rows see a future call, 0.5% their own (step 0.3). **Fixed in the replay (step 1.3).** |
| S4 | Co-train always starts at 0-0. The v8 `team_scores` feature is the game score; serving sends real scores. | [read] | `full_position_pool.py:68`, `rollout.py:486` | RL never conditions on the score (known, open). |
| S5 | The serving codec silently defaults missing `round_points_by_player`, `played_cards_by_player`, `lead_summary`, `pass_stats` to zero, and `require_v8` is off in the served config. | [agent] | `codec.py:296,313-328`; `configs/serve_cotrain_v8_iter12160.yaml` | A client omission is invisible. v8 still reads lead/pass stats. **Fixed (step 1.4).** |
| S6 | Serving does not force `current_player = player` for v8 at Schupfen, Wish, Dragon give or Grand; training always has seat-to-act = me there. | [agent] | `ml_agent.py:316` | Safe only if the client sends it right; this is the same shape as the old Schupfen skew. **Fixed (step 1.4).** |
| S7 | The served iter-12160 Dragon head was never co-trained (`cotrain_dragon` came after the export). | [agent] | a364065 | Its Dragon gives are BC/RuleAgent-quality. |
| S8 | `documentation/INFERENCE_API.md` is stale and wrong: it documents v5/224 dims, `leader` = "seat that leads", `passes` = "this trick", cumulative `scores`, and `as_rank` 2..14. | [agent] | — | This doc wording is the root of the earlier starter-as-leader bug. **Fixed (step 1.7).** |

## 2. Engine vs official rulebook

| # | Rule (rulebook FAQ) | Engine | Training contract (ADR-0045) |
|---|---|---|---|
| E1 | "When 3 players pass in turn order, any player may bomb before the trick is considered over." | **Not modelled**: the trick resolves inside `step()` on the final pass (`engine.py:755-759`). BSW players use it: 42% of BSW out-of-turn bombs (step 0.4). **Fixed: `engine.final_pass_window` (ADR-0047).** | **Offered** via `BombWindows` in every driver (ADR-0047). |
| E2 | "You may bomb your own trick." | Allowed (`legal_bomb_interrupts` excludes only the current player; [script]). | Not offered: `bomb_window_queue` excludes the actor. |
| E3 | Bombs only "on a card combination on the table" (not on an empty trick or the Dog). | **Allows empty-trick pre-empt bombs** (`legality.py:201-202`, "BSW parity"). | Never offered (`legality.py:217`). Serving accepts them. **Issue #110 is wrong to call these legal.** In BSW these are E1 bombs, not pre-empts (step 0.4). **Fixed: no bombs onto an empty trick (ADR-0047).** |
| E4 | Before his turn, the player to act may bomb out of turn *without* fulfilling the wish. | Engine allows a BombInterrupt only for non-current seats. | The seat to act is excluded from windows, so under an active wish it can never use this escape. |
| E5 | Tichu any time before the first card (incl. before schupfen). | n/a (calls are injected) | Asked only at the first non-Pass play (ADR-0018, deliberate). The partner-signal value of an early call is never learned. |
| E6 | Engine latent: `step()` does not check `pending_decision` for a `BombInterrupt`, so a bomb during a pending Dragon give or wish would overwrite it. No driver reaches this. | [read] `engine.py:56-59` | **Fixed (step 1.5):** `legal_bomb_interrupts` returns nothing while a decision is pending. |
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

### Step 0 results (2026-12-05)
1. **S1 — null for the champion.** iter-12160 against itself, serving view vs. pre-fix wiped
   view, 20,000 held-out deals seat-swapped (n=40,000): **−0.20/round, 95% CI [−2.60, +2.13]**;
   play part −0.04 [−1.12, +1.07], call bonus CI [−1.90, +1.55]. The champion was trained
   wiped, so it barely uses the post-call schupfen features: the +3.2 ship number holds under
   serving conditions. What a model trained *with* the features would gain is not measured;
   it needs a retrain. `scripts/run_schupfen_wipe_ab.py`, result in
   `data/runs/ab_schupfen_wipe_iter12160/result.json`.
2. **S2 — small.** iter-12160 self-play, 600 deals, 1,940 Bomb Window decisions: bomb rate
   2.53% with the served mask vs. 2.11% with the Pass bit; the bomb-or-Pass choice flips on
   **0.72%** of windows; mean |ΔP(Pass)| 0.0071. Recommendation: change the **rollout** to the
   bombs-only mask (matching BC, the gate and serving, which make up the anchor and the shipped
   model) and correct ADR-0045 §1. `scripts/probe_window_pass_bit.py`.
3. **S3 — small.** 1,500 BSW games (15,130 rounds, 844,440 play rows, 8,458 rounds with a
   Tichu call): **3.6%** of play rows see a call that has not happened yet, **0.5%** see their
   own. 18 rounds replay illegal. `scripts/probe_bsw_call_leak.py`.
4. **E3 → E1 — the largest finding.** 133 of 319 BSW bomb interrupts (42%) are on an empty
   trick. A 500-game classification put **all 37** found there immediately after the final pass
   of a trick (33 normal tricks, 4 Dragon tricks): the rulebook's "before the trick is
   considered over" moment (E1), not a rule violation. The replay keeps them but credits the
   trick to the pre-bomb winner, and for a Dragon trick synthesises a give to the left
   opponent, so those rounds' BC labels and scores are wrong. Training can never make the
   move. #110's "no gap from extra bomb moments" could not test this moment, so it does not
   cover E1.

### Step 1 — point fixes (each test-first, one PR each)
1. **S1 — FIXED (2026-12-05, commit 82793b8):** `_maybe_solicit_tichu`, `_inject_callers` and `_with_callers` now use `dataclasses.replace(state, public=...)`; regression tests `test_tichu_call_keeps_every_seats_schupfen_provenance` in `tests/training/ppo/test_rollout.py` and `tests/eval/test_play_full.py`. This changes the game for the paused v8 run: re-baseline the champion afterwards.
2. **S2 — FIXED (2026-12-05):** the rollout still samples over Pass + bombs at a Bomb Window, but the play trunk now gets the bombs-only served mask, in the rollout forward, the PPO re-forward and the KL anchor (`ppo.policy.trunk_play_masks`, carried as `NetBatch.trunk_masks` / `PPOBatch.trunk_masks`). ADR-0045 §1 and §4 corrected. Tests: `test_rollout_trunk_mask_matches_serving_at_every_play_decision` (rollout trunk == `MLAgent` trunk at every play decision, windows included), `test_build_batch_feeds_the_trunk_the_served_mask_at_bomb_windows`, `test_cotrain_reforward_reproduces_rollout_logprobs_at_bomb_windows`. Every other trunk-mask site (MLAgent, `check_cotrain`, `search_distill`, vine) already used the served mask. Like S1, this changes the input of the paused v8 learner (iter 17280, trained with the Pass bit at windows): re-baseline after resuming.
3. **S3 — FIXED in the replay (2026-12-05):** `bsw/replay.py` starts a round with only the Grand callers and the certain pre-exchange Tichu callers (`pre_schupfen_tichu_callers`), and adds each Tichu call at its place in the action stream. Test: `tests/training/bsw/test_replay_call_timing.py` (no state shows a call before it is made; replayed round scores still match the BSW log). Corpus check, 1,500 BSW games (`scripts/probe_bsw_call_leak.py`, pre-fix 82793b8 vs fixed): play rows whose state shows a call not yet made 30,226 → **0**; illegal rounds (18) and bomb counts identical (the score check in that probe compared cumulative scores and was not meaningful; with per-round scores, 14,986 of 15,112 rounds matched after S3 and before E1); one call in the sample is logged after the caller's first card (same in both). **The materialised BC corpus is unchanged until it is re-materialised** (at the next featurizer bump or BC retrain).
4. **S5/S6 — FIXED (2026-12-05).**
   - **S5:** strict mode (`require_v7`) now also requires `round_points_by_player`, `played_cards_by_player`, `declined_top_by_player`, `lead_summary_by_player` and `pass_stats_by_player`, not only `rich_history`; the lenient default is unchanged. `configs/serve_cotrain_v8_iter12160.yaml` turns `require_v7` and `require_v8` on: tichu-nuxt `main` (c69982e) expects v8 and sends all of these plus `schupfen_given` (checked in its `codec.ts` and `codec.test.ts`). Deploy the website build first, or every bot request is a 400. Tests: `test_strict_mode_rejects_a_payload_missing_a_v6_feature_field`, `test_strict_mode_accepts_a_complete_payload` in `tests/inference/test_codec.py`.
   - **S6:** `MLAgent` sets `current_player` to the deciding seat at Schupfen, Mahjong-Wish and Dragon give, and at Grand Tichu from v8 (pre-v8 nets keep their seat-0 pin), matching every training path. Tests: `tests/inference/test_ml_agent_seat_to_act.py`.
5. **E1 + E3 — FIXED (2026-12-05, [ADR-0047](../adr/0047-final-pass-bomb-window.md)).** Before a Pass that would close a trick is stepped, `engine.final_pass_window` gives the **closing state** (Pass recorded, trick open, turn back with the owner) and the seats with a beating bomb (all but the owner, from the passer's left). `tichu_engine.bomb_windows.BombWindows` runs these and the ADR-0045 windows for the rollout, `play_full_round`, `play_round` and the search resume. The BSW replay steps a bomb logged after a closing pass on that closing state. `legal_bomb_interrupts` no longer allows bombs onto an empty trick. Classification of the 133 BSW bombs first: 107 from a seat that passed earlier in the trick, 26 from the final passer, 0 from the owner; 12 on Dragon tricks (`scripts/probe_final_pass_bombs.py`); leaving the final passer out of the window makes 26 more rounds illegal, so those bombs are real. iter-12160 self-play, 400 deals: 468 closing windows, 39 bombs, no inference fallback. `RuleAgent` (easy difficulty, ML fallback) now answers an off-turn poll on an empty trick with Pass instead of crashing. Corpus check, 1,500 games: empty-trick bombs 133 → 0; rounds replaying to BSW's round score 14,986 → 15,034 of 15,112 (all 132 affected rounds now match, no other round changed); illegal rounds 18 → 18. Tests: `tests/engine/test_final_pass_window.py`, `tests/eval/test_final_pass_window_drivers.py` (play_full offers it, and play_full, play_round and the rollout score a scripted round identically), `tests/training/bsw/test_replay_final_pass_bomb.py` (fixture `data/final_pass_bomb.tch`, BSW game 23); three tests that pinned empty-trick pre-empts now pin the rulebook. BC re-materialise + retrain **LAUNCHED 2026-12-05 18:37**:
  - **What runs.** It runs detached via WMI from a pinned worktree, `.claude/worktrees/bc-rulesfix-20ef39f` (commit 20ef39f, with S1–S8, E1/E3 and E6). It is chained: first `parse_bsw` (tasks `bc,calls,schupfen`, `--skip-forced-play`) into `D:\tichu\data\materialised_full_v8`, which replaced the old bundle (deleted, with the user's OK), then `train_bc` with `configs/bc_full_corpus_v8_memmap.yaml` into `data/runs/bc_full_corpus_v8_rulesfix`. Logs and phase markers are in `data/materialise_v8_logs/run4/`.
  - **Smoke.** A 200-game smoke bundle ran through `train_bc` cleanly.
  - **Speed.** It started about 6× slower than run3 (around 3 games/s against 20) while a drift benchmark held all 12 cores, then recovered to about 20 games/s. ETA was about 34 h at 19:00, before BC training starts.
  - **Missing bundle.** Until the materialise finishes, `calls_full_corpus_v8*`, `schupfen_full_corpus_v8_resid`, `cotrain_v8*` and the BC config all point at a bundle that is not there.

Still open: re-baseline the paused v8 run, and the website must poll at the closing Pass (tichu-nuxt) before serving a model trained with it. **E6 — FIXED (2026-12-05):** `legal_bomb_interrupts` returns nothing while a Wish, Dragon give or Schupfen is pending, so `step` rejects such a bomb instead of overwriting the decision. Test: `tests/engine/test_bomb_during_pending.py`. The BSW replay is unaffected (same 18 illegal rounds on 1,500 games).
6. **W3** (tichu-nuxt): give the Dragon on the last trick. **W4:** decide the wish rule and align both engines. **W1/W2:** ship the honest Bomb Window poll that ADR-0045 §8 already requires before serving a window-trained model.
7. **S8 — FIXED (2026-12-05):** `documentation/INFERENCE_API.md` rewritten from `codec.py`, `app.py` and `ml_agent.py`: the v8 launch config and `/health` fields; every wire field incl. the v6 accumulators, `rich_history` and both Schupfen fields (names checked against `private_state_to_json`); `scores` = round-start game score; `leader` = current trick winner; `passes` = since the last play; Phoenix single `as_rank` = top + 0.5; strict modes; server-side seat-to-act pins; Tichu asked at the first non-Pass play (window bombs included); and the Bomb Window poll rules with the ADR-0047 closing-Pass window, no empty-trick and no pending-decision polls.

### Step 2 — the structural fix (prevents the next mismatch)

**Status (2026-12-05): the driver and wire legs are BUILT; the recorded-website-games leg needs a tichu-nuxt exporter.**
- **`tichu_eval.parity`** has three parts:
  - **Shadow engine.** The co-train rollout's decision stream is replayed on a shadow engine that uses engine primitives only and writes its own ask-order and Tichu-timing rules. Every decision's state must equal the shadow's.
  - **Net inputs.** The tensors the training nets were fed (taken by forward pre-hooks) must equal what `MLAgent` feeds the same nets for the shadow state after a strict JSON wire round trip.
  - **`play_full_round`** is checked through its `decision_observer`.
  - Forced plays, which serving answers without the net, are skipped and counted.
- **Tests** are in `tests/eval/test_parity.py` (12 tests, about 9 s):
  - **Green run.** Seed 11 at start scores 350–520 covers every decision kind, including a closing-Pass window.
  - **Planted bugs, each must turn the harness red:** S1, S2, the Schupfen seat pin, starter-as-leader on the wire, running scores on the wire, round-local `team_scores` at serving, the Grand state at 0–0, and a skipped Tichu ask.
- **Script.** `scripts/check_parity.py --rounds N` runs the long version. 200 rounds: 22,900 decisions checked (61 Bomb Windows, 8 of them at the closing Pass; 9,687 forced plays skipped), **0 mismatches**.
- **Wire leg.** `--wire FILE` checks request bodies a client sent: strict decode, `leader` = last player, hand and `hand_sizes` agree, played cards and `card_play_order` agree, 56 cards accounted for.
  - On `data/live_tape.txt` (10 Aug, the old client) it flags starter-as-leader in 107 bodies, and a missing v8 `schupfen_given` in 343 of 379.
  - Re-run it on a fresh tape from the current client.
- **New finding, fixed here.** The rollout and `play_full_round` built the Grand Tichu state at score 0–0. BC (`call_emit`) and serving use the round-start game score.
  - This is latent today: every co-train round starts at 0–0. It would have skewed score-aware starts (Step 3).
  - Both drivers now pass `start_scores`.
- **Still to do: recorded website games.** tichu-nuxt stores a seed and an action log per match (`server/games/tichu/replay.ts`). A small TS exporter is needed that dumps, per step: the four hands, the action and actor, the public state, and the `/act` body the bot client would send. Python can then replay it with `check_driver_events` and `check_wire_body`. That exporter belongs in the tichu-nuxt task.
  - Expected divergences until the website catches up: W1/W2 poll order and honesty, W3 last-trick Dragon, W4 wish clearing, and ADR-0047.

A **parity harness** in CI:
- **Recorded games.** Replay recorded website games (the arena log / match replay) through the Python engine, asserting at every step: identical legal sets, identical trick/leader/pending state, identical final scores.
- **Wire vs engine state.** At every decision, assert that `featurize(decode(wire_state)) == featurize(engine.private_view(seat))`.
- **Driver states.** For a few hundred seeded rounds, assert that the state any driver (rollout, `play_full`, gate) hands the featurizer equals the engine's own `private_view`. This would have caught S1, the starter-as-leader bug, `team_scores`, and the Schupfen `current_player` skew.

### Step 3 — training improvements (after fixes and a re-baseline)
- **Re-baseline first.** S1 and S2 corrupt the gate's view, so past "flat" verdicts near the margin may move. This is the same lesson as the gate CI bug.
- **Score-aware starts.** Seed `start_scores` from a realistic game-score distribution, and optionally a game-level reward (win probability to 1000). The feature already exists; co-train never exercises it.
- **Greedy vs. sampling opponents.** The learner best-responds to sampling opponents but is scored greedy. Try greedy or low-temperature opponents and partner in the rollout.
- **Co-train the Dragon head before the next export (S7),** and make the dead `ppo.pbrs` config key fail loudly instead of being ignored.
- **Bomb timing:** E1 is fixed (step 1.5). E2/E4 only if BSW shows humans use those moments; #110's probe of the extra after-Pass and empty-trick windows found no gap, but it could not see E1.
- **Not re-proposed** (closed with evidence): call heads, PBRS, pMCPA, piKL, vine, from-random, belief EV, trunk capacity.

## Artifacts
- **Combination oracle (enumeration only):** `oracle_combos.py`, in the session scratchpad.
- **Round fuzzer:** `fuzz_rounds.py`.
- **S1 reproduction:** `check_schupfen_drop.py`.
- **Step 0 sizing (in repo):** `scripts/run_schupfen_wipe_ab.py` (S1), `scripts/probe_window_pass_bit.py` (S2), `scripts/probe_bsw_call_leak.py` (S3, E3), `scripts/probe_final_pass_bombs.py` (E1/E3 classification and per-round score check). Outputs in `data/runs/ab_schupfen_wipe_iter12160/`.
