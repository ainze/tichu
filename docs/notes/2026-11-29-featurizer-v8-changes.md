# Featurizer v8: what was changed

- **Date:** 2026-11-29
- **Branch:** `claude/featurizer-v8-integration` (22 commits, 80 files, +4,942 / −566 against `main`), draft PR ainze/tichu#116
- **Decision record:** `docs/adr/0046-featurizer-v8-non-additive-seat-relative.md`. Tracking issue: ainze/tichu#115
- **For the client and for adapters:** `docs/handoffs/2026-11-15-featurizer-v8-client-and-adapter.md`

This note lists what was actually changed. The reasons are in ADR-0046.

## 1. The Feature Vector

v7 is 824 dims. v8 is **965 dims** and is **not additive**: no prefix of a v8 vector matches a v7 one.

| Change | Sections | Dims |
|---|---|---|
| Re-indexed to Seat-Relative Encoding (me, next, partner, previous) | `hand_sizes`, `round_points`, `out_order`, `tichu_callers`, `grand_tichu_callers`, `trick_passes` | 0 |
| Renamed and re-indexed | `current_player` → `seat_to_act` (Seat To Act). Slot "me" on an ordinary turn, another slot in a Bomb Window poll, always "me" at the Grand Tichu decision | 0 |
| New meaning | `team_scores`: (my team, their team) game score at round start, divided by 1,000. It used to be this round's points by absolute team | 0 |
| Added | `schupfen_given`: 3 directions [to_next, to_partner, to_previous] × 56 cards, directly after `schupfen_received`. Stays set for the whole round | +168 |
| Removed | `declined_top` (18), `lead_summary` (6), `pass_pressure` (3). Each is an exact function of a section that stays, proven by a test | −27 |

Everything else keeps its v7 content and order. The full list with offsets is in section 2.6 of the handoff.

A property test pins the encoding: rotating all four seats of a position leaves the vector unchanged.

## 2. Training rows (v8 Riders)

These change what the rows contain, not the layout.

- **Game score in rows (#104).** BC replay starts each round at the game's running total instead of (0, 0).
- **Schupfen rows (#105).** They carry Tichu calls made before the exchange, taken from the non-starter calls in the log header. Starter calls are excluded.
- **Grand Tichu rows (#103).** They carry the callers that declared earlier, in log-line order. A caller sees the callers listed before its own line. A non-caller is placed at a seeded random slot in that order and sees the callers before it. The simpler rule "a non-caller sees all callers" was rejected because it leaks the label.

## 3. Engine and state

- `PrivateState.schupfen_given`, filled by `GameState.private_view`.
- `PublicState.scores_at_round_start` owns the score arithmetic (game score minus this round's points).
- `grand_tichu_decision_state` builds the Grand Tichu view in one place.
- New `tichu_engine/seat_rotation.py` (`rotate_private` and helpers), used by the property test.

## 4. Serving

- **One new wire field:** `private_state.schupfen_given`. Optional; a missing field decodes as "gave nothing".
- **Scores on the wire** are read as the round-start game total; the codec adds this round's points on decode.
- **`require_v8` strict mode**, off by default (`serve --require-v8`, reported as `requires_v8` on `GET /health`). With it on, a request after the exchange without a full `schupfen_given` gets HTTP 400.
- `MLAgent` no longer overrides the score with round-local points for a v8 net, and its seat-dependent rules (Grand Tichu partner rule, own-call mask, schupfen caller lookup) follow the relative encoding.

## 5. Older Checkpoints

- `featurizer_v7_frozen.py` is a frozen copy of the v7 featurizer, pinned by golden vectors.
- `featurizer_versions.py` is the one owner of version → module, widths and per-version behaviour.
- For a pre-v8 net, `MLAgent` keeps the v7 behaviour: `current_player` pinned to 0 at Grand Tichu and round-local scores.
- Opponent files are stamped with a featurizer version and checked at load. An `extra_opponents` entry can be `featurizer: v7` with `rollout: false`, which makes it a gate-only opponent.
- Net Widening and the v6-View Prefix stop at v7. The prefix test for v7 was removed.

## 6. Materialise pipeline

- `parse_bsw --bundle-tasks bc,calls,schupfen --skip-forced-play` writes all three bundles in one pass and drops forced play rows.
- `bc/durable_io.py`: appends retry for up to 6 hours on a storage error and never leave a half-written chunk.
- `--bundle-resume` and `--game-ids-file` continue an interrupted run; a resumed bundle is byte-identical to an uninterrupted one (tested).

## 7. Evaluation code

`drift_human.py`, `move_prediction.py` and `play_full.py` replay with the round-start game score instead of 0–0. `cross_version_tournament` and the greedy gate select the featurizer per agent.

## 8. Experiments and data

| Item | Result |
|---|---|
| `schupfen_given` pre-check (#102), 2026-11-15 | No effect on play (−1.12% relative NLL vs placebo −0.99%). Helps the Tichu call (+2.76% vs placebo −0.68%, all 3 seeds). Included by decision |
| Cleanup check | `declined_top` equals the max over `declined_ctx` on 42,332 states, zero counterexamples |
| Grand Tichu log order (#103) | Not a seat sort: 3,558 multi-caller rounds, 50.4% ascending |
| v8 corpus, done 2026-11-29 | `D:\tichu\data\materialised_full_v8`: play 756,790,988, wish 21,496,993, dragon give 19,903,608, Tichu call 88,407,202, Grand Tichu call 88,538,836, schupfen 88,538,836 rows. 99.23% of rounds replay |
| v8 BC | `configs/bc_full_corpus_v8_memmap.yaml`, the v7 recipe unchanged. Launched 2026-11-29 10:44; at 15:28 it was at step 517,133 of about 779,000 and still running |

## 9. Documents

- ADR-0046 (status still Proposed).
- `GLOSSARY.md`: Seat-Relative Encoding, Seat To Act, v8 Rider; the v6-View Prefix entry corrected.
- The client and adapter handoff, final for the layout.

## 10. Not done yet

- Schupfen, Tichu-call and Grand-Tichu-call nets on the new bundles.
- Rider acceptance checks (#105, #103).
- Co-train from the v8 BC, then the ship A/B against the served bot.
- The server cannot pick a featurizer per export: built from this branch it cannot serve the v7 export. This is why the PR is a draft.
- The tichu-nuxt client does not send `schupfen_given` yet; the handoff has not been sent.
- Game-level reward (#114) and the bot's own pre-schupfen Tichu decision (#106) are separate work.
