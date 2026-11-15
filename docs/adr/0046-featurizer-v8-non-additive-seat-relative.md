# ADR-0046: Featurizer v8 — non-additive, Seat-Relative Encoding

- **Status:** Proposed. Scope agreed in the grilling session of 2026-11-14; the exact layout freezes once the two remaining gates in §7 are in. Not yet built.
- **Date:** 2026-11-15
- **Overturns** the additive rule of [ADR-0044](0044-featurizer-v7-rich-history-legal-mask-forced-row-drop.md) §1 (`featurize(...)[:591]` byte-identical to v6) for v8 and later.
- **Related:** [ADR-0038](0038-featurizer-v6-played-by-and-schupfen-received.md) (relative-seat planes, `schupfen_received`), [ADR-0045](0045-interrupt-cotrain-bomb-windows-always-on.md) (Bomb Windows, kept on), [ADR-0018](0018-tichu-call-featurises-at-first-non-pass-play.md) (Tichu call timing), [ADR-0025](0025-full-strength-tournament-is-the-only-variant-and-includes-calls.md) (Grand Tichu asked in seat order). Issues: #101, #102, #103, #104, #105.

## Context

Since v6 the newer sections are ordered from the acting seat's point of view, but eight v4-era sections are still indexed by absolute seat (`hand_sizes`, `team_scores`, `round_points`, `out_order`, `tichu_callers`, `grand_tichu_callers`, `current_player`, `trick_passes`). The net therefore learns seat symmetry from data, and only approximately: an external replay that rotated seats flipped 1.2% of real choices, all near-ties. Averaging over the four rotations at inference is EV-neutral (+0.80 per round, 95% CI [−0.30, +1.97], 20,000 deals), so seat dependence is not where strength is lost. It is, however, the encoding behind two shipped train/serve skews (the schupfen `current_player=0` pin, worth +4.03; the Grand Tichu pin still in the code).

Re-indexing those sections cannot be an append. v7's additive rule existed to keep v6 Checkpoints playable; in the code that is done by **Net Widening** (zero-initialised new columns), not by a prefix slice, and widening only works for appended columns. A seat-relative re-index permutes inputs per acting seat, which no fixed weight surgery reproduces.

## Decision

1. **v8 is non-additive.** Every per-seat section uses **Seat-Relative Encoding** (me, next, partner, previous; teams as mine, theirs). No prefix of a v8 Feature Vector reproduces a v6 or v7 one. Pinned by a property test: rotating all four seats of a `PrivateState` leaves its Feature Vector unchanged.
2. **`current_player` becomes Seat To Act**, a relative one-hot. It is "me" on an ordinary turn and another seat in a Bomb Window poll, which makes that poll distinguishable without touching `phase`. At the Grand Tichu decision it is always "me", which removes the pinned-seat input there.
3. **Game score.** `team_scores` carries the game-cumulative score at round start as (mine, theirs) / 1000, with no derived inputs. BC rounds are replayed with the running total summed from the earlier rounds of the same game. The round-local override in `MLAgent` is removed when a v8 Checkpoint ships. The game-level reward is a separate piece of work and is not part of v8.
4. **`schupfen_given[3][56]`**, self-only, ordered [to_next, to_partner, to_previous], set for the whole round (not cleared when a given card is played). Enters only if its pre-check beats an equal-width placebo after early stopping.
5. **Bounded cleanup.** A section is dropped only if a test proves it is a deterministic function of sections that stay. `lead_summary` and `pass_pressure` are exact copies of values in `lead_profile` and `pressure_profile` and go. `declined_top` goes too: it equals the maximum over the three contexts in `declined_ctx` by construction (one writer, `_fold_decision`, updates both with the same rank) and held on 42,332 states of random play with zero counterexamples. That is 27 dims, leaving 797 before `schupfen_given`. Nothing else is reordered or renamed beyond what point 1 requires.
6. **v8 Riders** (training rows change, layout does not): schupfen rows carry a partner's pre-schupfen Tichu call, from non-starter header calls only (#105); Grand Tichu rows carry the callers that declared earlier (#103), in the order of the `Grosses Tichu` lines in the raw log. That order is not a seat sort (3,558 multi-caller rounds: 50.4% ascending, every seat pair near 50/50), so it plausibly reflects declaration order; that it truly is timing is not proven.
7. **Two gates before any materialise:** the #102 pre-check and the #104 pre-check (the encoding goes in even on a weak result, since the section is dead weight today). The #103 raw-log check and the cleanup check were run on 2026-11-15 and are folded into points 5 and 6.
8. **Training.** Fresh BC on the v8 corpus, then co-train from that BC, with Bomb Windows on. The Legal-Mask Trunk Input, the forced-row drop and the trunk size carry over from v7 unchanged. No warm start from v7 weights.
9. **Older Checkpoints are gate-only.** A frozen v7 featurizer is added and injected into `MLAgent` for the promotion gate and eval. The v8 rollout league holds v8 nets only. Gate opponents are the served export and the best Interrupt Cotrain champion; `cpfix3328` and iter-26880 retire. Opponent files are stamped with a featurizer version and checked at load.
10. **Ship bar.** Paired, seat-swapped A/B against whatever is served when v8 finishes: ship if not worse (95% CI lower bound above about −1 point per round). A CI-clean win is not required.

## Considered options

- **Append relative copies, keep the absolute sections.** Preserves widening and the prefix. Rejected: the seat-dependent inputs stay in the vector, so the net can still key on them, and the skew class of point 2 stays possible.
- **Rotation averaging at inference** (`ml_rotavg`). Exactly seat-invariant with no retrain. Rejected as the fix: four forward passes per decision, and it does nothing for training-data efficiency or the pinned-seat skews.
- **Distil the v7 champion into a v8-shaped net** instead of fresh BC. Rejected: a new, unproven pipeline step.
- **Require a CI-clean win to ship.** Rejected: the encoding measured EV-neutral and the riders are correctness fixes that bot-vs-bot play cannot reward, so a neutral result would block fixes that matter against humans.

## Consequences

- **Every pre-v8 Checkpoint loses its cheap path.** Net Widening and the v6-View Prefix stop at v7. Anything older that must keep playing does so through the frozen v7 featurizer, in the gate and eval only.
- **The v8 co-train repeats the v7 run's iterations** before it can be compared with the served bot; nothing is inherited from the v7 champion's weights.
- **One new wire field**, `private_state.schupfen_given`. The server gets a `require_v8` strict mode (off by default) so a client that omits the field is rejected instead of silently featurized as zeros. Built only if point 4's pre-check passes.
- **External adapters that build the input vector themselves must be rewritten**, not extended. See `docs/handoffs/2026-11-15-featurizer-v8-client-and-adapter.md`.
- **Seat-dependent code outside the featurizer moves with it:** the Grand Tichu partner rule and the round-local score helper in `MLAgent`, the own-bit mask for `tichu_callers` in BC call rows, and the schupfen head's caller lookup through `current_player`.
- The pre-schupfen Tichu call as a decision of the bot's own (#106) is deferred until after v8 and needs its own call-row rebuild.
