# Handoff: featurizer v8 — what changes for the tichu-nuxt client and for external adapters

- **Status: provisional.** Part 1 (the wire) is final. Part 2 (the input-vector layout) has one item still open and will be reissued once when the layout is frozen. Do not build against the provisional dimensions in Part 2 before then.
- **Date:** 2026-11-15
- **Readers:** the tichu-nuxt client (Part 1 only), and Sean's adapter (Part 1, plus Part 2 if the adapter builds the network input itself).
- **Source of truth in the tichu repo:** ADR-0046 (`docs/adr/0046-featurizer-v8-non-additive-seat-relative.md`) and the tracking issue ainze/tichu#115.

## Summary

The served bot today is **v7**: an 824-number input vector per decision. **v8** is the next version. It is not served yet and will not be for some weeks (it needs a full retrain).

Three things change:

1. **Seat-relative inputs.** Every per-seat input is ordered from the acting seat's point of view (me, next, partner, previous). The network is no longer told its absolute seat number. This is internal to the server; the wire stays in absolute seats.
2. **The real game score is used.** The server currently throws the game score away and substitutes this round's points. v8 uses the score toward 1,000 as it stood at the start of the round.
3. **The cards a seat gave in the Schupfen** become an input. This is the only new field on the wire. It is still subject to a pre-check on our side; send it regardless.

What does **not** change: the endpoints, the request and response shapes, the action encoding, the Bomb Window polling contract, and every existing field.

## Part 1 — the wire (both readers)

### 1.1 New field: `private_state.schupfen_given`

| | |
|---|---|
| Location | `private_state.schupfen_given`, next to `private_state.schupfen_received` |
| Shape | Array of three entries, ordered **[to_next, to_partner, to_previous]** relative to `private_state.player` |
| Entry | One card, in the same card encoding as `schupfen_received`; `null` when not known |
| Before the exchange | `[null, null, null]` (the same rule as `schupfen_received`). This covers the Grand Tichu decision and the Schupfen decision itself |
| After the exchange | The three cards this seat passed, for **every** later request in the round. Do not clear an entry when the card is later played |
| Privacy | Self-only. Never include another seat's given cards |

"Next" is the seat that acts after this one in turn order (`(player + 1) % 4`), "partner" is `(player + 2) % 4`, "previous" is `(player + 3) % 4`.

Note the direction words differ between the two fields. `schupfen_received` is [**from**_next, **from**_partner, **from**_previous]; `schupfen_given` is [**to**_next, **to**_partner, **to**_previous].

**When to ship it:** now. The v7 server ignores fields it does not know, so sending `schupfen_given` to today's server is harmless. Shipping it early means v8 can be switched on without a coordinated client release.

**Strict mode later:** once a v8 model that uses this field is served, the server gets a `require_v8` switch. With it on, a request made after the exchange that has no `schupfen_given` is rejected with HTTP 400 instead of being silently treated as "gave nothing". It will be off until the client has shipped the field.

### 1.2 Existing fields that v8 starts relying on

None of these needs a change if the client behaves as our August request tape shows. Each needs a quick confirmation, because v8 makes a mistake here more costly.

| Field | What v8 needs | What we saw (tape of 2026-08-10) |
|---|---|---|
| `public.scores` | The **game** score toward 1,000 for teams (seats 0+2, seats 1+3), **as it stood at the start of the current round**. Not including points from the round in progress. The server now adds this round's points (`round_points_by_player`) on decode, so a client that sends totals already including the round in progress would have those points **counted twice** | Game totals such as [940, 460]. Please confirm they do not change during a round |
| `public.tichu_callers` on a **Schupfen** request | Any seat that has already called Tichu before the exchange must be listed | Non-empty in 3 of 36 Schupfen requests, so this appears to work |
| `public.grand_tichu_callers` at the **Grand Tichu** decision | The seats that declared before this seat was asked | Present |
| `public.trick.leader` | The seat **currently winning** the trick (it changes with each play), not the seat that started it | An earlier client build sent the starter. Please confirm this is fixed |
| `public.rich_history` | Present on every request | Present on all 379 taped requests |
| `public.current_player` | The true seat to act. In a Bomb Window poll it is **not** the polled seat | Honest polls, per the arena contract |
| `public.current_player` at a **Dragon give** | The seat that must decide the give: the trick winner, unless the winner has already gone out, in which case the next active seat (this is how the engine sets it) | Not checked on the tape |

### 1.3 Telling v7 and v8 servers apart

There is no version field in a request or response. `GET /health` returns `featurizer_version` (`"v7"` today, `"v8"` later). A client or adapter that sends every field described here works against both.

## Part 2 — the input vector (adapters that build it themselves)

If your adapter sends game state to our server or calls our Python package, stop here: Part 1 is everything you need.

If your adapter builds the network's input vector itself and runs our exported `.pt` files, v8 is a **rewrite of the mapping, not an extension**. No prefix of a v8 vector matches a v7 vector, so a v7 adapter cannot be reused by appending.

Each exported file is stamped with `featurizer_version` in its TorchScript extra files. Read it and select the mapping from it.

### 2.1 The seat-relative rule

For acting seat `me` and any seat `s`, the relative slot is `(s − me) mod 4`:

| Slot | Meaning |
|---|---|
| 0 | me |
| 1 | next |
| 2 | partner |
| 3 | previous |

"My team" is seats `me` and `me + 2`. The test we hold ourselves to: rotating all four seats of a position by any amount leaves the vector unchanged. An adapter can use the same test.

### 2.2 Sections that change

| Section | Dims | v7 | v8 |
|---|---|---|---|
| `hand_sizes` | 4 | By absolute seat | By relative slot |
| `team_scores` | 2 | (team of seats 0+2, team of seats 1+3), overwritten with round-local points | (**my team, their team**), the game score at round start, divided by 1,000 |
| `round_points` | 4 | By absolute seat | By relative slot |
| `out_order` | 16 | 4 finishing positions × absolute seat | 4 finishing positions × relative slot |
| `tichu_callers` | 4 | By absolute seat | By relative slot |
| `grand_tichu_callers` | 4 | By absolute seat | By relative slot |
| `current_player` | 4 | Absolute one-hot of the seat to act | Renamed **Seat To Act**: relative one-hot of the seat to act. Slot 0 on an ordinary turn; another slot in a Bomb Window poll. **Always slot 0 at the Grand Tichu decision** |
| `trick_passes` | 4 | By absolute seat | By relative slot |

### 2.3 Sections removed

All three are exact functions of sections that stay, so no information is lost.

| Section | Dims | Why it can go |
|---|---|---|
| `declined_top` | 18 | Equals the maximum over the three contexts in `declined_ctx`, per opponent and combination type |
| `lead_summary` | 6 | The same two values are the first two of `lead_profile` |
| `pass_pressure` | 3 | The same value is the first of `pressure_profile` |

### 2.4 Section added (pending our pre-check)

| Section | Dims | Content |
|---|---|---|
| `schupfen_given` | 168 | 3 directions [to_next, to_partner, to_previous] × 56 card slots, one-hot per given card. All zero before the exchange. Same card-slot mapping as `schupfen_received` |

### 2.5 Sections unchanged

`own_hand`, `mahjong_wish`, `phase`, `trick_top_combo`, `trick_leader`, `played_by`, `schupfen_received`, and the whole v7 history block (`declined_ctx`, `declined_count`, `declined_len`, `declined_bomb`, `declined_stakes`, `wish_void`, `wish_soft`, `lead_profile`, `pressure_profile`, `card_play_time`). These were already seat-relative or have no seat index.

### 2.6 Size and order — provisional

| | Dims |
|---|---|
| v7 | 824 |
| v8 without `schupfen_given` | 797 |
| v8 with `schupfen_given` | 965 |

The surviving sections keep their v7 order. The position of `schupfen_given` (proposed: directly after `schupfen_received`) and whether it exists at all are fixed at the freeze. **The reissued handoff will carry the final ordered section list with offsets.**

The legal-action mask, which the policy network also takes as an input, is unchanged.

### 2.7 Behaviour to expect from a v8 bot

- It is seat-invariant: the same position rotated to another seat gives the same choice. The roughly 1% of near-tie choices that flipped under seat rotation in the November replay check should stop flipping.
- Its Schupfen pass reacts to a partner who called Tichu before the exchange.
- Its Grand Tichu call sees who declared earlier.
- Its choices can depend on the game score. A replay harness must supply the true round-start score, or results will not match.

## Still open on our side

- The pre-check that decides whether `schupfen_given` is used (ainze/tichu#102).
- The layout freeze, after which this document is reissued once.
- One thing we could not determine: how Sean's adapter consumes the bot (sends state, or builds the vector). Part 2 is written for the second case and can be ignored in the first.

## Checklist

**tichu-nuxt**

- [ ] Send `private_state.schupfen_given` as specified in 1.1.
- [ ] Confirm the six behaviours in 1.2 against the current build.

**Sean's adapter**

- [ ] Supply `schupfen_given` and the round-start game score in the state you feed the bot.
- [ ] If you build the vector yourself: plan the v8 mapping from Part 2, select it by the stamped `featurizer_version`, and wait for the reissued handoff before fixing offsets.
