# Tichu Inference Service — API Contract

This is the spec a client (the tichu-nuxt website, a test harness) needs to drive the Tichu AI.

The service is **stateless**. It keeps no game between requests. The client runs the game, and asks for one decision at a time by sending the deciding seat's full view.

- **Source of truth.** Endpoints and settings: `rust/service/src/main.rs`. JSON shapes: `rust/core/src/wire.rs`. Decision routing: `rust/core/src/bot.rs`. Where this document and the code disagree, the code wins; please fix this document.
- **Launch:** the Docker image, see [rust/README.md](../rust/README.md) and [docs/deploy.md](../docs/deploy.md).
- **Model.** The service runs featurizer **v8** (965 dims, ADR-0046) only. Which export is live is in `model_id` on `/health`.
- **Base URL:** `http://<host>:8000`.

Settings are environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `TICHU_WEIGHTS` | `/app/weights.safetensors` | The four nets. |
| `TICHU_RANGES` | unset (the image sets it) | The ranges net Grandmaster deals its imagined hands with. Unset: uniform deals. |
| `TICHU_MODEL_ID` | unset | Name of the served export, reported in answers. |
| `TICHU_SEARCH_WORKERS` | one per core | Searches at once. |
| `TICHU_SEARCH_TIME_LIMIT` | `10` | Seconds, waiting for a worker included, before Grandmaster plays Master's move. |
| `TICHU_REQUIRE_V7`, `TICHU_REQUIRE_V8` | off (the image sets `1`) | `1` turns strict input on (§3.4). |
| `TICHU_API_TOKEN` | unset | When set, `/act`, `/call`, `/review` and `/metrics` answer `401` unless the request carries `Authorization: Bearer <token>`. `/health` stays open. |
| `PORT` | `8000` | |

---

## 1. Card encoding: integer id 0..55

Every card is an integer id:

```
Natural cards:  id = suit_index * 13 + (rank - 2)
  suit_index:  jade=0, sword=1, pagoda=2, star=3
  rank:        2..10 = pips, 11=Jack, 12=Queen, 13=King, 14=Ace

  jade   2..14 -> 0..12
  sword  2..14 -> 13..25
  pagoda 2..14 -> 26..38
  star   2..14 -> 39..51

Special cards:
  mahjong = 52   (the "1"; whoever holds it leads the first trick; may carry a wish)
  dog     = 53
  phoenix = 54
  dragon  = 55
```

There are exactly 56 cards. Card slot `i` in `rich_history.card_play_order` (§3.3) is the card with id `i`.

Teams are fixed: **team 0 = seats 0 and 2, team 1 = seats 1 and 3**. Partners sit across. "Next" is seat `+1 mod 4`.

---

## 2. Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET  | `/health`  | Liveness, Difficulties, model and versions, strict-mode flags |
| POST | `/act`     | One Play, Bomb Window, Mahjong-wish, Dragon-give or Schupfen decision |
| POST | `/call`    | Binary Tichu or Grand Tichu call decision |
| GET  | `/metrics` | Prometheus text (counters and latency) |
| POST | `/review`  | Game Review: the points a played move gave up against the best choices (ADR-0053) |

`difficulty` is one of `"easy" | "medium" | "hard" | "master" | "grandmaster"`. Any other value is a 400.

- `easy` is the rule-based baseline (ADR-0003). It serves legal `/act` moves and always declines `/call`.
- `medium`, `hard` and `master` are the same networks read at Skill Decile 3, 6 and 9 (ADR-0027). The co-train optimised decile 9 only.
- `grandmaster` is `master` plus Value Search (ADR-0049, ADR-0051). Only on-turn plays with a choice are searched; calls, the wish, the Dragon give, Schupfen and Bomb Window polls get Master's answer. Once two seats hold cards, the Endgame Solver (ADR-0052) answers plays, the wish and the Dragon give exactly; it needs `out_order`.

Every response carries an `X-Process-Time-Ms` header. Every error is a `400` with the body `{"detail": "..."}`, a body that is not JSON included.

### 2.1 `GET /health`

```json
{
  "status": "ok",
  "agents": ["easy", "grandmaster", "hard", "master", "medium"],
  "featurizer_version": "v8",
  "action_space_version": "v1",
  "model_id": "cotrain_v8_rulesfix_iter37376",
  "agent_models": {
    "easy": "rule",
    "medium": "cotrain_v8_rulesfix_iter37376",
    "hard": "cotrain_v8_rulesfix_iter37376",
    "master": "cotrain_v8_rulesfix_iter37376",
    "grandmaster": "cotrain_v8_rulesfix_iter37376+search256+ranges+endgame"
  },
  "requires_v7": true,
  "requires_v8": true,
  "ranges": true
}
```

`model_id`, and the `agent_models` other than `easy`, are `null` when `TICHU_MODEL_ID` is not set. `ranges` says whether Grandmaster deals its imagined hands with the ranges net.

A client should check `featurizer_version` at startup, so that a mismatch shows there and not in the middle of a game.

### 2.2 `POST /act`

```json
{ "difficulty": "master", "private_state": { ...PrivateState, §3... } }
```

Response `200`:

```json
{ "action": { "kind": "...", ... }, "action_index": null, "fallback_used": false, "search": null, "model_id": "..." }
```

- `action` is described in §4.
- `action_index` is always `null`.
- `fallback_used: true` means the model failed on this request, and the rule bot answered instead (§6).
- `search` is `null` when nothing was searched. For a searched Grandmaster play it is `"kept"` (the search agreed with Master), `"changed"` (it found a better move), `"timeout"` or `"error"` (both serve Master's move). A state whose card counts do not add up, such as one without `played_cards_by_player`, cannot be searched and always gives `"error"`.
- `model_id` names what answered, as in `agent_models` on `/health`.

The service works out the decision from the state you send (§5):

| `public.pending_decision` | `player` vs `public.current_player` | Decision |
|---|---|---|
| `schupfen` | any | Schupfen (card pass) |
| `mahjong_wish` | any | Wish |
| `dragon_give` | any | Dragon give |
| `null` | equal | On-turn Play |
| `null` | different | **Bomb Window** poll: answer is `Pass` or `BombInterrupt` (also when the owner of a Dragon trick is polled at the closing Pass, §5.1) |

For the three pending decisions the server treats `player` as the seat to act, as in training, so the `current_player` the client sends for these is ignored.

Errors, all `400`:

- unknown `difficulty`;
- missing `private_state`;
- malformed `private_state`, including a strict-mode rejection (§3.4) and a state without any legal move.

The `detail` field says which.

### 2.3 `POST /call`

Tichu and Grand Tichu calls are not engine actions, so they have their own endpoint. Ask at the moments in §5.

```json
{ "difficulty": "master", "kind": "grand", "private_state": { ...PrivateState... } }
```

`kind` is `"tichu"` or `"grand"`. Response `200`: `{ "call": true, "model_id": "..." }` (`true` means the AI calls).

Errors, all `400`:

- unknown `difficulty`;
- `kind` not `tichu` or `grand`;
- missing or malformed `private_state`, including strict mode;
- `kind: "grand"` with a hand that is not exactly 8 cards.

Server-side rules:

- **Partner's Grand.** A seat whose partner is already in `grand_tichu_callers` always declines Grand.
- **Seat to act.** For Grand, the server treats `player` as the seat to act, as in training (ADR-0046 point 2). For Tichu it uses the `current_player` you send.
- **Failures.** `easy` and any model error answer `"call": false`.

### 2.4 `GET /metrics`

Prometheus text:

- `tichu_requests_total{difficulty=...}`
- `tichu_fallback_total{difficulty=...}`
- `tichu_search_total{outcome=...}`: searched plays by outcome (`kept`, `changed`, `timeout`, `error`)
- `tichu_endgame_total{outcome=...}`: Decisions given to the Endgame Solver: `solved`, or `limit` when it gave up and the searched move stood
- `tichu_latency_p50_ms`, `_p95_ms`, `_p99_ms`: rolling window over the last 200 `/act` requests that were not searched
- `tichu_search_latency_p50_ms`, `_p95_ms`, `_p99_ms`: the same over the last 200 searched ones

### 2.5 `POST /review`

Game Review of one past decision (ADR-0053): an on-turn play, the Mahjong Wish, the Dragon gift, an out-of-turn bomb, the Schupfen, or a Tichu or Grand Tichu call. The played move and the policy's next choices are each played to the end of the round in the same imagined deals (ranges net when `TICHU_RANGES` is set), with the policy on all seats. Reviews run in their own pool (`TICHU_REVIEW_WORKERS`, default 1) and never take a Grandmaster search slot; `TICHU_REVIEW_TIME_LIMIT` (default 30 s, waiting included) bounds one.

```json
{
  "private_state": { "...": "as for /act, the seat that played" },
  "played": {"kind": "Pair", "cards": [10, 23]},
  "real_hands": [[...], [...], [...], [...]],
  "deals": 64,
  "alternatives": 3,
  "seed": 12345
}
```

- `played`, what the seat did; it must be legal here:
  - a play: `{"kind": "Pass"}` or a combination (section 4.1);
  - `{"kind": "MahjongWish", "rank": 2..14 or null}`; `{"kind": "DragonGive", "target": seat}`;
  - `{"kind": "BombInterrupt", "bomb": combination}`: an out-of-turn bomb, judged against not bombing then;
  - `{"kind": "SchupfenPass", "to_next": card, "to_partner": card, "to_previous": card}`: judged against the Schupfen net's pass and its variants (one card swapped for the next best); the other seats pass by the net, the deals are uniform;
  - `{"kind": "CallTichu", "call": bool}`: before the seat's first card; `false` reviews playing the first card without calling. Judged against the other answer;
  - `{"kind": "CallGrandTichu", "call": bool}`: on the first eight cards (`private_state` with an 8-card hand); the other six and every other hand are dealt uniformly, every Schupfen is the net's, no `real_hands`.
  Candidates come back in the same shapes (`policy_rank` 0 is the net's own answer).
- `real_hands` (optional): every seat's hand at the moment of the decision, card ids, seats numbered as in `private_state`. Each candidate is then also played once in the real deal. They must match `hand` and `hand_sizes`.
- `deals` 1 to 512 (default 64), `alternatives` 1 to 8 (default 3), `seed` (default: from the state, so the same request gives the same answer).

Answer:

```json
{
  "model_id": "<export>+review64+ranges",
  "deals": 64, "exact": false, "seed": 12345,
  "played": 0, "best": 2, "points_lost": 23.4,
  "candidates": [
    {"action": {...}, "policy_rank": 4, "mean": -12.5, "lead": 0.0, "t": 0.0, "wins": 0.0, "real": -40.0},
    {"action": {...}, "policy_rank": 0, "mean": 8.1, "lead": 20.6, "t": 3.1, "wins": 0.62, "real": 10.0}
  ],
  "likely": [[], [[3, 0.41], [55, 0.33], ...], [...], [...]]
}
```

The played move is always candidate 0. Points are the reviewed seat's team minus the other team's at the end of the round, Tichu bonuses and double wins included. `lead` is the mean gain over the played move paired by deal, `t` its t-statistic (`"inf"` when every deal agrees), `wins` the share of deals it scores more than the played move, `real` its result in the real deal or null; points are the round's result for the reviewed team (match score before the round left out). `best` indexes the highest `mean`; `points_lost` is its `lead`. `likely` gives per seat (numbered as in `private_state`, empty for the reviewed seat) each card held in at least 5% of the imagined deals and that share: the opponents' likely cards as the review saw them.

With two seats left nothing is hidden, and the Endgame Solver scores plays, Wishes, Dragon gifts and bombs instead (ADR-0056): `exact` is true, `deals` is 1, `model_id` ends in `+review+endgame`, and every `mean` is the round's result under best play by both sides, whatever `deals` asked for. An exactly best move is always among the candidates of an on-turn decision. This needs `out_order`; without it, or when the ending is too long to solve (about 3%), the play-outs above answer and `exact` is false.

Errors: `400` when the decision is not one of these with a choice, `played` is not legal, or the input is malformed; `503` when the review timed out.

---

## 3. `PrivateState` JSON

The deciding seat's view: its own hand and Schupfen cards (hidden information) plus the public state.

```json
{
  "player": 0,
  "hand": [0, 5, 13, 52],
  "schupfen_received": [17, 40, 3],
  "schupfen_given":    [9, 54, 22],
  "public": { ...PublicState, §3.1... }
}
```

| Field | Meaning |
|---|---|
| `player` | The seat this view belongs to (the AI seat asked), 0..3. |
| `hand` | Card ids this seat holds. |
| `schupfen_received` | v6. `[from_next, from_partner, from_previous]`: the card this seat received from each. All three `null` before the exchange resolves. |
| `schupfen_given` | v8. `[to_next, to_partner, to_previous]`: the card this seat passed to each. All three `null` before the exchange resolves. |

`player`, `hand` and `public` are required. The two Schupfen fields default to three `null`s; under `require_v8` see §3.4.

### 3.1 `PublicState`

```json
{
  "current_player": 0,
  "hand_sizes": [14, 14, 14, 14],
  "scores": [0, 0],
  "trick": { ...Trick, §3.2... },
  "mahjong_wish": null,
  "pending_decision": null,
  "round_points_by_player": [0, 0, 0, 0],
  "out_order": [],
  "tichu_callers": [],
  "grand_tichu_callers": [],
  "played_cards_by_player": [[], [], [], []],
  "declined_top_by_player": [[0,0,0,0,0,0], [0,0,0,0,0,0], [0,0,0,0,0,0], [0,0,0,0,0,0]],
  "lead_summary_by_player": [[0,0], [0,0], [0,0], [0,0]],
  "pass_stats_by_player":   [[0,0], [0,0], [0,0], [0,0]],
  "rich_history": { ...RichHistory, §3.3... }
}
```

All per-player arrays are indexed by **absolute seat** 0..3. The server re-orders them relative to the deciding seat.

**Required fields:**

| Field | Meaning |
|---|---|
| `current_player` | The seat to act, 0..3. For a Bomb Window poll this stays the real seat to act, **not** the polled seat (§5.1). |
| `hand_sizes` | Cards left per seat. |
| `scores` | `[team0, team1]`: the **game score at the start of this round**. This round's points are excluded (#104); the server adds them back from `round_points_by_player`. |
| `trick` | The current trick (§3.2). |

**Optional fields.** Each has a default, but under `require_v7` the v6 accumulators below are required (§3.4).

| Field | Default | Meaning |
|---|---|---|
| `mahjong_wish` | `null` | The active wished rank 2..14, or `null`. |
| `pending_decision` | `null` | `null` for a play or Bomb Window decision; otherwise §3.5. |
| `round_points_by_player` | zeros | Card points each seat has banked this round from won tricks and Dragon gifts. |
| `out_order` | `[]` | Seats that went out this round, in order. |
| `tichu_callers` | `[]` | Seats that called Tichu this round. |
| `grand_tichu_callers` | `[]` | Seats that called Grand Tichu this round. |
| `played_cards_by_player` | empty | v6. Card ids each seat has played this round. |
| `declined_top_by_player` | zeros | v6. Per seat, six values: the highest primary rank the seat passed on rather than beat. The order is Single, Pair, Triple, FullHouse, PairStep, Straight. `0` means never. Bombs are not counted. Featurizer v8 no longer reads it; only strict mode checks that it is there. |
| `lead_summary_by_player` | zeros | v6. Per seat `[tricks_led, lowest_single_lead_rank]`; the rank is `0` until the seat leads a single. |
| `pass_stats_by_player` | zeros | v6. Per seat `[n_passes, n_play_decisions]`. |
| `rich_history` | empty | v7. The Rich History Block (§3.3). |

All the accumulators are reset at the start of each round. The engine folds them in one place, `Public::record` in `rust/core/src/engine.rs`, as each decision resolves. A client must fold them exactly the same way; the one-line meanings in this table are not a spec.

### 3.2 `Trick`

```json
{
  "plays": [ { "player": 2, "combination": { ...Combination, §4.1... } } ],
  "leader": 2,
  "passes": [3]
}
```

| Field | Meaning |
|---|---|
| `plays` | Every play in this trick, oldest first, including bombs. |
| `leader` | The seat that **currently wins** the trick: the player of the last play. It is reassigned on every play, so it is **not** the seat that opened the trick. `null` on an empty trick. |
| `passes` | Seats that have passed since the last play. Every play clears it. |

An empty trick (a new lead) is `{ "plays": [], "leader": null, "passes": [] }`.

### 3.3 `rich_history` (v7, ADR-0044)

Every array is indexed by absolute seat, except `card_play_order`, which is indexed by card id. Raw integers; the server normalises them.

| Field | Shape | Meaning |
|---|---|---|
| `declined_ctx` | 4 × 18 | `[seat][type*3 + ctx]`: the highest primary rank declined for that intent type (order as in `declined_top_by_player`) in that context. Context, from the decliner's view: 0 = partner winning, 1 = opponent winning, 2 = no winner. |
| `declined_counts` | 4 × 6 | How many times the seat declined each intent type. |
| `declined_lengths` | 4 × 2 | The longest PairStep and the longest Straight the seat declined. |
| `declined_stake` | 4 | Card points in the richest trick the seat declined. |
| `declined_bomb` | 4 | How many times the seat declined to beat a bomb. |
| `wish_void` | 4 × 13 | `[seat][rank-2]` = 1 if the seat is **proven** void in that rank: it led a fresh trick under that active wish without fulfilling it. |
| `wish_soft` | 4 × 13 | `[seat][rank-2]` = 1 on weaker evidence that the seat lacks that wished rank, kept apart from `wish_void` so the proof stays clean (see `Public::record` in `rust/core/src/engine.rs`). |
| `lead_high_single` | 4 | The highest single the seat has led. |
| `card_play_order` | 56 | `[card id]`: the 1-based index of the play that contained that card; 0 = not played. |
| `plays_so_far` | int | The number of plays this round, which is the last index used in `card_play_order`. |

### 3.4 Strict input

**The image turns strict input on** with `TICHU_REQUIRE_V7=1` and `TICHU_REQUIRE_V8=1`. A binary started without them is lenient. `/health` reports both as `requires_v7` and `requires_v8`.

- **`require_v7`.** A 400 if `public.rich_history` is missing, or any of `round_points_by_player`, `played_cards_by_player`, `declined_top_by_player`, `lead_summary_by_player`, `pass_stats_by_player` is missing.
- **`require_v8`.** A 400 if `schupfen_received` or `schupfen_given` is missing, or if `schupfen_received` is populated (that is, after the exchange) but `schupfen_given` has a `null`. Before the exchange (Grand Tichu, Schupfen) both are legitimately all-`null`, and nothing is rejected.

With strict mode off, a missing field decodes to zeros, and the model plays on inputs it never saw in training **without any error**. Send every field.

### 3.5 `pending_decision` (one of three)

```json
{ "kind": "schupfen", "submitted": [null, null, null, null] }
```
`submitted` has one entry per seat: `null` (not yet submitted) or `[to_next, to_partner, to_previous]` card ids.

```json
{ "kind": "mahjong_wish", "player": 0 }
```
The seat that just played the Mahjong must name a rank or decline.

```json
{ "kind": "dragon_give", "winner": 0, "points": 25 }
```
The seat that won a trick with the Dragon must give it to an opponent. `points` is the trick's card points.

---

## 4. Actions (the `/act` response)

Every action has a `"kind"`:

```json
{ "kind": "Pass" }
{ "kind": "DragonGive", "target": 1 }
{ "kind": "MahjongWish", "rank": 7 }
{ "kind": "SchupfenPass", "to_next": 5, "to_partner": 12, "to_previous": 40 }
{ "kind": "BombInterrupt", "player": 3, "bomb": { ...Combination... } }
```

- `DragonGive.target` is the opponent seat that receives the trick.
- `MahjongWish.rank` is 2..14, or `null` to wish for nothing.
- `SchupfenPass` holds three distinct card ids from the hand.
- `BombInterrupt` is returned only to a Bomb Window poll. `player` is the polled seat, and `bomb` is a FourOfAKindBomb or StraightFlushBomb that beats the current top.

A play is a Combination (§4.1), whose `"kind"` is the combination type. Apply it to the named cards.

### 4.1 Combination JSON (8 kinds)

These shapes also appear in `Trick.plays[].combination` and in `BombInterrupt.bomb`.

```json
{ "kind": "Single", "card": 9, "as_rank": null }
{ "kind": "Pair", "cards": [3, 16] }
{ "kind": "Triple", "cards": [3, 16, 29] }
{ "kind": "FullHouse", "triple": { ...Triple... }, "pair": { ...Pair... } }
{ "kind": "PairStep", "pairs": [ { ...Pair... }, { ...Pair... } ] }
{ "kind": "Straight", "cards": [0, 1, 2, 3, 4], "phoenix_as_rank": null }
{ "kind": "FourOfAKindBomb", "cards": [3, 16, 29, 42] }
{ "kind": "StraightFlushBomb", "cards": [0, 1, 2, 3, 4] }
```

**Single.**

- `as_rank` is set only when the card is the Phoenix played onto a single. It is then the top single's rank **+ 0.5**: a float such as `9.5`.
- A Phoenix led on an empty trick has `as_rank: null`; the engine ranks it at 1.5.
- Any other card has `as_rank: null`.

**Other kinds.**

- **Phoenix in a group.** In a Pair, Triple, FullHouse or PairStep the Phoenix is just one of the card ids. Its rank follows from the other cards.
- **Straight.** 5 or more cards. If the Phoenix is in it, `phoenix_as_rank` is the integer rank it stands for, otherwise `null`.
- **PairStep.** 2 or more pairs of consecutive ranks.
- **StraightFlushBomb.** 5 or more consecutive cards of one suit.

---

## 5. When to ask for each decision

The model was trained at specific moments. Send the state as it is at that moment.

| Decision | Endpoint | When | State to send |
|---|---|---|---|
| Grand Tichu | `/call` `grand` | After the first 8 cards are dealt, before the rest. Ask seats 0, 1, 2, 3 in order. | 8-card `hand`; `hand_sizes` `[8,8,8,8]`; empty trick; `pending_decision: null`; `grand_tichu_callers` = the seats that called before this one; Schupfen fields `null`. |
| Schupfen | `/act` | The card-pass phase. | `pending_decision.kind = "schupfen"`, 14-card hand. |
| Tichu | `/call` `tichu` | Once per seat, **after the seat has chosen its first non-Pass play and before that play is applied** (ADR-0018). That play may be a Bomb Window bomb. Never ask a seat that called Grand. | The state the seat chose its play on, i.e. the state before the play. |
| Play | `/act` | The seat is to act and nothing is pending. | `pending_decision: null`, `current_player = player`. |
| Bomb Window | `/act` | The moments in §5.1. | `pending_decision: null`, `current_player` = the real seat to act, `player` = the polled seat. |
| Mahjong wish | `/act` | Right after the AI plays the Mahjong. | `pending_decision.kind = "mahjong_wish"`. |
| Dragon give | `/act` | The AI won a trick with the Dragon. | `pending_decision.kind = "dragon_give"`. |

The service does not check timing. It featurizes whatever state arrives, so a state sent at the wrong moment gets a badly calibrated answer.

### 5.1 Bomb Window polls (ADR-0045, ADR-0047, ADR-0048)

A Bomb Window is an out-of-turn chance to bomb. Poll **honestly**:

- `player` is the polled seat.
- `current_player` stays the seat whose turn it really is. Never set it to the polled seat, because the model would then see an on-turn state.
- The answer is `Pass` (decline) or a `BombInterrupt`. A wish never restricts it.

Seats are polled at two moments.

1. **After every Play.** When a seat plays a combination, poll each seat that:
   - holds a bomb that beats the new top,
   - is not out,
   - is neither the player nor the seat now to act.

   Poll in turn order starting from the player's left. Never poll after a Pass or the Dog.
2. **At the closing Pass (ADR-0047).** When a Pass would end the trick:
   - Before resolving the trick, build the **Closing State**:
     - the Pass is recorded (in `trick.passes` and in the pass accumulators);
     - the trick still holds its plays;
     - `current_player` is the trick's `leader` (its owner).
   - Poll each seat that holds a beating bomb, in turn order from the passer's left, with **the passer last**. The owner is polled only when the top play is a single Dragon, and then first: it may bomb its own Dragon instead of giving the trick away (ADR-0048).
   - If a seat bombs, apply its `BombInterrupt` on the Closing State. The bomber takes over the trick, so it wins the whole trick, and a Dragon trick is then not given away.
   - If every seat declines, resolve the trick on the original Pass as before.

The first bomb taken ends that set of polls. The game then continues from the bomb, which opens a new after-Play window.

Never poll:

- **into an empty trick.** A bomb onto an empty trick is illegal; `/act` answers such a poll with `Pass`.
- **while a decision is pending** (Wish, Dragon give, Schupfen). No bomb is legal then.

The reference implementation is `Round` with `final_pass_window` and `bomb_window_queue` in `rust/core/src/engine.rs`.

---

## 6. Guarantees and fallback

- **`/act` is always legal.** Every response is a legal action for the state sent. The agent ranks only the engine's legal set.
- **Fallback.** If the model fails or produces non-finite output, the rule bot answers and `fallback_used` is `true`. In a Bomb Window the rule bot passes.
- **Search.** Master's move is ready before a search starts. When the search runs out of time or fails, that move is served and `search` says so.
- **`/call` never fails.** On any model error it answers `false`; declining is always legal.
- **No stalls.** A request that passes decoding gets an answer, at most `TICHU_SEARCH_TIME_LIMIT` plus a play-out later.

---

## 7. Worked examples

The `public` blocks below omit the v6/v7 fields for brevity. A real request must include them all: run as they are, the service image answers 400 (§3.4).

### 7.1 Ask `master` for a play

```bash
curl -s http://localhost:8000/act -H 'content-type: application/json' -d '{
  "difficulty": "master",
  "private_state": {
    "player": 0,
    "hand": [0, 1, 2, 14, 27, 40, 52],
    "schupfen_received": [17, 40, 3],
    "schupfen_given": [9, 54, 22],
    "public": {
      "current_player": 0,
      "hand_sizes": [7, 9, 9, 9],
      "scores": [0, 0],
      "trick": { "plays": [], "leader": null, "passes": [] },
      "mahjong_wish": null,
      "pending_decision": null,
      "out_order": [],
      "tichu_callers": [],
      "grand_tichu_callers": []
    }
  }
}'
# -> e.g. {"action":{"kind":"Single","card":52,"as_rank":null},"action_index":null,"fallback_used":false,"search":null,"model_id":"..."}
```

### 7.2 Poll seat 3 in a Bomb Window

Seat 1 played a single 9 (id 7), and seat 2 is now on turn. Seat 3 is polled:

```jsonc
"private_state": {
  "player": 3,
  "public": {
    "current_player": 2,
    "trick": { "plays": [ { "player": 1, "combination": { "kind": "Single", "card": 7, "as_rank": null } } ],
               "leader": 1, "passes": [] },
    ...
  }, ...
}
// -> { "action": { "kind": "Pass" }, ... }  or  { "action": { "kind": "BombInterrupt", "player": 3, "bomb": {...} }, ... }
```

### 7.3 Ask whether to call Grand Tichu

```bash
curl -s http://localhost:8000/call -H 'content-type: application/json' -d '{
  "difficulty": "master",
  "kind": "grand",
  "private_state": {
    "player": 0,
    "hand": [55, 54, 12, 25, 38, 51, 11, 24],
    "public": {
      "current_player": 0,
      "hand_sizes": [8, 8, 8, 8],
      "scores": [0, 0],
      "trick": { "plays": [], "leader": null, "passes": [] },
      "pending_decision": null,
      "grand_tichu_callers": []
    }
  }
}'
# -> {"call": true, "model_id": "..."}  or  {"call": false, "model_id": "..."}
```

---

## 8. Notes

- **One export serves all ML tiers.** It contains the policy (play, wish and Dragon heads), the standalone Schupfen net, and the Tichu and Grand call nets.
- **Featurizer v8**, 965 dims. Per-seat inputs arrive by absolute seat; the server re-orders them relative to the deciding seat.
- **Version check at startup.** The service refuses to start if the weights' featurizer or action-space version disagrees with the code.
