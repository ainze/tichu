# Tichu AI

Training and inference stack for a Tichu-playing AI. Learns from a corpus of human games (behavioural cloning), refines with offline RL, and serves predictions over HTTP. This document is the canonical glossary — every term here has exactly one meaning across the engine, training, eval, export, and inference layers.

## Language

### Game-layer terms

**Round**:
One full play-out from initial deal to scoring. Begins with `deal_initial_state`, ends when `_finalise_round` runs. Composed of an optional Grand-Tichu-call phase, a Schupfen, an optional Tichu-call phase, and a sequence of Tricks.
_Avoid_: deal, hand (as a noun for this unit).

**Game**:
A sequence of Rounds played to a target score of 1000 points. Modelled as `ParsedGame` (one per BSW `.tch` log). **Complete Game**: at least one team's cumulative `ergebnis` reaches ≥ 1000 — `game_won` and `game_outcome_margin` are defined for these. **Incomplete Session**: a `ParsedGame` whose summed scores never cross 1000 (abandoned mid-game) — game-level outcome columns are NULL and excluded from the AWR game-outcome target. Per-round records still flow through the BC pipeline regardless.
_Avoid_: match, session (except as the qualified term "Incomplete Session").

**Trick**:
The unit inside a Round, from one player leading a combination to everyone else passing (or to a winning bomb). Ends with cards going to the trick-winner's score pile.

**Play**:
A single action within a Trick — one Combination, by one player. Represented by `state.Play`.
_Avoid_: move, action (those mean other things — see Action terms).

**Hand**:
The cards a player currently holds (`frozenset[Card]` on `GameState.hands`). Always a noun for the current card-set; never a unit of time.
_Avoid_: using "hand" for the Round-unit.

**Deal**:
**Verb only** — "to deal the cards" at the start of a Round (`deal_initial_state`, `deal_for_schupfen`). Not a noun for the Round-unit.
_Avoid_: "a deal", "per deal", "deal-level".

### Decision terms

A player makes exactly **6 kinds of Decision** over a Round. Three are served by heads on the shared-trunk BC model; three are served by standalone networks.

**Decision**:
A player's choice-point — a moment at which the engine awaits an Action. Six types exist; see below.
_Avoid_: move, choice, action (Action means the chosen value, not the choice-point).

**Head**:
One output layer of the shared-trunk BC model, mapping the trunk's 512-dim representation to a Decision-specific action distribution. Four exist.
_Avoid_: branch, output (when referring to the BC model).

**Call Network**:
A standalone small network for a single Tichu / Grand-Tichu call Decision, not sharing the BC trunk. Two exist (Tichu, Grand-Tichu). See [ADR-0007](docs/adr/0007-calls-are-standalone-networks.md).
_Avoid_: call head (calls are not heads — they are separate networks).

**Schupfen Network**:
A standalone network for the Schupfen Decision, not sharing the BC trunk. Same precedent as Call Networks — carved out because the Decision shape (pick 3 of 14 cards, assign 3 labeled destinations) does not fit the single-discrete-output multi-head pattern. See [ADR-0012](docs/adr/0012-schupfen-is-a-standalone-network.md).
_Avoid_: schupfen head, pass head.

**The 6 Decisions** (canonical names, with network mapping) — plus the **Bomb Window** since [ADR-0045](docs/adr/0045-interrupt-cotrain-bomb-windows-always-on.md), a seventh Decision kind (`bomb_window`) that shares the Play head; the name "the 6 Decisions" is kept for the pre-0045 record:

| Decision | Served by | Action space |
|---|---|---|
| **Grand-Tichu Call** | Call Network | binary (call / skip) |
| **Schupfen** | Schupfen Network | 3 cards × 3 directions (to-next, to-partner, to-previous) |
| **Tichu Call** | Call Network | binary (call / skip) |
| **Play** | BC head `play` | 1809 intents, includes in-trick **Pass** as one slot |
| **Bomb Window** | BC head `play` | the same 1809 intents, masked to Pass + the seat's beating bombs |
| **Wish** | BC head `wish` | 14 ranks |
| **Dragon Assignment** | BC head `dragon_assignment` | 2 opponents (left / right) |

**Schupfen**:
The card-pass phase at the start of a Round. Each player gives one card to each of the other three players. Engine type is `SchupfenPass`. The Decision is which card goes in which direction.
_Avoid_: pass_card, card-pass, passing.

**Pass**:
The "I decline to play on this Trick" action. One slot inside the Play action space. Distinct from Schupfen.
_Avoid_: skip, fold.

**Wish**:
The rank a player wishes to be played next, declared when they play the Mahjong (rank 1). Holders of that rank must play it at their next legal opportunity.
_Avoid_: mahjong_wish, wish_rank.

**Dragon Assignment**:
When a player wins a Trick that contains the Dragon, they must give the entire Trick to an opponent (left or right). The Decision is which opponent.
_Avoid_: dragon_give, dragon_pass.

### State terms

**Rule:** "State" used bare is banned. Always qualify which of the three engine types, or use Feature Vector / Wire PrivateState.

**GameState**:
Engine ground truth — all four players' hands plus the PublicState. Held by the engine internally and by the eval `play_round` runner. Never serialised to the wire and never given to an Agent.
_Avoid_: world-state, full-state.

**PublicState**:
Common-knowledge slice — current player, hand sizes, team scores, current Trick, Tichu/Grand-Tichu callers, Mahjong Wish, and the PendingDecision slot. What every seat can observe.
_Avoid_: shared-state, world-view.

**PrivateState**:
One player's information set — their Hand plus a reference to the PublicState. The unit that the featurizer consumes and that the Agent interface receives.
_Avoid_: observation, view, perspective, info-set.

**PendingDecision**:
A field on PublicState that marks the engine as mid-resolving a special Decision (`DragonGivePending` | `MahjongWishPending` | `SchupfenPending`). Not a separate state type — a flag inside PublicState.

**Feature Vector**:
The fixed-shape float32 tensor produced by `featurize(PrivateState)`. Width is set by `FEATURIZER_OUTPUT_DIM` (224 at v5; **591 at v6** — per-player `played_by` + self-only `schupfen_received` + cross-Trick negative-info channels + `trick_leader`, see [ADR-0038](docs/adr/0038-featurizer-v6-played-by-and-schupfen-received.md); **824 at v7 in design** — v6 plus the **Rich History Block**, appended so that `[:591]` stays byte-identical to v6, see [ADR-0044](docs/adr/0044-featurizer-v7-rich-history-legal-mask-forced-row-drop.md)). Version-pinned via the featurizer version stamped on every Checkpoint. Note the **Legal-Mask Trunk Input** is *not* part of it — that is a model-arch flag.
_Avoid_: encoded state, observation, input, x, featurized state.

**Wire PrivateState**:
The JSON form of a PrivateState as transmitted to the inference HTTP endpoint, encoded by `private_state_to_json` and decoded by `private_state_from_json` in [tichu_inference/codec.py](src/tichu_inference/codec.py).
_Avoid_: request payload, blob, state JSON.

**Observation**:
The Phase-2 search root: a **PublicState** + the acting Player's **Hand** + the **Belief Model**'s opponent-card distribution over the unseen cards — the composite from which **Determinized Worlds** are sampled. Distinct from a **PrivateState**, which is the same Hand + PublicState but carries *no* belief distribution; the Observation is a PrivateState enriched with belief. See [ADR-0030](docs/adr/0030-phase-2-search-design.md).
_Avoid_: view, belief state, info-set, perspective.

### Action terms

The action vocabulary spans two layers — the engine's concrete (suit-aware) representation and the training/inference intent-level abstraction. The bridge between them is a heuristic Resolver. See [ADR-0002](docs/adr/0002-intent-level-action-space.md).

**Concrete Action**:
The engine's representation of a player's action, referencing specific card objects (e.g., the red 7 and the black 7). Type is `tichu_engine.legality.ConcreteAction`.
_Avoid_: engine action, low-level action, raw action.

**Intent**:
The training-layer's abstract representation of an action — "a pair of 7s with no phoenix" rather than naming suits. 1,809 of them total. Type is `tichu_training.action_space.Intent`.
_Avoid_: abstract action, decision, choice, head action.

**Action Space**:
The fixed, ordered catalogue of all 1,809 Intents. Version-pinned via Action Space Version on every Checkpoint.
_Avoid_: intent space, vocabulary, action set.

**Action Space Version**:
The string (currently `"v1"`) stamped onto every Checkpoint identifying the Action Space ordering used to train it. A mismatch on Checkpoint load is a hard error.

**Action Index**:
One slot in the Action Space — an integer in `[0, 1809)`. The output of an argmax over a Head's logits, before resolution.
_Avoid_: action id, slot.

**Combination**:
The engine's concrete representation of a legal multi-card play (Single, Pair, Triple, Full House, Pair-Step, Straight, Four-Bomb, Straight-Flush-Bomb). Always concrete — names specific cards. Engine-only term.
_Avoid_: combo, hand, play.

**Combination Intent**:
The intent-level peer of a Combination — `PlayPair`, `PlayStraight`, etc. Lives in the Action Space. Training/inference talks in Combination Intents, never Combinations.
_Avoid_: combo intent, abstract combo.

**Resolver**:
Maps an Intent + a Hand → a Concrete Action by picking specific cards (which two 7s; which suit holds the Phoenix). Every realisation of one Intent shares a single logit, so the pick is a **tie-break the network cannot express** — it is a design surface, not a detail. The tie-break policy is `resolution_cost_fn` in `tichu_training/concrete_resolver.py` (keep bombs, then keep same-suit runs; [ADR-0043](docs/adr/0043-concrete-resolver-bomb-preserving-tie-break.md)), consumed by **both** resolution sites: `_rank_legal_by_logits` in `tichu_inference/ml_agent.py` (serving) and `act_play_batch` in `tichu_training/ppo/policy.py` (co-train rollout). Both must use it or the rollout world plays the learner's own Hand worse than the exported agent does. The Resolver **never changes which Intent is played** — it orders only within a tie group. The **inverse direction** (Concrete Action → Intent index, plus the legal Intent mask at a decision point) is mechanical, not heuristic, and lives in `tichu_training/action_space.py` next to `encode` / `decode`. See [ADR-0011](docs/adr/0011-bc-training-replay-on-the-fly.md).
_Avoid_: wrapper, mapper, decoder. _Avoid_: calling the tie-break "bomb preservation" — the bomb term only discriminates for straight-flush bombs (a four-of-a-kind spans all four suits, so every realisation breaks it equally), and measured overrides are ~99% suit-run preservation.

### Agent terms

**Agent**:
The interface every strategy implements (`Agent` ABC in `tichu_ml/agent.py`). One method: `act(PrivateState) -> Action`. The single integration point between the engine and any strategy.
_Avoid_: strategy, bot, player (Player is reserved for a seat 0–3).

**Player**:
A seat at the table, identified by index `0..3`. Belongs to a Team (0 or 1).
_Avoid_: agent, user (those mean other things).

**Baseline Agent**:
An Agent with no learned component — `RandomAgent`, `RuleAgent`. Hand-coded, deterministic given seed, no Checkpoint.
_Avoid_: rule bot, hand-coded agent.

**ML Agent**:
An Agent that loads a Checkpoint and runs `Policy Network → Action Index → Resolver → Concrete Action` per Decision (plus Call Networks for Tichu/Grand-Tichu calls). Defined in `tichu_inference/ml_agent.py`.
_Avoid_: learned agent, neural agent, model agent.

**Policy Network**:
The shared-trunk + three BC Heads (play, wish, dragon_assignment) that an ML Agent runs for those in-game Decisions. Specifically excludes the Call Networks and the Schupfen Network.
_Avoid_: bare "policy", model, net.

**Call Network**:
A standalone small network for a single call Decision (Tichu Call, Grand-Tichu Call). Two of them. Loaded by an ML Agent alongside the Policy Network.
_Avoid_: call head.

**Difficulty**:
The wire-level enum exposed by the inference service: `"easy" | "medium" | "hard" | "master"`, plus the optional `"grandmaster"` (the Policy plus search, [ADR-0049](docs/adr/0049-grandmaster-searches-plays-in-a-worker-process.md)). Each value maps to a specific Agent via the Difficulty Spec. See [ADR-0003](docs/adr/0003-easy-difficulty-is-a-baseline.md).
_Avoid_: level, mode, tier.

**Difficulty Spec**:
The inference-service config dict that maps each Difficulty to an Agent factory (Baseline or ML Agent + Checkpoint path). Loaded at startup; not editable at request time.
_Avoid_: agent map, levels config.

### Training pipeline terms

**Rules:** "Refinement" is banned bare — always **AWR Refine** (the stage) or **Refined Checkpoint** (the output). **Model** never means **Checkpoint** — a Model is in-memory, a Checkpoint is on-disk.

**Checkpoint**:
The versioned on-disk container ([tichu_training/checkpoint.py](src/tichu_training/checkpoint.py)). Stores `featurizer_version + action_space_version + payload bytes`. One file format; multiple payload kinds (BC, Refined, Call Network, Belief) share it. See [ADR-0004](docs/adr/0004-payload-agnostic-checkpoint.md).
_Avoid_: model file, weights, .bin.

**Model**:
The in-memory `torch.nn.Module` reconstructed from a Checkpoint's payload. Created by Load step: `Checkpoint → Model`.
_Avoid_: using "Model" for the file on disk.

**Featurizer**:
The pure function `featurize(PrivateState) -> Feature Vector`. Version-pinned (currently `"v5"` at 224 dims; **`"v6"` in design at 591 dims** — replaces aggregate `seen_cards[56]` with per-player `played_by[4][56]` relative-seat planes, re-adds self-only `schupfen_received[3][56]`, and adds cross-Trick negative-info channels (B-core, 27) + `trick_leader[4]`, see [ADR-0038](docs/adr/0038-featurizer-v6-played-by-and-schupfen-received.md)); the version is stamped on every Checkpoint.
_Avoid_: encoder, feature extractor.

**Trunk**:
The shared 4-residual-block MLP body of the Policy Network (see [ADR-0001](docs/adr/0001-trunk-architecture.md)). Consumed by every BC Head.
_Avoid_: backbone, body, base.

**BC** (Behavioural Cloning):
The supervised training stage on the BSW corpus. Output is a BC Checkpoint.
_Avoid_: imitation, supervised, pretraining.

**BC Training**:
The act of running BC. CLI: `train_bc`. **Replay-on-the-fly, archive-driven**: the trainer iterates the BSW archive in offset order, replays each round once, featurizes at every decision boundary, and yields training examples. The parquet shards are a per-decision manifest (validated `(game_id, round_id)` set + label / metadata columns), not the training input — Feature Vectors and legal Intent masks are not stored. See [ADR-0011](docs/adr/0011-bc-training-replay-on-the-fly.md).

**BC Checkpoint**:
A Checkpoint produced by BC Training. Payload = Trunk weights + four BC Head weights.

**AWR** (Advantage-Weighted Regression):
The offline-RL stage that re-weights BC samples by per-sample advantage and continues training from a BC Checkpoint.
_Avoid_: offline RL, fine-tune, RL refine.

**AWR Refine**:
The act of running AWR on a BC Checkpoint. CLI: `train_bc --refine-from <bc.bin>`.

**Refined Checkpoint**:
A Checkpoint produced by AWR Refine. **Byte-compatible with a BC Checkpoint** — same versions, same payload shape. ML Agents cannot tell a BC from a Refined Checkpoint; this is what makes Difficulty `hard`→`master` swaps drop-in.
_Avoid_: tuned model, refined model.

**Value Baseline**:
The `V(state)` estimator ([tichu_training/awr/value_baseline.py](src/tichu_training/awr/value_baseline.py)) used by AWR to compute per-sample advantage. Trained separately before AWR Refine against a **Value Target**.
_Avoid_: critic, V-net.

**Value Target**:
The per-row label the Value Baseline regresses against during AWR Refine. Two options live in the v3 parquet schema, selected by the `awr.value_target` config knob:
- `"round"` — fits V on `round_outcome` (per-round signed score delta, team-relative). The original v1/v2 target; high variance from slams + grand tichus.
- `"game"` — fits V on `game_won` (team-relative boolean: did the row's acting player's team win the **Complete Game**). Sparser per-game signal but lower variance and aligned with the actual objective. Rows from an **Incomplete Session** carry NULL `game_won` and are filtered out of the fit. See [ADR-0013](docs/adr/0013-parquet-schema-versioned-by-directory.md) for the schema-version mechanics.

Targets are stamped at parse time; AWR-time config picks which column to read. The Value Baseline architecture (hidden width, loss) may be tuned per target — `game_won` is a 0/1 target so BCE is more principled than MSE.

**Sample Weight**:
The per-row positive scalar multiplied into the loss for each training example. In BC Training, derived from Skill Decile. In AWR Refine, multiplied by the AWR Weight.
_Avoid_: weight (bare), loss weight.

**AWR Weight**:
The advantage-derived multiplier `exp(β · A(s,a))` computed per BSW decision during AWR Refine. Combined with the BC Sample Weight to produce the final per-row weight.
_Avoid_: advantage weight, exp-adv.

**Belief Model**:
A standalone network predicting each opponent's remaining cards from the acting Player's information set. Input is the same **Feature Vector** the Policy Network consumes (`featurize(PrivateState)`, 591 dims at v6); output is a `(3 opponents, 56 cards)` occupancy logit grid. Opponents are indexed in **relative-seat order** — next / partner / previous — the same convention as **Schupfen**, so the model is seat-invariant. Trained on the BSW corpus using the opponents' actual Hands at each sampled **Play** Decision as labels (these are visible at every decision during **Replay Validation**, not only post-game); the per-position **Belief Mask** excludes cards in the acting Player's own Hand or already played. **Not used in Phase 1 inference** — built now because the data scale supports it cheaply, and it bridges to Phase 2 search methods. The shipped `SyntheticBeliefDataset` is a smoke placeholder; the real replay-derived training source is materialised alongside the BC bundle (one parse pass, many outputs). **Belief Input.** [ADR-0028](docs/adr/0028-belief-input-compressed-history-projections.md) extended the belief input past the policy Feature Vector with a compact **History block** of per-opponent projections — `declined_top` (max rank each opponent has Passed on, per Intent-type — the cross-Trick negative-information signal the v5 policy featurizer discarded), `lead_summary`, `pass_pressure`, optional `play_time` — run as an A / B-core / B-full ablation. Outcome: **B-core won, H4 `play_time` was rejected.** Featurizer **v6** ([ADR-0038](docs/adr/0038-featurizer-v6-played-by-and-schupfen-received.md)) then folded B-core's three channels into the policy Feature Vector itself, so **at v6 the belief input is again exactly `featurize(PrivateState)`** — the History block and the tier machinery are deleted (`belief/input_spec.py`). Belief keeps its own `belief_input_version` stamp (`v2`) so a belief-input change invalidates belief bundles independently of the policy **Featurizer**. _Avoid_: "tier A / B-core / B-full" as live configuration — they name a settled 2026-06 ablation, not a switch that still exists.

**BSW Corpus**:
The full set of `.tch` game logs scraped from brettspielwelt.de. The raw input to the training pipeline. Physically packaged as a zstd archive (see [tools/README.md](tools/README.md)) but logically a flat collection of ~2.4M Games keyed by `game_id`. The Held-out Game Set is a slice of this; everything else feeds BC Training and AWR Refine. Ingested into per-decision parquet shards by `parse_bsw` — see [ADR-0009](docs/adr/0009-bsw-ingest-streaming-pipeline.md).
_Avoid_: BSW data, BSW logs, the dataset.

**Replay Validation**:
The corpus-scale check that every parsed BSW round can be re-played action-by-action through the rules engine and reaches BSW's reported final scores. Granularity is the Round: only rounds whose engine-computed Ergebnis matches BSW's contribute training records. A game with at least one failing round is logged to `known_bad_games.txt` for monitoring, but its matching rounds still appear in the parquet shards. See [ADR-0008](docs/adr/0008-bsw-replay-validation.md).
_Avoid_: parse check, sanity check, score check.

**Call Network Checkpoint**:
A Checkpoint whose payload is one Call Network (Tichu or Grand-Tichu). Smaller payload than a BC Checkpoint. An ML Agent loads three Checkpoints total: one BC-or-Refined + one Tichu Call + one Grand-Tichu Call.

### Skill terms

**TrueSkill**:
Microsoft's rating algorithm. Run across the BSW corpus to produce per-handle `(mu, sigma, n_games)`. Not derived from explicit ratings — BSW does not publish them — but from game outcomes.
_Avoid_: rating system, MMR.

**Player Rating**:
The per-handle record: `(handle, mu, sigma, n_games)`. Output of the TrueSkill sweep. Games containing an Anonymous Seat, or where any seat's handle changes between rounds (mid-game player substitution), are excluded from the sweep — preserves per-identified-stable-game rating semantics. See [ADR-0010](docs/adr/0010-per-round-handles-with-asymmetric-tolerance.md).
_Avoid_: rating row, skill record.

**Anonymous Seat**:
A seat in a BSW round whose handle is missing in the `.tch` log — recorded as the empty string `""` in `ParsedRound.handles[seat]`. Arises from guest / freshly-joined accounts at the deal-moment of a player substitution, and from occasional BSW serialiser quirks that drop the handle on a single line. Excluded from the TrueSkill sweep and the Tichu Success Rate counter; included in BC training rows with `skill_decile = None` → **Neutral Skill Decile**. See [ADR-0010](docs/adr/0010-per-round-handles-with-asymmetric-tolerance.md).
_Avoid_: anonymous player, guest, unnamed seat.

**Min-games Filter**:
The eligibility cut applied to Player Ratings before quantile-slicing — drops handles with `n_games < threshold`. Prevents cold-start ratings from polluting the Skill Decile distribution.
_Avoid_: cold-start cut, eligibility filter.

**Skill Decile**:
Integer `0..9`, assigned by quantile-slicing `mu` across players who survived the Min-games Filter. 0 = bottom 10%, 9 = top 10%.
_Avoid_: skill bucket, rank, percentile, tier.

**Neutral Skill Decile**:
The sentinel 10th bucket (index `10`) for players who did not survive the Min-games Filter, OR for training-time records from an **Anonymous Seat**, OR for inference-time requests where the player's identity is unknown. Has its own learned Skill Embedding row.

**Skill Embedding**:
The learned vector indexed by Skill Decile (`0..10` — eleven rows total). Concatenated with the Feature Vector before the Trunk.
_Avoid_: skill vector, decile embedding.

**Skill Conditioning**:
The act of feeding Skill Decile into the model as input. **The model is conditioned on skill, not re-weighted by skill** — there is no Sample Weight derived from skill in BC Training. `Sample Weight` exists but is `1.0` until AWR Refine populates it with the AWR Weight.
_Avoid_: skill input, skill feature.

**Tichu Success Rate**:
Per-handle ratio of "Tichu called and won / Tichu called" across the corpus. Used to cross-validate TrueSkill (e.g., Spearman correlation between Skill Decile and Tichu Success Rate). Not fed to any Model.
_Avoid_: tichu rate, success ratio.

**Inference-time skill default**:
The **Neutral Skill Decile** is the *default* Skill Conditioning a tier receives when its **Difficulty Spec** sets no `skill_decile` ([ADR-0005](docs/adr/0005-inference-time-skill-conditioning.md)) — it is **not** forced on every tier. Serve-time Skill Decile is a per-tier lever, threaded through `MLAgent(skill_decile=...)` by the Difficulty Spec builder: `master` pins Decile 9 ([ADR-0024](docs/adr/0024-master-tier-conditions-on-top-skill-decile.md)), and the Docker serving spec maps `medium / hard / master` onto ascending Deciles of a single **Checkpoint** ([ADR-0027](docs/adr/0027-docker-serving-decile-mapped-single-bc-checkpoint.md)).

### Eval terms

**Starting Position**:
A single **pre-Schupfen, deal-time** `GameState` used as a Tournament starting point — all 56 cards dealt 14-per-player in **deal order**, `current_player = 0`, a `SchupfenPending` pending decision, no points or trick state. Produced by `deal_for_schupfen(seed + i)`. The deal order is preserved so the **Grand-Tichu Prefix** (each seat's first 8 cards) is a deterministic, genuine prefix of the same 14 cards that go on to Schupfen and Play in that round. Earlier the Tournament started post-Schupfen (`deal_initial_state`, Schupfen skipped) to isolate play strength; that variant is retired now that every Tournament is Full-strength.
_Avoid_: deal (noun), starting deal, hand (noun), post-schupfen position.

**Grand-Tichu Prefix**:
The first 8 cards (in deal order) of a seat's 14-card Starting-Position hand — the synthetic `(8,8,8,8)` deal-time state on which the Grand-Tichu Call is decided, matching the only hand size the Grand-Tichu Call Network ever saw in training. Not a detached hand: it is a real prefix of the 14 cards that seat then Schupfens and Plays in the same round. The 8/6 split point is fixed by deck-deal order (a shuffle has no other canonical split).
_Avoid_: pre-deal hand (that is the BSW-corpus term `pre_deal_hands`), first-eight.

**Starting-Position Pool** (or "Pool"):
The fixed-seeded list of Starting Positions used by all Tournaments. Identity is exactly `(seed, n)` — reproducible across runs and machines. Stores each seat's 14-card hand in deal order so the Grand-Tichu Prefix is reconstructible.
_Avoid_: deal pool, deal set.

**Tournament**:
All-vs-all match orchestration over a Pool: every unordered pair of Agents plays every Starting Position twice (Seat-Swap), yielding per-pair score deltas with bootstrap 95% CI. One variant only — **Full-strength**: the complete product stack (Grand-Tichu Call → Schupfen → Tichu Call → Play → Wish → Dragon), each Decision served by the Agent's own networks. (Historically there were two variants, Play-strength and Full-strength, per ADR-0006; the Play-strength variant — Schupfen skipped, calls declined — was retired in favour of measuring true end-to-end product strength. Calls, ±200 for Grand-Tichu, are the highest-variance Decisions and silently declining them is a systematic bias, not a neutral isolation.) See [ADR-0025](docs/adr/0025-full-strength-tournament-is-the-only-variant-and-includes-calls.md) (supersedes [ADR-0006](docs/adr/0006-tournament-play-strength-vs-full-strength.md)).
_Avoid_: matrix run, eval matrix, "play-strength tournament" (retired), "full-stack tournament" (the variant is **Full-strength**).

**Seat-Swap** (or "Seat-Swap Variance Reduction"):
The technique of playing each Starting Position twice between two Agents A and B — once with A in team-0 seats, once with B in team-0 seats — to cancel the team-assignment advantage of the Mahjong holder sitting at a fixed seat.
_Avoid_: seat-rotation, mirroring.

**Tournament Matrix**:
The Tournament's output table: per-pair mean score delta + bootstrap CI + observation count. The project's north-star quality metric.
_Avoid_: result matrix, score matrix.

**Move Prediction Eval**:
Held-out-BSW-games evaluation. For each decision the human made, score whether the Agent's ranked Actions agree with the human's actual move. Measures imitation fidelity (orthogonal to Tournament play strength).
_Avoid_: held-out eval, imitation eval, BSW eval.

**Top-k Accuracy**:
Fraction of held-out decisions where the human's actual move appears in the Agent's top-`k` ranked Actions.
_Avoid_: top-k score, agreement rate.

**Held-out Game Set**:
The slice of BSW games reserved from BC Training for Move Prediction Eval. Real games, not synthetic. Distinct from Starting-Position Pool.
_Avoid_: test set, eval set, held-out pool.

**Eval double-bind**: Every Checkpoint that ships passes **both** a Tournament row (synthetic, measures self-play strength) **and** a Move Prediction Eval row (real BSW games, measures imitation fidelity). Pool and Held-out Game Set serve different purposes and are not interchangeable.

## Relationships

### Game

- A **Game** consists of many **Rounds** played to a target score (typically 1000).
- A **Round** consists of optional Grand-Tichu Calls → **Schupfen** → optional Tichu Calls → a sequence of **Tricks** → scoring.
- A **Trick** consists of one or more **Plays** and **Passes** until everyone but the leader has Passed (or a Bomb wins out of turn).
- A **Player** occupies a seat `0..3` and belongs to a **Team** (0 or 1, partners sit across from each other).
- A **Hand** belongs to one Player and changes only via Schupfen (start of Round) and Plays (during Tricks).

### Decision → Network

- A **Play / Wish / Dragon-Assignment** Decision is served by a BC **Head** on the shared **Trunk**.
- A **Tichu Call / Grand-Tichu Call** Decision is served by a standalone **Call Network**.
- A **Schupfen** Decision is served by a standalone **Schupfen Network** (see [ADR-0012](docs/adr/0012-schupfen-is-a-standalone-network.md)).
- An **ML Agent** loads **one** Policy Network Checkpoint + **two** Call Network Checkpoints + **one** Schupfen Network Checkpoint.

### Action

- A **Concrete Action** (engine) is what the engine consumes via `step(state, action)`.
- An **Intent** (training/inference) is what a Head emits as an Action Index.
- The **Resolver** maps `Intent + Hand → Concrete Action`.
- The 1,809-entry **Action Space** is the canonical Intent catalogue; its **Action Space Version** is stamped on every Checkpoint.

### State

- **GameState** = ground truth (all four Hands + PublicState). Engine-only.
- **PrivateState** = one Player's Hand + the PublicState. The Agent sees this.
- **Feature Vector** = `featurize(PrivateState)`. The Policy Network sees this (plus the Skill Embedding from Skill Conditioning).
- **Wire PrivateState** = JSON encoding of PrivateState. Inference service sees this on the wire.

### Training

- **BC Training** consumes parquet shards (one per Decision type) → produces a **BC Checkpoint**.
- **AWR Refine** consumes a BC Checkpoint + parquet shards + a Value Baseline → produces a **Refined Checkpoint** (byte-compatible with the BC Checkpoint).
- **Skill Decile** is computed once per player from **TrueSkill** Player Ratings; it feeds into BC examples and AWR examples as Skill Conditioning input (never as Sample Weight in BC).
- **Sample Weight** is `1.0` in BC; **AWR Refine** populates it with **AWR Weight** = `exp(β · advantage)`.

### Eval

- A **Tournament** is run over a **Starting-Position Pool** producing a **Tournament Matrix** via **Seat-Swap**.
- A **Move Prediction Eval** is run over the **Held-out Game Set** producing **Top-k Accuracy** rows.
- Every shipped Checkpoint has rows in **both** Tables.

### Difficulty

- **Difficulty** is a wire-level enum mapped via the **Difficulty Spec** to concrete Agents.
- `easy` → **RuleAgent** Baseline (not a weak ML Agent — see [ADR-0003](docs/adr/0003-easy-difficulty-is-a-baseline.md)).
- `medium / hard / master` → **ML Agents** that may differ by **Checkpoint and/or Skill Decile conditioning**. Two valid shapes exist: differ-by-Checkpoint (e.g. `hard`=BC, `master`=Refined) and differ-by-Decile (one **Checkpoint**, tiers pinned to ascending Skill Deciles — the Docker serving image, [ADR-0027](docs/adr/0027-docker-serving-decile-mapped-single-bc-checkpoint.md)).
- Serve-time **Skill Decile** is a per-tier lever set in the **Difficulty Spec**; the **Neutral Skill Decile** is only the default when a tier leaves it unset (see [ADR-0005](docs/adr/0005-inference-time-skill-conditioning.md), [ADR-0024](docs/adr/0024-master-tier-conditions-on-top-skill-decile.md)).

### Phase 2 / online-RL terms

**Master-level (goal)**:
The operational success bar for Phase 2 play strength: an Agent that (a) strongly dominates the entire BC/AWR agent zoo on the **Tournament Matrix** and (b) is no longer beatable by a strong human (the project owner) in direct play. Genuinely superhuman, DouZero-style — by construction unreachable by any offline method (BC caps at imitating top-decile humans; **AWR Refine** caps at re-weighting within **BSW Corpus** state-support). The bar that motivates leaving the offline regime for online self-play. Measurement instruments: the **Tournament Matrix** (high-throughput, self-relative) and owner human play-test (low-throughput, the only "exceeds-human" signal available).
_Avoid_: "master tier" (that is the **Difficulty** enum value, a serve-time Decile-9 BC config — not the strength goal).

**PPO Refine** (proposed):
The online-RL stage that **sharpens** a BC Checkpoint by on-policy self-play through the rules engine. PPO actor-critic, **warm-started from the BC Checkpoint**, with a **KL-anchor** to the frozen BC policy + an entropy bonus, so the policy stays human-plausible (does not crater the **Move-Prediction Eval**) while sharpening toward winning play. Chosen over DouZero-style **DMC** — the precedent ADR-0001 cites — because the goal is to sharpen an already-strong policy on single-machine compute, not to learn from scratch at cluster scale; and over AlphaZero-style search, which is Phase 2. Output is a **Sharpened Checkpoint**. Distinct from **AWR Refine** (offline, corpus-bounded, came back flat — see [docs/notes/2026-05-29-awr-game-target-flat.md]). The full locked design (scope, reward, opponent structure, single-process vectorized rollout, separate critic, hyperparam levers, kill-criteria) is [ADR-0029](docs/adr/0029-ppo-refine-design.md).
_Avoid_: RL refine, fine-tune, online refine, "the PPO stage" (use **PPO Refine**).

**Sharpened Checkpoint** (proposed):
A Checkpoint produced by **PPO Refine**. Byte-compatible with a BC / Refined Checkpoint (same Trunk + Heads payload shape), so it is a drop-in **Difficulty**-tier swap — same property that makes BC↔Refined interchangeable.
_Avoid_: PPO checkpoint, RL model.

**Perfect-Info Critic** (proposed):
An **asymmetric** value network for online self-play (the *Perfect-Training-Imperfect-Execution* / PTIE pattern from PerfectDou): the critic sees **all four hands** (ground-truth perfect information) at **training time only**, while the **Policy Network** sees only the **PrivateState** info-set and is the **only** thing run at inference. Strategy-fusion-immune by construction — the deployed policy is a single function of the info-set, so it cannot select per-hidden-world divergent actions (the defect that broke **PIMC** and the **Search + Learning loop**). The concrete input is the 224-dim **Feature Vector** + the opponents' true hands encoded on the **Belief Model**'s `(3 opponents × 56)` relative-seat grid (= 392 dims). Distinct from the **PPO Refine** v1 critic, which was symmetric (an MLP over the same 224 observable features as the policy) — the now-identified confound that makes the flat PPO v1 result weak evidence against this approach. See [ADR-0033](docs/adr/0033-perfect-info-critic-escape.md).
_Avoid_: cheating value, oracle critic, asymmetric value (use **Perfect-Info Critic**).

**Perfect-Info Value-Ceiling Test** (proposed):
The cheap, decisive **gate** before any **Perfect-Info Critic** PPO build (the project's value-ceiling-sweep MO applied to the PTIE premise). On master self-play `(features, true-hands, round_outcome)`, fit **two** critics — observable-224 and perfect-info-392 — on the **same** data under the round-level split, and compare the **residual-variance ratio** ρ = `(1 − R²_perfect)/(1 − R²_observable)` (the share of policy-gradient advantage variance that survives once the critic sees all hands), reported **three ways**: overall, on **call-live states** (a seat that has called Tichu/Grand — the highest-variance, partnership-relevant sub-game and the build's #1 untested risk), and the rest. Pre-committed bands: **ρ ≤ 0.5 → build**; **ρ ≥ 0.8 → kill ESCAPE, route to ACCEPT**; **0.5 < ρ < 0.8 → short asymmetric-critic PPO smoke to break the tie**. ρ ≤ 0.5 is necessary-not-sufficient (it proves the symmetric-critic confound is real and removed, not that PPO reaches the goal). **Found structurally confounded on first run (2026-06-07)** — greedy-`master` determinism inflates the perfect-info ceiling, and round-unique opponent-hand features overfit under a held-out-rounds split while an *online* critic is used on-distribution; the offline held-out R² is the wrong instrument. Superseded as the decider by the **asymmetric-critic PPO smoke**; `featurize_perfect_info` is retained as the smoke's critic input. See [ADR-0033](docs/adr/0033-perfect-info-critic-escape.md) "Result".
_Avoid_: value sweep (bare), critic test.

**Full-Stack Co-Training** (proposed):
The all-in PPO build that sharpens **play + the Schupfen Network + the Tichu Call Network + the Grand-Tichu Call Network together** in one self-play run — relaxing **PPO Refine**'s play-head-only scope ([ADR-0029](docs/adr/0029-ppo-refine-design.md) froze the subsystems). The **Belief Model** is excluded (a predictor, not a policy); wish / dragon ride the play Trunk and stay anchored-not-trained. It is the one structurally untested lever after [ADR-0033](docs/adr/0033-perfect-info-critic-escape.md) refuted the standalone **Perfect-Info Critic** and the coupling probes found schupfen↔call↔outcome coupled (necessary-not-sufficient). Driven by a full-stack extension of the batched `rollout.py` collector (parity-tested against `play_full_round`), a generic per-net PPO loss (clipped surrogate + own KL-anchor + entropy, grouped by net-type) over a **single shared Perfect-Info Critic**, warm-started from each net's v5 BC Checkpoint. Run all-in (no staging; per-net dials log attribution), no auto-kill, with the bar relaxed to **any** seat-swap **Tournament Matrix** 95% CI excluding 0. The full locked design is [ADR-0034](docs/adr/0034-full-stack-cotraining-ppo.md).
_Avoid_: joint PPO, co-train (bare), full PPO (use **Full-Stack Co-Training**).

**Resume Bundle** (proposed):
The on-disk *whole-training-state* snapshot that makes a **Full-Stack Co-Training** run stop-and-continue losslessly — distinct from a serving-export **Checkpoint** (which carries only one net's weights for inference). It holds all four policy nets, the **Perfect-Info Critic**, all optimizer (Adam) state, the four KL-controller coefficients, the iteration counter (so the deal-pool seed sequence continues), the league, and RNG state. Written **atomically every iteration** (`tmp` → fsync → rename), keeping the last 2 for corruption safety, so a Ctrl-C at any moment loses ≤ 1 iteration. The training command is idempotent: a Resume Bundle in the run dir → continue; absent → fresh warm-start. See [ADR-0034](docs/adr/0034-full-stack-cotraining-ppo.md).
_Avoid_: training checkpoint, full checkpoint, state dump (use **Resume Bundle**).

**Run-time Policy Adaptation** (pMCPA, proposed):
Inference-time, **per-Round** fine-tuning of the **Play** Head: at a Round's first Play Decision, sample K **Determinized Worlds** consistent with the acting Player's **Hand**, compute luck-cancelled paired advantages in them with the **frozen** offline policy on all four seats, take a few policy-gradient steps to a throwaway adapted policy θ_a, play that Round with θ_a, then **discard θ_a and restore θ_o** for the next Round — belief is baked into the world-sampling, not represented explicitly. Distinct from **PPO Refine** / **Full-Stack Co-Training** (those update the served **Checkpoint** permanently; pMCPA's adaptation is per-Round and never persisted) and from **PIMC** (no tree search, no per-decision search — one weight-update amortized over the Round). Built on the vine paired-advantage estimator ([ADR-0035](docs/adr/0035-vine-paired-advantage-ppo.md)) rather than Suphx's high-variance importance-weighted gradient. See [ADR-0036](docs/adr/0036-pmcpa-runtime-policy-adaptation.md).
_Avoid_: pMCPA (bare — name it Run-time Policy Adaptation in prose), online fine-tune, test-time training, per-round PPO.

**Behavioral Telemetry**:
The per-Agent behavioral-rate panel — *how* an Agent plays, orthogonal to the strength the **Tournament Matrix** measures. Metrics: `bomb_per_round`, `bomb_when_legal_rate` (of Play decisions where a Bomb was legal, the fraction that Bombed — the headline soft-policy diagnostic), `tichu_call_rate` / `tichu_success_rate`, `grand_call_rate` / `grand_success_rate`, `trick_win_rate` (neutral 0.25 at a homogeneous 4-seat table), `out_first_rate` (neutral 0.25), `slam_rate`, `caller_passivity_rate` (as a Tichu/GT caller following an opponent with a legal beat, the fraction of tricks ceded by Passing) and its `caller_bomb_passivity_rate` subset (beat was a Bomb — a near-pure error rate). The caller-passivity metrics quantified the play-policy's bomb/strong-combo undervaluation — see [docs/notes/2026-06-03-caller-passivity-bomb-undervaluation.md]. **`slam_rate` read 0 on every run before 2026-09-26**: the telemetry dropped the Round-ending finisher (`_finalise_round` resets `out_order` in that same step), so a Slam's out order held one seat; fixed, with a regression test. Training, the gate and the Tournament never read it. Captured per-Round per-seat by `play_full_round(..., collect_telemetry=True)` (a zero-overhead opt-in side-channel; the Tournament hot path leaves it off), aggregated in self-play by [tichu_eval/behavioral.py](src/tichu_eval/behavioral.py), exposed as `eval_matrix --mode behavioral` ([configs/eval_behavioral_v5.yaml](configs/eval_behavioral_v5.yaml)). The engine surfaces the trick winner via the previously-unused `step` `info` dict (`{"trick_winner", "trick_points"}`) — also the reward-shaping hook for **PPO Refine**. Built first as the diagnostic instrument for the soft-policy / never-bombs hypothesis, reused later as the PPO Refine tuning dashboard (RL is tuned by watching behavior drift, not win-rate alone).
_Avoid_: eval stats, metrics dump.

**Behavioral Drift Benchmark**:
A per-metric comparison of **how** a **Subject Agent** (e.g. the co-train champion) plays versus its **BC** origin — a descriptive map of where the policy drifted, not a blunder hunt and not a strength measure (the **Tournament Matrix** owns strength). Primary design is **Fixed-Opponent**: each Subject team (both partner seats = the Subject) plays the **same** BC opponent team over the **same** Starting-Position Pool deals with **Seat-Swap**, and only the Subject team's seats are measured — the BC arm is BC+BC vs BC+BC, the champion arm is Champion+Champion vs BC+BC. Identical opponents make any difference attributable to the Subject's own behavior, and shared deals give per-deal paired differences for the CI. A secondary **self-play** column (the Subject at a homogeneous four-seat table, as **Behavioral Telemetry** does) answers the different question "what table does this policy create?" and is never read as the primary comparison. "The BC" here means the Subject's own **warm-start stack** (every net exactly as the co-train run started from it — for the v7 champion that is the v7 play BC plus the widened Schupfen / Tichu / Grand nets), never a run's `_bc_opponent.pt`, so the table shows drift the training produced and nothing else. Both agents run greedy at the Subject's training **Skill Decile**, with the full Feature Vector. Every metric is reported as **Exposure** + **Conditional Rate** per arm plus a paired Δ, with a deal-cluster bootstrap 95% CI and a Benjamini–Hochberg survival flag across the whole panel. Metrics are computed **offline** from a per-Decision log (all 6 Decisions) plus a per-Round outcome log, never counted in the play loop. No real Subject is read until an **A/A Null Run** passes. Designed in the grilling session of 2026-09-26; built as `tichu_eval.drift_*` + `tichu_training.cli.drift_benchmark` ([configs/drift_v7_iter15360.yaml](configs/drift_v7_iter15360.yaml)).
_Avoid_: behavior diff, style benchmark, "reference field" for the BC opponents (**Reference Field** is the Vine continuation policy).

**Exposure**:
How often a metric's situation arises for an Agent — opportunities per 100 seat-Rounds (e.g. "partner has called Tichu and holds the Trick, and I have a legal beat"). Reported beside every **Conditional Rate** because a policy changes the situations it reaches, not only what it does in them; a Δ in the rate alone conflates the two.
_Avoid_: frequency (bare), opportunity count.

**Conditional Rate**:
Events ÷ opportunities for one metric, computed as a ratio of sums over all opportunities (never a mean of per-deal rates), resampled by deal for its CI. Suppressed below ~200 opportunities.
_Avoid_: rate (bare) when an Exposure is in play, percentage.

**Synthetic Game**:
A **Game** assembled by chaining independent benchmark Round results in Pool order until a team reaches 1000 (higher total wins; a tie plays on), rather than played by a game loop. **One Round per deal**: a deal's two Seat-Swap halves are near-mirror images (exact mirrors in the BC arm), and chaining both made consecutive Rounds cancel — games ran 10.67 Rounds against 9.49 in human BSW games (9.21 once fixed). Exact **only for score-blind Agents** — every current net sees round-local scores only (`round_local_team_scores`), so a Round plays out identically at 0–0 and 950–900. A score-aware Checkpoint invalidates it and must be benchmarked with a real game loop.
_Avoid_: simulated game (bare), game loop (it isn't one).

**Partner Overtake**:
A non-Pass Play made while one's **partner** currently holds the Trick (`Trick.leader` is the current winner, not the opener). The **Caller Partner Overtake** subset is the one where that partner has called Tichu or Grand Tichu. Counted by **Behavioral Telemetry** as `partner_steal_*` — the code name; "steal" presumes it is an error, which a Partner Overtake need not be.
_Avoid_: steal, taking over, overtrumping.

**A/A Null Run**:
The **Behavioral Drift Benchmark**'s acceptance gate: the BC arm played on two **disjoint** deal sets (Pool seeds `s` and `s + n` — a Pool deals `seed + i`, so seed `s + 1` would overlap almost entirely) and paired by deal index. Never the BC as its own Subject on shared deals: greedy agents make that the same games twice, every Δ exactly 0, which tests nothing. Passes only if ~95%+ of Δ CIs cover 0, zero metrics survive Benjamini–Hochberg, the Synthetic-Game win rate is 50% within CI, and the shared rates match **Behavioral Telemetry** on the same Rounds. Exists because a pairing or denominator bug across ~60 metrics would manufacture confident false drift (the gate-CI false-null history).
_Avoid_: sanity run, null test (bare).

**Behavior Sensitivity Probe**:
The interventional follow-up to the **Behavioral Drift Benchmark**: which of a Subject's behaviors, nudged, change its strength? Each treatment arm is the Subject with a **Behavior Bias** on one **Lever**, at +δ or −δ; it and an unbiased reference arm each play the same opponents (the Subject's BC) over the same Pool deals with **Seat-Swap**, paired deal-for-deal, and are read through the drift benchmark's statistics (ΔEV per Round, Δ of the Lever's **Conditional Rate**, their ratio as the slope; Holm across arms). Never a regression of Round EV on the drift metrics — that measures deal quality. δ is frozen per Lever by a calibration pass over baseline logit gaps on a disjoint deal set, before any EV is read. Pre-registered 2026-09-27 ([note](docs/notes/2026-09-27-behavior-sensitivity-preregistration.md)); built as `tichu_eval.behavior_sensitivity` + `tichu_training.cli.behavior_sensitivity`.
_Avoid_: sensitivity analysis (bare), ablation, heuristic probe (those force one prescribed action).

**Behavior Bias**:
δ added to the play logits of a **Lever**'s target actions, in that Lever's situation only, before the greedy argmax (`ml_biased`). Flips exactly the Decisions whose best target and best non-target action are within δ — the marginal ones — and leaves every other Decision the Subject's own. δ = 0 is the Subject exactly.
_Avoid_: logit bias (bare), nudge, forced action.

**Shrink-and-Perturb Probe** (pre-registered 2026-10-10; CLOSED 2026-10-12: arm P v2 slid from −5.3 to −11.0 vs the source champion and never recovered, so training from random and reset-style levers are dead and the plateau is signal-limited):
Tests whether the co-train plateau is set by **where training started** (a basin around the BC, or lost plasticity) or by the learning signal. It is the deciding experiment for training from random (tabula rasa), which only helps in the first case. Arm P blends the champion's play net toward a fresh init (`p ← α·p + β·p_fresh`) and re-trains with the co-train recipe, leash off, with the run's champion seeded as the unperturbed source. Arm C is the same run with the champion unperturbed (α=1). α is chosen by the **Blend Calibration** before training: the smallest α whose blend scores in [−15, −3] vs the source at iteration 0 (v7: α=0.9, −5.3; the uncalibrated α=0.6 scored −120.6 and confounded arm P v1). Read by a 40k-deal paired ship-check of each arm's final champion vs the source champion. [memo](docs/notes/2026-10-10-train-from-random-options-memo.md); built as `tichu_training.shrink_perturb` + `scripts/shrink_perturb_champion.py` + `scripts/calibrate_shrink_perturb.py`.
_Avoid_: reset, re-init (a full reset is training from random; this keeps most of the weights).

**Lever**:
One behavior as a situation plus a target class of Play actions (e.g. "an opponent holds the Trick and a beat is legal" + Pass). The Lever's **Conditional Rate** is the drift metric cell the bias moves.
_Avoid_: knob, metric (a metric measures; a Lever is what is perturbed).

### Phase 2 / search terms

**Rule:** "search" used bare for the Phase-2 lever is banned — it is **PIMC** (the algorithm) producing a **Search Agent** (the strategy). All terms below are proposed in [ADR-0030](docs/adr/0030-phase-2-search-design.md); v1 is a latency-free offline strength experiment, not a served tier.

**PIMC** (Perfect-Information Monte-Carlo search):
The Phase-2 algorithm. From an **Observation**, sample K **Determinized Worlds** from the **Belief Model**, run an independent **PUCT**-MCTS to completion in each, sum root visit counts across worlds, and pick the argmax **Intent**. Chosen over single-tree ISMCTS for v1 (simpler, parallelizes onto the [ADR-0026] process pool, consumes the Belief Model as designed); its strategy-fusion weakness is the documented ISMCTS escalation. Runs on **frozen** nets — no learning in v1 (AlphaZero-style self-play training is a later phase).
_Avoid_: MCTS (bare), AlphaZero, tree search, lookahead.

**Determinized World**:
A perfect-information `GameState` sampled from an **Observation** — the acting Player's real **Hand** plus a constraint-respecting assignment of every unseen card to the three opponents (honoring their known `hand_sizes`, shown voids, and the Mahjong Wish obligation), drawn to match the **Belief Model**'s per-card marginals. The unit a single MCTS tree searches.
_Avoid_: world, sample, hypothesis, particle, determinization (use the noun "Determinized World").

**Search Agent**:
An **Agent** whose `act` runs **PIMC** over the frozen `master` Policy Network (the **PUCT** prior), Belief Model (the **Determinized World** sampler), and rules engine (the simulator). The opponents and partner are simulated *in-tree* by the frozen `master` policy as environment dynamics — only the root seat's own Decisions branch. Leaf value is a **Leaf Rollout**. The strategy v1 measures against `master`.
_Avoid_: MCTS agent, search bot, PIMC agent (use **Search Agent**).

**Leaf Rollout**:
The v1 leaf evaluator: from a tree leaf, continue the frozen-`master` policy-driven simulation of the **Determinized World** to round-terminal (`_finalise_round`) and back up the actual `round_outcome` (team-relative, includes the ±100/±200 call bonus). Unbiased within the world; trusts only the engine and the `master` policy, not the off-distribution critic. The frozen critic / **Value Baseline** as a depth-truncated bootstrap is the documented variance-reduction escalation, not the v1 default.
_Avoid_: rollout (bare), playout, leaf eval, value bootstrap.

**Search + Learning loop**:
The Phase-2 escalation ([ADR-0031](docs/adr/0031-search-and-learning-loop.md)) after search-only on frozen nets was falsified: **PIMC** self-play generates targets (root visit-distribution for the play head, `round_outcome` for the value) on which the Policy Network *and* **Value Baseline** are retrained, iterated over **Generations**. The value/policy are *discovered by search*, not regressed from the soft policy — the only mechanism that escapes the frozen-value passivity ceiling.
_Avoid_: AlphaZero (bare — name the loop), RL fine-tune, online training.

**Generation**:
One cycle of the **Search + Learning loop** — self-play with the current `(policy, critic)`, retrain both on the produced targets, export, evaluate, and gate promotion to the next Generation on strength-non-regression vs `master`.
_Avoid_: epoch, iteration, round (a Round is one deal — distinct).

### Phase 2 / human-regularized planning terms

**Rule:** these are a **different family** from the **PIMC** line above — human/anchor-regularized planning (the Cicero / Suphx lineage), not perfect-information Monte-Carlo tree search. Never call **piKL** "search" bare (that bare word is reserved for PIMC) and never call it MCTS — it runs **no tree** and takes **no per-world argmax**. **CLOSED — built, run, and falsified** ([ADR-0037](docs/adr/0037-pikl-inference-time-anchored-search.md)): −58/round, the rollout `Q`'s τ-continuation is self-inconsistent with the deployed policy (the same family that closed the vine / pMCPA / search-and-learning levers). The vocabulary is retained for the closed record.

**piKL** (KL-regularized better-response, proposed):
The inference-time planning method `π_i(a) ∝ τ_i(a) · exp(Q_i(a) / λ_i)` — re-weight the **BC Anchor**'s action distribution by an advantage `Q`, leashed toward the anchor by `λ`. `λ→∞` = pure anchor (BC); `λ→0` = unregularized better-response. Converges to NE in 2-player-zero-sum, **CCE in general/many-player** games — the graceful degradation that lets it fit 4-player partnership Tichu where the **PIMC**/ReBeL/CFR lineage is mathematically restricted to 2p0s. **Structurally outside the closed-lever failure family** ([ADR-0031](docs/adr/0031-search-and-learning-loop.md)/[ADR-0035](docs/adr/0035-vine-paired-advantage-ppo.md)/[ADR-0036](docs/adr/0036-pmcpa-runtime-policy-adaptation.md)): the field is the **frozen** anchor (no self-play **co-drift**) and no weights are updated (no θ_a deviation) — it is the *inference-time realization* of the frozen-reference successor ADR-0035 left unbuilt. Distinct from **PIMC** (no tree, no per-world argmax → no strategy fusion; piKL emits a single info-set policy marginalized over **Determinized Worlds**). The full locked design (rollout-`Q`, Play-first, standardized-`Q` λ, coverage pre-gate, bands) is [ADR-0037](docs/adr/0037-pikl-inference-time-anchored-search.md). Source: Jacob et al., ICML 2022 (arXiv:2112.07544); Cicero/Diplomacy precedent.
_Avoid_: search (bare — reserved for PIMC), MCTS, anchored softmax (that names only the closed form, not the method), KL-search.

**BC Anchor** (τ, proposed):
The **frozen** behaviour-cloned policy that **piKL** both regularizes toward (the `τ` in `π ∝ τ·exp(Q/λ)`) and simulates the field with (partner + opponents continue as τ in the `Q` rollout). Concretely the served **Policy Network** play head for v1 (the **Schupfen Network** when piKL extends to Schupfen). Its frozenness is **load-bearing safety, not a limitation** — the re-anchored vine's −23.59 ([ADR-0035](docs/adr/0035-vine-paired-advantage-ppo.md)) proved that letting the field drift is what breaks the estimator. Must **never** be a PPO / self-play / adapting policy (the Cicero off-convention failure).
_Avoid_: prior, reference policy, frozen policy (bare), anchor (bare — qualify as BC Anchor).

**piKL Q**:
The advantage `Q(a)` that **piKL** re-weights the **BC Anchor** by — for v1, the **Leaf-Rollout** estimator: from the post-action successor, play the **Determinized World** to terminal under the frozen **BC Anchor** on all four seats and average `round_outcome` over worlds (the **blunder-miner**'s luck-cancelled paired signal, the one value estimate proven to rank actions correctly). The **Perfect-Info Critic** / observable **Value Baseline** as a rollout-free leaf evaluator is the documented variance-reduction escalation, **gated** on a pre-check that it ranks the mined corrections correctly — not the v1 default.
_Avoid_: Q-value (bare), value, advantage (bare — those collide with critic/AWR terms).

**piKL Agent** (proposed):
The **Agent** whose `act` runs **piKL** over the frozen **BC Anchor** — the strategy v1 measures against `master` in the **Tournament**. A latency-bearing offline strength experiment first (like the **Search Agent**), not a served **Difficulty** tier in v1.
_Avoid_: piKL bot, anchored agent.

### Vine / paired-advantage terms

**Vine**:
The play-head advantage estimator of [ADR-0035](docs/adr/0035-vine-paired-advantage-ppo.md): dedicated deterministic games in which, at sampled Play Decisions, candidate actions are forced and played out to round end **in the same world**, the advantage being each branch's return relative to the per-decision branch mean — luck-free across branches, zero estimator variance given the world. Vine rows REPLACE the play head's GAE group. Fixed-anchor vine was safe-but-ball-capped; blind re-anchoring died of self-play co-drift (−23.59).
_Avoid_: paired PPO, branch PPO, counterfactual PPO.

**Reference Field**:
The **frozen** policy that plays **all four seats** of every Vine branch continuation (v3, the frozen-reference successor — [ADR-0040](docs/adr/0040-frozen-reference-vine-pooled-ratchet.md)). It is the rolling gate champion: frozen between promotions, and advanced **atomically with the champion and the play KL-anchor** when — and only when — the greedy gate promotes on a CI-validated win. **Invariant: the Reference Field may only ever be set to weights that have passed the greedy gate — never advanced on a timer, never the live learner.** That invariant is the entire difference between v3 and the co-drift death of ADR-0035's re-anchoring escalation.
_Avoid_: field (bare), sparring partner, evaluator (bare), frozen policy (bare).

**Pooled Verdict**:
The greedy gate's cumulative promotion mode ([ADR-0040](docs/adr/0040-frozen-reference-vine-pooled-ratchet.md)): per-window margins **accumulate across consecutive windows against the unchanged champion** (fresh deals each window make pooling valid), the verdict is drawn on the pooled sample each window, promotion fires on pooled CI_lo > 0, and the pool resets on promotion. Exists because the per-window gate needs a true +~5 edge at n=8,192 while a KL-ball step of real improvement is +0.5–2 — without pooling, the ratchet's minimum bankable step exceeds the mechanism's natural step size and provable-but-small gains can never bank (the measured λ=1-arm stall signature).
_Avoid_: cumulative gate (bare), window pooling (bare), rolling verdict.

### Blunder-mining / correction terms

**Rule:** these name an **evaluation-side** instrument and the training stage built on it. Never call a tier-2 verdict a **Leaf Rollout** or a **Vine** advantage — those are the same playout machinery used as a *value estimate*; a tier-2 verdict is a *label*. And never call **Preference Correction** "distillation" — that names the CE mechanism killed on 2026-06-11.

**Blunder Miner**:
The two-tier counterfactual-replay component ([tichu_training/search/blunder_miner.py](src/tichu_training/search/blunder_miner.py) + [scripts/mine_blunders.py](scripts/mine_blunders.py)). **Tier 1** forces each of the policy's top-4 alternative **Intents** in the **true** self-play world and records the hindsight `delta`; **Tier 2** re-plays chosen-vs-alternative across 24 **Determinized Worlds** sampled from the actor's **PrivateState**. Deterministic (argmax) agents make tier 1 exact rather than estimated.
_Avoid_: miner (bare), mistake finder, counterfactual search.

**Delta Band**:
One of the three tier-1 hindsight-delta strata used for stratified verification — `[15,50)`, `[50,150)`, `[150,400)` — plus the `|δ| ≤ 5` **Control Band** that measures the false-positive rate rather than assuming it. Band membership is a property of the **Decision** (best alternative), not of a branch. A per-Round rate is only comparable across runs when it is each band's survival rate extrapolated back to that band's population.
_Avoid_: bucket, tier (Tier means the miner's two stages), bin.

**Verified Correction**:
A `(Play Decision, chosen Intent, alternative Intent)` triple where the alternative won **≥70% of 24 Determinized Worlds at mean δ ≥ +15** — "the agent should have known better without seeing hidden cards".
_Avoid_: blunder (that names the Decision, not the label), correction (bare), fix.

**Verified Non-Correction**:
The same triple, tier-2 screened, that **failed** that criterion — "this alternative is not provably better than what the policy already does". Outnumbers Verified Corrections roughly **17:1** and was discarded by every miner run before 2026-07. Not a statement that the chosen action is optimal, only that this alternative does not beat it.
_Avoid_: negative (bare), rejected candidate, false positive (that names a Control-Band survivor).

**Correction Corpus**:
The Verified Corrections **and** Verified Non-Corrections from one tier-2 sweep of one policy. **Policy-relative**: valid only for the **Checkpoint** whose argmax produced `chosen`, and only under continuations by that same policy on all four seats. A Corpus mined against one Checkpoint is invalid for any other.
_Avoid_: correction set, blunder corpus, training corrections.

**Preference Correction** (proposed):
The training stage that consumes a Correction Corpus + a Checkpoint and applies a **sign-verified pairwise ordering** on the `(chosen, alternative)` logits — asserting an ordering on one pair per row, never a target distribution over the **Action Space**. Distinct from **AWR Refine** (offline, corpus-bounded), from **PPO Refine** / **Full-Stack Co-Training** (self-play gradient), and from the CE-distillation killed 2026-06-11 (which had no negative class and regularised the wrong distribution). See [ADR-0042](docs/adr/0042-preference-correction.md).
_Avoid_: distillation, mine→distill, fine-tune, correction training.

**Corrected Checkpoint** (proposed):
A Checkpoint produced by **Preference Correction**. Byte-compatible with BC / **Refined** / **Sharpened** Checkpoints — same **Trunk** + Heads payload shape, so it is a drop-in **Difficulty**-tier swap.
_Avoid_: distilled checkpoint, patched model.

### Information-ceiling terms

**Rule:** this family measures **how much an Agent's EV would rise if it knew more about the hidden hands** — it is *not* **PIMC** and must never be called search. The distinction is load-bearing: PIMC takes a **per-world argmax** (strategy fusion — the defect that falsified it in [ADR-0030](docs/adr/0030-phase-2-search-design.md)/[ADR-0031](docs/adr/0031-search-and-learning-loop.md)); an **Oracle Chooser** commits to **one action across all worlds** and is fusion-free by construction. There is no tree, no PUCT, no visit count. Proposed in the grilling session of 2026-07-26.

**Oracle Chooser**:
The measurement instrument family: **one** seat replaces its Policy Network's argmax with `argmax_a Q(a)`, where `Q(a)` is the exact team-relative round outcome from forcing `a` and playing out under the **frozen** champion at every other seat *and at that seat's own later turns* (`blunder_miner.playout_from`). Because every other seat is frozen and deterministic, the improved seat faces a fixed MDP, so this is one exact step of **policy iteration** and `V' ≥ V` is *guaranteed*, not hoped for — the property that every prior oracle instrument on this project lacked (**pMCPA** −67.83, **piKL** −58.66, both negative because their estimator assumed a continuation the agent then abandoned). Exactly **one** seat is upgraded: upgrading both team seats is a joint policy change with no guarantee.
_Avoid_: cheating agent, oracle agent (bare), perfect-info policy, search, PIMC.

**True-World Chooser**:
The **Oracle Chooser** variant whose `Q` is a single exact playout in the **true** `GameState`. Measures the *absolute* ceiling of hidden-card knowledge. **Not reachable by any Belief Model** — acting on the one true world is per-world divergence, i.e. strategy fusion. Diagnostic only, never a build target.
_Avoid_: perfect-info policy, maphack agent, cheating ceiling.

**Belief-Optimal Chooser**:
The **Oracle Chooser** variant whose `Q(a)` is the **mean** outcome over K **Determinized Worlds** drawn consistent with the acting seat's **Observation** — an unbiased estimate of `Q(infoset, a)` under the frozen continuation, so its argmax is one step of policy iteration in *info-set* space. Fusion-free: one action is committed across all K worlds. Two variants, and their **difference is the deliverable**: **belief-off** (worlds uniform over card-counting constraints — hand sizes, shown voids, Mahjong wish) is the ceiling of an agent with *no* opponent model; **belief-on** (worlds drawn to the **Belief Model**'s marginals) is the ceiling *with* one.
_Avoid_: PIMC, belief search, world-averaged search, perfect belief.

**Belief EV Value**:
`D_on − D_off` — the tournament-point gap between the belief-on and belief-off **Belief-Optimal Chooser**s, both measured against the same frozen champion. The **only** number that prices the opponent-modelling program in ship units: it is what the existing **Belief Model** is worth when consumed *optimally* at action-selection time, with no training and no deployment loss. All prior belief evidence is in prediction-accuracy units, which no ship decision can consume.
_Avoid_: belief gain, belief lift, belief headroom.

**Disambiguation Factor**:
`(D_on − D_off) / (D_true − D_off)` — the share of the unreachable true-world advantage that an actual posterior recovers. Converts the structural "a distribution can never equal the truth" argument into a measured ratio on this game with this agent. The **Blunder Miner**'s **96–99% of tier-1 true-world-winning alternatives evaporate across observation-consistent worlds** (i.e. they are **Verified Non-Corrections**) ([note](docs/notes/2026-06-11-blunder-mining-counterfactual-replay.md)) is the prior estimate this quantity replaces with an EV-unit measurement.
_Avoid_: information gap, belief loss, hindsight ratio.

### Featurizer v7 terms

**Rule:** v7 is **additive** — `featurize(...)[:591]` is byte-identical to a v6 **Feature Vector**. That is a load-bearing invariant, not a convenience: it is what lets a v6 **Checkpoint** (notably the served `cpfix3328`) stay in the co-train rollout and the promotion gate behind a **v6-View Prefix** instead of a frozen second featurizer. Proposed in the grilling session of 2026-08-01; see [ADR-0044](docs/adr/0044-featurizer-v7-rich-history-legal-mask-forced-row-drop.md).

**Rich History Block**:
The 233-dim v7 section (3 opponents × 59 + 56 play-order) recording decline **context** (who was winning when a seat declined), declined combo **length**, declined **bombs**, trick **stakes**, the **Wish Void**, and per-card play order — a strict superset of ADR-0028's 27-dim B-core, which v7 keeps rather than reclaims. Accumulated **engine-side** on `PublicState` like the v6 channels, stored raw and normalised by the featurizer.
_Avoid_: history block (ambiguous with ADR-0028's deleted belief-input block), rich history features, opponent model.

**Wish Void**:
The one **certainty** in the **Rich History Block**: an opponent is proven void in the wished rank only when it **led** under an active Mahjong Wish without playing that rank. Following and passing are **evidence, not proof** — `_apply_wish` restricts to wish-fulfilling actions only *among already-legal ones*, so a seat that could not legally play the rank anyway proves nothing. The soundness is narrow and deliberate; widening it silently converts a certainty into a guess.
_Avoid_: void, known void, wish evidence (the soft channel is separate and is not proof).

**Legal-Mask Trunk Input**:
The raw 1809-wide legal-**Intent** mask fed to the **Policy Network**'s trunk as *input*, in addition to its long-standing use as an *output* mask in `masked_cross_entropy` / `sample_masked`. A **model-arch flag**, not a featurizer section — the mask is already bit-packed in the bundle, so it costs no disk and no `FEATURIZER_VERSION` bump. Zero-filled on non-play rows. Never fed to the **Perfect-Info Critic**, which can derive legality exactly.
_Avoid_: mask features, legal actions input, action mask (bare — say output mask or trunk input).

**Forced Play Decision**:
A **Play** Decision with exactly **one legal Intent** (`legal_mask.sum() == 1`) — ~39% of play rows. It carries **zero BC gradient** by construction (the masked softmax puts probability 1 on the single legal Intent, so `nll = 0`), inflates reported top-1, and diluted GAE credit before the rollout skip. Dropped from the v7 corpus at materialise time, skipped in the rollout, and skipped at inference.
_Avoid_: singleton decision, trivial move, no-choice state.

**v6-View Prefix**:
`feats[:, :591]` — the slice of a v7 **Feature Vector** that reproduces a v6 one exactly. It is the property that makes **Net Widening** function-preserving; in practice a v6 **Checkpoint** acts inside a v7 process as a widened net, and nothing slices the vector at run time. The cheap alternative to the `featurizer_v5_frozen.py` pattern, available only because v7 is additive — it ends at v8.
_Avoid_: v6 compatibility mode, featurizer downgrade, backward-compatible featurizer.

**Net Widening**:
Warm-starting a v7-shaped net from a v6 **Checkpoint** by copying the v6 weights into the new first layer and **zero-initialising** the added input columns — **exactly** function-preserving at init, not approximately. Used for the **Call Networks** at v7, and held in reserve as the fallback route for warm-starting the co-train from `cpfix3328` itself. The cost is that zero-initialised columns carry no supervised signal, so a widened net must discover the new inputs from the RL gradient alone.
_Avoid_: net2net, transfer, resize, upcast.

### Featurizer v8 terms

**Rule:** v8 is **not additive**. Every per-seat section is re-indexed, so no prefix of a v8 **Feature Vector** reproduces a v6 or v7 one, and neither the **v6-View Prefix** nor **Net Widening** can carry an older **Checkpoint** into a v8 process — an older Checkpoint acts there only through a frozen v7 featurizer. Proposed in the grilling session of 2026-11-14; see [ADR-0046](docs/adr/0046-featurizer-v8-non-additive-seat-relative.md).

**Seat-Relative Encoding**:
Every per-seat section of the **Feature Vector** is ordered from the acting seat's point of view — me, next, partner, previous — and team sections as mine, theirs. The net is never told which absolute seat it occupies, so rotating all four seats of a **PrivateState** leaves its Feature Vector unchanged. Partly true since v6; true of every section from v8.
_Avoid_: rotation invariance (that is the property, not the encoding), canonical seat, seat normalisation.

**Seat To Act**:
The seat whose turn it is, expressed in **Seat-Relative Encoding** — "me" on an ordinary turn, another seat when the acting seat is being polled in a **Bomb Window**. Replaces the absolute current-player one-hot at v8. At the **Grand Tichu** decision it is always "me".
_Avoid_: current player (the engine's absolute seat), turn flag, is-my-turn.

**v8 Rider**:
A change that leaves the **Feature Vector** layout alone but alters how training rows are built, and is therefore bundled into the v8 re-materialise and retrain. It does not bump the featurizer version on its own.
_Avoid_: v8 feature, v8 section.

### Out-of-turn bomb terms

Proposed in the grilling session of 2026-11-09 (handoff "V8 — out-of-turn bombs"). Lifts the on-turn-only descope of [ADR-0029](docs/adr/0029-ppo-refine-design.md) / [ADR-0030](docs/adr/0030-phase-2-search-design.md).

**Bomb Interrupt**:
A **Bomb** played by a seat that is **not** the current player — either over a live **Trick** or as a preempt into an empty one. The engine's `BombInterrupt`; in the **Action Space** it is the same bomb **Intent** as an on-turn bomb.
_Avoid_: out-of-turn play (bare), OOT action, interrupt (bare — say **Bomb Interrupt** or **Bomb Window**).

**Bomb Window**:
An out-of-turn chance to bomb, offered to one seat — "bomb now, or Pass?". Adopted verbatim from the `tichu-nuxt` arena contract (its GLOSSARY + ADR-0011, `docs/arena-log.md`) so training, the website and the arena play one game. Windows open after every **Play** (never after an ordinary Pass, never after the Dog, never while a Wish or Dragon give is pending, never into an empty Trick), for each seat that is not out, is neither the seat that just played nor the seat now to act, and holds a Bomb that beats the new top — in turn order from the player; the first Bomb taken ends that round of windows, which then re-open on the Bomb, in turn order from the bomber. A Bomb taken in a Bomb Window carries the seat's Tichu Call if it is that seat's first card play. A bomb on one's own turn is a Play, never a Bomb Window. Served through honest (non-spoofed `current_player`) polls to `/act`. Since [ADR-0047](docs/adr/0047-final-pass-bomb-window.md) a window also opens at the **closing Pass**: before the Pass that would close a Trick is stepped, every seat but the Trick's owner holding a beating Bomb is asked on the **Closing State**, in turn order from the passer's left (the passer last). Since [ADR-0048](docs/adr/0048-dragon-owner-bombs-own-dragon.md) the owner is asked too, first, when the Trick's top is a single Dragon, so it can bomb its own Dragon instead of giving the Trick away. Because that owner holds the turn, tell a window seat with `legality.is_bomb_window_seat`, never `seat != current_player`.
_Avoid_: interrupt poll, bomb poll, bomb check, interrupt window.

**Closing State**:
The state after a Pass that closes a Trick, with the Trick still open and the turn back with its owner ([ADR-0047](docs/adr/0047-final-pass-bomb-window.md)). Exists only for the final-pass **Bomb Window**: a Bomb taken there wins the whole Trick; if every seat declines, the Pass is stepped and the Trick resolves as usual. Built by `engine.final_pass_window`.
_Avoid_: pending trick end, trick-over state.

**Interrupt Cotrain**:
The co-train lineage that polls non-current seats for **Bomb Interrupts** during rollout, on the **v7** Feature Vector and trunk. It is **not** a featurizer version: in this repo `vN` names the **Featurizer** only, so the informal "V8" of the 2026-11-09 handoff is this lineage, not a v8 featurizer.
_Avoid_: V8, v8 agent, OOT model. See [ADR-0045](docs/adr/0045-interrupt-cotrain-bomb-windows-always-on.md).

### Endgame / claim terms

These are **deterministic, card-counted certainties**, categorically distinct from the Monte-Carlo **PIMC** vocabulary (**Determinized World**, **Leaf Rollout**) — never describe a claim-solver result as a "search" or a "rollout". Proposed in the grilling session of 2026-06-05 as the direction after the entire Phase-2 search / search+learning line was empirically falsified (see [ADR-0031](docs/adr/0031-search-and-learning-loop.md) "Final synthesis").

**Slam** (Doppelsieg):
A team taking **both** the 1st and 2nd out-positions of a Round before either opponent goes out. The Round ends immediately and the team scores **+200**, card points irrelevant. Tracked via `out_order` on PublicState; the engine ends the Round the moment a Slam completes (the doppelsieg double-finalise bug was fixed in [ADR-0030](docs/adr/0030-phase-2-search-design.md) Phase A). Surfaced as `slam_rate` in **Behavioral Telemetry**.
_Avoid_: double victory, 1-2 finish, doppelsieg (use the English **Slam** in prose; Doppelsieg only as the BSW-log term).

**Unseen Cards**:
The cards neither in the acting Player's **Hand** nor yet played this Round — `fresh_deck − hand − public.played_cards_this_round`. **Exact common knowledge**: every seat computes it directly from **PublicState**, with no inference. Distinct from the **Belief Model**, which is a *probability distribution* over how the Unseen Cards split among opponents — the Unseen *set* is certain, its *partition* is not.
_Avoid_: remaining cards, live cards, unknown cards, belief.

**Unbeatable Lead**:
A **Combination** that, led into an empty **Trick**, no opponent can legally beat — no higher same-type Combination and no **Bomb** is formable from the **Unseen Cards**. A card-counting certainty (worst-case over all opponents pooled into one adversary — exact for a single Trick), not a probability. The single-trick primitive an endgame claim-solver is built on.
_Avoid_: safe play, sure winner, unbeatable card.

**Guaranteed Out**:
A line by which the acting Player empties their **Hand** against **worst-case adversarial play by all three other seats** — partner included; a guarantee that relies on the partner stepping aside is not a guarantee — quantified over every assignment of the **Unseen Cards** to the opponents consistent with their `hand_sizes`, the seen-card mask, and any Mahjong wish. Two cases: the **uninterrupted chain** (a sequence of **Unbeatable Leads** from the lead, so no opponent ever plays — the depth-0 case) and **regain-the-lead** (recursive: shed a beatable card, then *prove* a re-entry — e.g. holding the Dragon — forces the lead back against worst-case opponent leads; the Dragon is a guaranteed re-entry only when opponents are *forced* to lead into it, never by assumption). The *final* combo need not be unbeatable — playing your last card ends your round regardless. **Sound by construction — it never certifies a non-guaranteed out** (a false positive would corrupt any EV measurement built on it); recall is the negotiable axis, soundness is not. An endgame phenomenon: early, the large Unseen set leaves Bombs un-ruled-out.
_Avoid_: forced win, sure out, claim (the bridge term — use Guaranteed Out).

**Claim Solver**:
The deterministic component that detects an **Unbeatable Lead** and a **Guaranteed Out** from a **PrivateState** by card-counting the **Unseen Cards** — categorically distinct from the Monte-Carlo **PIMC** (no sampling, no **Determinized World**, no **Leaf Rollout**, no learned value). Its first use is a diagnostic **EV-probe**, not a deployed Agent: it fires on two triggers — a **Tichu / Grand-Tichu** caller holding a Guaranteed Out (fulfil the call), and `out_order == (partner,)`, the partner being the sole player out so a Guaranteed Out secures the **Slam**.
_Avoid_: endgame search, solver (bare), lookahead, claim search.

## Example dialogue

> **Game designer:** "When the user picks `hard`, they get a stronger AI than `medium`, right?"
> **Engineer:** "Yes — the gap comes from one of two levers the **Difficulty Spec** controls. Either a different **Checkpoint** (`hard`=**BC Checkpoint**, `master`=**Refined Checkpoint** — byte-compatible, same Trunk/Heads), or the *same* Checkpoint conditioned on a higher **Skill Decile** (e.g. `medium / hard / master` → Decile 3 / 6 / 9). It is *not* pinned to the **Neutral Skill Decile** — that's only the default when a tier sets no Decile."
> **Game designer:** "And `easy` is the worst-trained model?"
> **Engineer:** "No — `easy` is the **RuleAgent Baseline**. No Checkpoint at all. A weak ML model is *unpredictably* bad; a Baseline is *legibly* weak, which is more useful for new players."
>
> ---
>
> **Reviewer:** "Why does the BC Head output 1,809 things? There are only ~14 ranks."
> **Engineer:** "That's the **Action Space** size — the number of distinct **Intents** a player can express. One Intent per (combination-shape, rank, Phoenix-position) tuple. The **Resolver** picks specific suits afterwards. See [ADR-0002](docs/adr/0002-intent-level-action-space.md)."
>
> ---
>
> **New dev:** "The eval module talks about a deal pool — I thought 'deal' was a verb?"
> **Engineer:** "It is. The eval module was mis-named; the noun is **Starting Position**, the collection is the **Starting-Position Pool**. The rename landed in session 2026-05-25 — the module is now `tichu_eval/starting_position_pool.py` and the runner is `play_round()`."

### Flagged ambiguities

- "deal" used as both verb and noun (`play_deal()` named the Round-unit) — resolved: Deal is verb-only; the Round-unit is **Round**. `play_deal()` renamed to `play_round()` in session 2026-05-25.
- "hand" used for both cards-held and Round-unit — resolved: Hand is cards-held only.
- "round" vs "deal" vs "hand" — resolved: **Round**.
- "pass" used for both in-trick decline and pre-Round card exchange — resolved: **Pass** is in-trick only; pre-Round card exchange is **Schupfen**.
- `pass_card` / `wish_rank` / `dragon_give` (parquet shard names + BC head labels) — resolved: canonical names are **schupfen** / **wish** / **dragon_assignment**. Renames done in session 2026-05-25.
- "state" used bare across engine, training, and inference — resolved: always qualify (GameState / PublicState / PrivateState / Feature Vector / Wire PrivateState).
- "observation" — resolved: banned in Phase 1; **introduced in Phase 2** as the **PIMC** search root (a **PrivateState** enriched with the **Belief Model**'s opponent-card distribution, from which **Determinized Worlds** are sampled). See [ADR-0030](docs/adr/0030-phase-2-search-design.md).
- Type name `Action` exported by both `tichu_engine.legality` and `tichu_training.action_space` — resolved: canonical names are **ConcreteAction** and **Intent**. Renames done in session 2026-05-25.
- "combination" vs "intent" — resolved: **Combination** is engine-only (concrete cards); **Combination Intent** (or the specific intent class like `PlayPair`) is training/inference.
- "policy" used to mean both "the Agent as a function" and "the neural network inside an ML Agent" — resolved: bare **policy** is banned; the network is the **Policy Network** (in-game heads) or a **Call Network** (Tichu/Grand-Tichu).
- "player" used to mean both "an Agent" and "a seat at the table" — resolved: **Player** is a seat 0–3 only.
- "refinement" / "offline RL" / "AWR" used interchangeably for the same stage — resolved: stage is **AWR Refine**, output is a **Refined Checkpoint**, bare "refinement" is banned.
- "model" used for both the in-memory `nn.Module` and the on-disk file — resolved: **Model** is in-memory only; the file is the **Checkpoint**.
- "checkpoint" used to imply payload kind (e.g., "this is a BC checkpoint") even though the file format does not encode it — resolved: Checkpoint kind is determined by the loader's expectation, not the file itself. See [ADR-0004](docs/adr/0004-payload-agnostic-checkpoint.md).
- "skill weight" vs "skill conditioning" — resolved: the model is **conditioned** on Skill Decile via the Skill Embedding; **Sample Weight is unrelated to skill** in BC Training (always `1.0`).
- "deal" used as a noun in `tichu_eval` for "the synthetic starting position" — resolved: **Starting Position** is the noun; "deal" stays verb-only per §Game-layer terms. Module renamed to `tichu_eval/starting_position_pool.py` and `play_deal()` → `play_round()` in session 2026-05-25.
- "player handle" treated as game-stable (one tuple per `ParsedGame`) — resolved: handles are **per-round** (`ParsedRound.handles`), not per-game. Captures BSW mid-game player substitutions and **Anonymous Seats** correctly. `ParsedGame.handles` removed in session 2026-05-26. BC ingestion tolerates anonymous / substituted seats (Neutral Skill Decile); TrueSkill ingestion rejects them (per-identified-stable-game invariant). See [ADR-0010](docs/adr/0010-per-round-handles-with-asymmetric-tolerance.md).
- "forced" used for two different predicates — resolved: a **Forced Play Decision** is `legal_mask.sum() == 1` (one legal **Intent**, the BC/corpus predicate), while `rollout._forced_action` tests `len(legal_actions(state)) == 1` (one **ConcreteAction**). `|ConcreteAction| == 1` implies `|Intent| == 1` but **not the reverse** — one "Single 7" Intent can have two suited realisations — so the Intent-level set is strictly larger. Both are correct for their own purpose; neither may be assumed equal to the other. See [ADR-0044](docs/adr/0044-featurizer-v7-rich-history-legal-mask-forced-row-drop.md).
- "featurizer v7" naming two different feature sets — resolved: **v7 is [ADR-0044](docs/adr/0044-featurizer-v7-rich-history-legal-mask-forced-row-drop.md)** (**Rich History Block**). [ADR-0039](docs/adr/0039-featurizer-v7-trick-point-stakes-and-current-winner.md) proposed an unrelated v7 (trick point-stakes + current-trick winner), was **Rejected**, and never built — no `FEATURIZER_VERSION` ever shipped as `"v7"`, so the stamp was free to reclaim.
- "the legal mask is a featurizer change" — resolved: it is **not**. The **Legal-Mask Trunk Input** is a model-arch flag; the mask is already bit-packed in the materialised bundle, so it needs no `FEATURIZER_VERSION` bump, no re-materialisation, and no `SECTION_DIMS` entry.
- "parquet shards are the BC training input" — resolved: **the BSW archive is the training input**; parquet shards are a per-decision manifest carrying labels, `sample_weight`, `round_outcome`, and `player_handle`. Feature Vector and legal Intent mask are computed at train time by replaying the round from the archive. The schema's reserved `state` / `legal_actions_mask` / `skill_decile` columns are dead weight in v1 and slated for removal. Skill Decile is joined live against the TrueSkill ratings table by `player_handle`. See [ADR-0011](docs/adr/0011-bc-training-replay-on-the-fly.md).
- "parquet schema version is the same as featurizer version" — resolved: they are independent. `featurizer_version` versions the **Featurizer** (`featurize` function output) and nothing else. Parquet schema additions (e.g., `game_won` in v3) bump the **directory suffix** (`parquet_<scale>_v<N>`); featurizer_version is left untouched. Readers detect schema features by column-presence, not by string comparison. See [ADR-0013](docs/adr/0013-parquet-schema-versioned-by-directory.md).
- "game" used loosely for either a `ParsedGame` or a Tichu Game-to-1000 — resolved: a **Game** is a sequence of Rounds played to 1000; a `ParsedGame` is a Game iff at least one team's cumulative `ergebnis` reaches ≥ 1000 (a **Complete Game**). The remainder are **Incomplete Sessions** — included in BC labels (round-level data is intact) but excluded from the `"game"` Value Target.
- "schupfen is a BC head with `HEAD_LOGIT_DIMS['schupfen']=3`" — resolved: schupfen is a **standalone Schupfen Network**, same pattern as Call Networks. The 3-output stub in `bc/heads.py` is removed; the BC model now has three heads (play, wish, dragon_assignment). The `schupfen_00000.parquet` shard feeds `train_schupfen`, not `train_bc`. See [ADR-0012](docs/adr/0012-schupfen-is-a-standalone-network.md).
- "version" used loosely for both Featurizer Version and a model's training-run identity — resolved: a Tournament agent may mix networks from **different training runs / scales / epochs / checkpoints** freely, but **only at a single Featurizer Version**. Every export an MLAgent loads is asserted against the harness's global `FEATURIZER_VERSION` (`load_exported`), so featurizer-v3 and featurizer-v5 exports cannot coexist in one process — cross-Featurizer-Version comparison is two separate runs, not one matrix. See [ADR-0025](docs/adr/0025-full-strength-tournament-is-the-only-variant-and-includes-calls.md).
- "Schupfen provenance is hidden — the receiver can't know which seat passed which card" (ADR-0015 Finding 3) — **resolved: factually wrong about Tichu/BSW.** Schupfen passes to *specific seats* and is collected from *specific seats*; the face-down rule enforces *simultaneity* (no one commits after seeing others' passes), **not anonymity of source**. The receiver legitimately knows the provenance of all three received cards. So `schupfen_received` is *not* a rules violation — it is re-added (self-only) at featurizer v6. See [ADR-0038](docs/adr/0038-featurizer-v6-played-by-and-schupfen-received.md). (Note this is *self-only*: a player never sees what opponents passed *each other*.)
- "Tichu Call sees no Trick or public-play history" (ADR-0007 §rationale 1) — resolved: that's the upper bound at deal-time, not the actual featurise state. **Tichu Call featurises at the seat's first non-Pass Play state** (per-seat, symmetric across positives and negatives). May include up to ~3 prior Plays of public history. Grand-Tichu still featurises at the synthetic deal-time 8-card state. See [ADR-0018](docs/adr/0018-tichu-call-featurises-at-first-non-pass-play.md).
- "blunder rate" compared across mining runs without fixing the estimator — resolved 2026-07-29: a per-Round rate is **only** comparable when it is each **Delta Band**'s survival rate extrapolated back to that band's tier-1 population. The 2026-06-11 note's headline "~0.2–0.3 true blunders per Round" was a crude `5.3 decisions/Round × 3–7%` blend; on the band-population estimator that run is **0.374/Round**, so the iter_27008 ratio is **1.56×, not 2.3×**, at Fisher exact p = 0.211 with identical per-Round candidate populations. See [ADR-0042](docs/adr/0042-preference-correction.md).
- "correction" used for both a tier-2 *label* and the *training row* built from it — resolved: the label is a **Verified Correction**, the screened-and-failed peer is a **Verified Non-Correction**, and the pair of sets is a **Correction Corpus**. A Correction Corpus is policy-relative and is invalid for any Checkpoint other than the one it was mined against.
- **Trick leader = current winner** (NOT the opener) — resolved 2026-07-03, correcting an earlier wrong entry. `Trick.add_play` reassigns `leader = player` on **every** play ([state.py:53](src/tichu_engine/state.py)), so `Trick.leader` is always the player of the *last* Combination played = the **current trick winner** = `trick.plays[-1].player`. There is **no** separate "opener" tracked. Consequently a `current_trick_winner` feature is **byte-identical to the existing `trick_leader[4]`** (both are `(trick.leader - self) % 4`) and adds nothing — verified empirically (all 105,460 partner-winning contested rows had partner as leader; zero partner-overtook cases). This retires the H2 premise in [ADR-0039](docs/adr/0039-featurizer-v7-trick-point-stakes-and-current-winner.md). _Avoid_: calling `Trick.leader` the "opener" — it is the current top-holder.
