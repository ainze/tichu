# 2026-12-12 — Can a net learn what search finds? (pre-registration)

Written before the label run was started. Results and the closing decision are below.

**Outcome (2026-12-13): distillation closed by Andries.** The check passed its registered
bar, but both fitted nets then lost to the champion (-17.4 and -4.5 points a Round). The
labels came from uniformly sampled hidden hands, which misprice moves by about 10 points
per changed move compared with the real hands. Work continues on search during play.

**Question.** Value Search with 8 to 16 fair worlds adds about +7 to +9 a Round to
iter9728. November's fine-tune on 600k single-play-out comparisons added +1, inside
noise. Before building distillation: are search's picks repeatable, and can a net
predict them on deals it has not seen?

**Data.** Greedy self-play of the co-train champion iter26496 (four seats). Up to 6
sampled non-forced Play Decisions a deal, 20,000 deals from seed 40,000,000. Each
Decision: the policy's move plus its top 2 alternatives, all played out in the same 32
uniform worlds, with every world's score kept (`scripts/emit_search_labels.py`).

**Part 1, stability.** Split the 32 worlds into independent searches of 8 and of 16.
Report the override rate, how often a second search makes the same override, and the
gain per Decision measured on worlds that did *not* pick the move. That fresh gain
`G_search` (16 worlds) is what there is to distill.

**Part 2, learnability.** Fine-tune the champion's policy on the 32-world means with
`scripts/train_search_distill.py`. Hold out 20% of deals, split in two: one half picks
the settings and the epoch, the other is scored once. `G_net` is its gain per
Decision there, with a deal-clustered 95% CI.

**Decision rule.**

| Result | Next |
|---|---|
| `G_net` CI above 0 and at least 30% of `G_search` | Build distillation / expert iteration, then the seat-swap A/B |
| `G_net` CI above 0 but under 30% | Weak: compare label cost with serving search directly |
| `G_net` CI reaches 0 | Do not distill from this signal; serve search directly |

**Limits.** Scores are against sampled worlds with iter26496 in every seat, not real
deals or other opponents. Gain per Decision is one deviation at a time, so it does not
convert directly to points a Round. Only a seat-swap A/B can call a net stronger.

---

# Results (2026-12-13)

117,237 Decisions from 20,000 deals, 400 shards.

**Part 1.** Points per override on the worlds that chose it / on fresh worlds:

| | 8 worlds | 16 worlds |
|---|---|---|
| Override rate | 2.3% | 2.7% |
| A second search makes the same override | 49% | 55% |
| Points per override, seen / fresh | 82 / 41 | 75 / 47 |
| Fresh gain per Decision | +0.94 ± 0.06 | +1.27 ± 0.07 |

**Part 2.** 22 settings x 10 epochs scored on the select deals; the best one
(lr 3e-4, KL weight 0, epoch 8) scored once on the sealed deals:

- `G_net` = **+0.57 [+0.30, +0.85]**, `G_search` = +1.34 [+1.09, +1.59], share **43%**
  → registered verdict: build distillation.
- The net changes 17% of moves for +3.4 points each; 16-world search changes 2.7%.
- On 1.6% of sealed Decisions the net's top move is none of the three scored moves. The
  registered score credits its best-ranked scored move there. Pricing those at the
  Decision's average scored alternative gives +0.55 [+0.27, +0.82], at the worst one
  +0.42 [+0.14, +0.70], at a flat -20 points +0.24 [-0.03, +0.52].
- The winner sits at the edge of the grid (no KL anchor). Anchored fits (KL 0.03 to 0.1)
  reached about +0.3 to +0.7 on the select deals. The select score still rose with more
  labels (100, 200, 400 shards), though each step is inside noise.

**Next, registered before it ran.** Plain seat-swap A/B against iter26496, 20,000
held-out deals each, no search on either side. Primary: the chosen fit. Secondary: the
anchored lr 1e-4, KL 0.01, epoch 10 (8.6% moves changed), in case many unanchored changes
compound badly. A fit is stronger only if its 95% CI is above 0.

# Follow-up A/B (2026-12-13): both fits are much weaker

Against iter26496, 20,000 held-out deals each, plain agents:

| Fit | Points a Round | Of which Tichu-call bonus |
|---|---|---|
| Chosen (KL 0, epoch 8) | **-17.4 [-18.9, -15.9]** | -12.7 |
| Anchored (KL 0.01, epoch 10) | **-4.5 [-5.8, -3.3]** | -3.3 |

So a held-out gain per Decision did not become strength. Suspects: (a) the wish and Dragon
heads share the trunk that was fine-tuned, without any anchor; (b) the fit also answers
out-of-turn bomb moments it was never trained on; (c) each label assumes the champion plays
the rest of the Round, so many small changes do not add up. A rerun with `--a-play-only`
(fit used for on-turn plays only, champion for the rest) separates (a) and (b) from (c).

**Play-only rerun: same loss.** -17.0 [-18.4, -15.5] and -4.5 [-5.7, -3.3]. So (a) and (b)
are ruled out: the on-turn plays themselves are worse.

# Why: the sampled hands (2026-12-13)

`scripts/diag_distill_flips.py`: on fresh champion self-play, every Decision where the fit
prefers another move is played out with both moves, champion in all seats, once in the
real hidden hands and once in a uniform sampled world. Points per changed move:

| | Chosen fit (81,686 changes) | Anchored fit (54,574 changes) |
|---|---|---|
| Uniform sampled hands | **+5.0 ± 0.9** | **+7.3 ± 1.2** |
| Real hidden hands | **-5.6 ± 1.0** | **-3.7 ± 1.2** |
| Real hands, summed per team and Round | -18.9 | -6.2 |
| A/B, play-only | -17.0 | -4.5 |

The changes are good in the hands the labels came from and bad in the real ones, and the
real-hand loss taken one change at a time already accounts for the whole A/B loss, so
suspect (c), compounding, is not needed. The uniform sampler ignores what plays, passes
and calls say about hidden cards. The gap is widest where the champion passed and the fit
plays: +15.8 in sampled hands, -9.6 in real ones (chosen fit).

The registered rule passed because `G_net` and `G_search` were both measured on sampled
hands. Any future offline check must score on the real hidden hands.

# Closed (2026-12-13), and what carries over to search

Decision by Andries: stop distilling for now; continue with search in a separate thread.

**What is closed.** Fine-tuning the finished policy on search results: on uniform sampled
hands (this note, weaker by 4 to 17 points a Round) and on single play-outs of the real
hands (November, 593,568 Decisions, +1.0 [-0.6, +2.6]). Not tested: labels from hands
sampled in line with the observed play, or search targets from the start of training.

**What stands.** Uniform-world search during play, seat-swap A/B, iter9728, 1,000 held-out
deals against plain iter9728:

| Worlds / alternatives | Points a Round |
|---|---|
| 8 / 4 | +7.2 [+3.6, +10.6] |
| 8 / 2 | +6.6 [+3.9, +9.3] |
| 4 / 4 | +3.7 [-0.3, +7.5] |
| 16 / 2 | +8.9 [+5.4, +12.2] |

Override rule: mean advantage at least 10 points and paired t at least 2.5. Not yet
measured on the current champion iter26496.

**Open idea, not started.** Weight sampled hands by how likely the champion would have made
the observed plays and passes in them. Cheap first test: rerun `diag_distill_flips.py`
with weighted hands and see whether the gap to the real hands closes, before any match.

**Artifacts** (desktop, not in git): `data/runs/search_learnability_iter26496/` holds the
400 label shards, the fits, `fits/test_score.json`, the A/B results in `ab/` and
`flips_kl0.json` / `flips_kl01.json`. The champion export is
`data/export/cotrain_v8_rulesfix_iter26496`.
