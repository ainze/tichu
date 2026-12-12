# 2026-12-12 — Can a net learn what search finds? (pre-registration)

Written before the label run was started.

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
