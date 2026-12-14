# 2026-12-14 — Weighted deals for Grandmaster's search (pre-registration)

Written before any run. Proposal: https://claude.ai/artifact/5bDr3i4xu6XMnbdtphpLY2

**Idea.** Search imagines uniformly random deals. Weigh each deal by how likely the net
finds the on-turn plays and passes, and the Tichu-call answers, that the other seats made
so far if they held those cards (`rust/src/belief.rs`).

    weight = product over past moves of ((1 - 0.01) p + 0.01 / legal moves) ^ softness

A move the rules forbid with those cards gives weight 0. Softness levels: 1, 0.5, 0.25.
Left out: the cards the others passed each other (unknown to the net input, as in today's
play-outs), Grand Tichu calls, and declined out-of-turn bombs.

**Test 1, do enough deals survive?** Searched Decisions of net 37,376 self-play. Effective
deals = (sum w)^2 / sum w^2 at 256, 1,024, 4,096 and 16,384 deals.

- Go on: the median is at least 32 at a number of deals that costs at most 10 s a move.
- Else: no weighing of plain random deals; the trained whole-hand predictor is next.

**Test 2, do the weights find the real hands?** Softness picked on the even deals,
reported on the odd ones.

- a. 20,000 moves changed by the distilled fit of 2026-12-12 (KL 0, epoch 8) on iter26496
  self-play, priced in the real hands, in uniform deals and in weighted deals. Known error
  of uniform deals: 10.5 ± 1.4 points a change.
- b. Weight of the true deal over the mean weight of uniform deals, and the probability
  given to the true holder of each hidden card, in bot rounds and in recorded human rounds.
- Go on: the error of (a) at least halves and (b) beats uniform on human rounds too.
