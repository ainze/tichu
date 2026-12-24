# ADR-0054: Grandmaster searches wider, in deals from the 20M ranges net

- **Status:** Accepted 2026-12-24. Served from 2026-12-23 20:20Z until a deploy from `main` on 2026-12-24 dropped it.
- **Date:** 2026-12-23
- **Related:** [ADR-0049](0049-grandmaster-search-in-a-rust-service.md), [ADR-0051](0051-grandmaster-deals-with-a-ranges-net.md), [ADR-0052](0052-grandmaster-solves-the-last-two-seats.md), [exploration](../notes/2026-12-23-next-steps-exploration.md)

## Decision

1. **`Config::wide()`**: 256 deals (stages 4 to 256), 6 alternatives, override at a lead of 4
   points and t of 2. `TICHU_SEARCH_WIDE=1` turns it on; the image sets it. With 0 the
   service searches as before. `Config::default()` stays the ADR-0049 search, so matches and
   Game Review (which sets its own deals and alternatives) do not change.
2. **The 20M ranges net** is served from its own export dir,
   `cotrain_v8_rulesfix_iter37376_b20m`: the four nets of `cotrain_v8_rulesfix_iter37376`
   unchanged, `ranges.safetensors` = `n20m.safetensors` of the exploration. The model id
   therefore changes for every tier, though only Grandmaster and Game Review play or judge differently.

## Evidence

Tournament on `tower`, seed 20261223, 4,000 seat-swapped deals, points a Round, 95% interval.
Wide search, 20M net and Endgame Solver together:

| Against | Result |
|---|---|
| Grandmaster (ADR-0051) | +18.94 [+16.40, +21.48] |
| Master | +43.23 [+40.43, +46.02] |

## Consequences

- A searched move costs 3 to 4 times as much: mean 540 against 165 ms on 4 tower threads.
  On the production VM (2 vCPU) the first 51 searches took 0.93 s on average, p95 about
  5 s, with 1 timeout; the narrower search took 0.27 s there. A search past `TICHU_SEARCH_TIME_LIMIT` (10 s)
  plays Master's move, so watch `tichu_search_total{outcome="timeout"}` after a deploy.
