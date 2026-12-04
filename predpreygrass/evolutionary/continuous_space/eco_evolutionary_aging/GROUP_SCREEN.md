# Side screen: competing islands (group selection) for helping, 2026-12-04

Pen-and-paper only, from the step-T1 pilot and OFF runs; no simulation.
Question: if islands competed (founders drawn in proportion to how many
animals an island raised), would helping by old animals beat drift?

Rough selection strength per giver lifetime, relative to mean lifetime
parentage (about 1 under births regulation):
s ≈ (share of newborns reaching 600) × (transfers per giver, 14.5) ×
(benefit per transfer, 0.012 offspring) × r, cost ignored (it only lowers s).

| version | r used | N·s, first 100k steps | 100-200k | 200-300k | 400-500k |
| --- | --- | --- | --- | --- | --- |
| T1 as run (kin, local competition) | r_eff 0.24 | 0.9 | 0.5 | 0.3 | 0.05 |
| competing islands, help island-mates | r_local 0.66 | 2.6 | 1.3 | 0.7 | 0.1 |
| competing islands, help descendants | r_desc 0.74 | 2.9 | 1.5 | 0.8 | 0.15 |

N = 104 animals (8 islands of 13); the share reaching 600 is the OFF
arm's per-block mean.

- For T1 the estimate gives N·s below 1 throughout, in line with the
  drift-like result (a retrodiction, not a test).
- Removing local competition raises r about 2.8-fold, but N·s is at most
  about 3 in the first 100k steps and falls below 1 within about 200-300k
  steps if old animals become rare as in OFF.
- Limits (Codex): replacing r alone does not model productivity-weighted
  founding, which also changes competition, reproductive value,
  effective population size and possibly the maintenance of old age; OFF's
  decline of old age is an assumption here, not an upper bound; N·s ≈ 1 is
  no sharp threshold.

Verdict: under unchanged OFF demography and the pilot's transfer
benefits, selection appears weak and transient; we decline to build this
extension (a pragmatic stop, not a demonstrated futility result). Not built. A version that might change
this would also need old age to persist (larger populations, or old age
protected by hand), which is a different question.
