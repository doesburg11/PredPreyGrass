# Results: kin selection in a small PPG world

## M0 attempt 1: small world (2026-12-15/16) — passed

Registration: [PREREG_M0.md](PREREG_M0.md) (code at `e040333b`, branch `research/kin-selection-ks00-02`). Run 2026-12-15 23:04 to
2026-12-16 02:14 (systemd unit `m0`, 20 workers), command in the registration. Raw output: `data/m0/runs.jsonl.gz` (40 worlds),
`data/m0/verdict.json`.

World: 50 x 50 cells (scale 2 of the keyed discrete PPG world), original rules, prey frozen, predators inheriting their mother's network
with small mutations, no help of any kind. Policies 43-47 x 4 seeds x two birth placements (newborn next to the mother; newborn on a
random cell), 31,500 steps each.

| Check | Bar | Result | Met | Predicted |
|---|---|---|---|---|
| P1 predators persist | ≥18/20 runs per placement | 20/20 next to mother, 20/20 random cell (all ran full length) | yes | ~90% |
| P2 growth test has power (estimated 80% power, two-sided 5%, for a 20% difference, if later arms vary as much between worlds) | worlds needed per arm ≤ worlds per arm per night | 26.7 needed (sd of world means 0.23, mean growth 0.90), 44.9 per night | yes | ~60% |
| P4 neighbours related by place | next to mother ≥0.10, random ≤0.03, paired interval above 0 | 0.300 against 0.005; difference 0.295 [0.279, 0.311], 20 pairs | yes | ~80% |
| **M0 passed** | all three | | **yes** | ~45% |

The prediction was too cautious, mainly for P2 (the spread between worlds was smaller than feared).

Described (not tested):

- Predators about 75 per world, 5.6 steps per second per core.
- Growth of neutral marked newborn families (ratio of carriers to the expected number): 0.93 at 150 steps, 0.90 at 300, 0.90 at 750; 88%
  of marked families had no carriers left at 750 steps. A newborn's family does a little worse than the average predator's, as the
  registration allowed; tests compare arms, not against 1.
- Full-takeover trials (descriptive since the user's switch to growth trials): 1,483 resolved, 1 censored; 1.35% fixed against a mean 1/N
  of 1.34% (consistent with neutral drift, as expected without help); fixing took on average about 6,000 steps (about 40 generations of
  150 steps), which is why the growth test replaced takeover.
- Mean time back to the common ancestor, over the observations from 10,000 steps onward (not-coalesced ones left out): about 6,400 steps.

**Partial results were looked at** at the halfway check (00:40, all three checks met then; P2 needed 34 of 44 worlds) and at a status
request (01:34). Nothing was changed.

**Reading (fixed in advance):** the 50 x 50 world carries M1 (Hamilton's rule measured for a costly help) and later growth tests of levels
1 and 2. This is a check of the test bed only: nobody helps anyone here, so it says nothing yet about kin selection or cooperation.
Relatedness by place (0.30) is spatial assortment of relatives at the registered depth and view, the precondition for help by place to
reach kin; it is not evidence of kin selection.

Next: M1 needs the user's approval.

## Paper comparison before M1 (2026-12-16): no candidate shown to clear the bar

Approved by the user after M0. [PAPER_M1.md](PAPER_M1.md), no run. Bar: b/c > 3.3 without competition between relatives, about 8.8 with
the competition measured in KS-03 (an assumption here), with a margin 5 and 13. Energy gifts (to a starving neighbour, between equals) fell below
3.3 in every earlier tested setting with PPG's births; feeding young and help in catching are not measured for fertile givers. **M1 not built.**
Prediction ~40% that a candidate clears the bar on paper: not met. Codex second opinion: withholding M1 justified; wording and bar corrected.


## Newborn-value screen (2026-12-16): stopped at halfway by the registered kill rule

Registration: [PREREG_NV.md](PREREG_NV.md) (code at `538beb1f`). Run 06:25 to 07:42 (systemd unit `nv`, 20 workers), first half (20 worlds,
policies 43-47 x seeds 0-3), 438 treated newborns and 438 treated adults; no extinction, no fork lost. Raw output: `data/nv/runs.jsonl.gz`,
`data/nv/verdict.json`.

| At 750 steps | Estimate [95% interval, resampling worlds] |
|---|---|
| b, gain in descendants per gift of 2.5 energy to a newborn (at most 10 steps old) | 2.76 [0.95, 4.54] |
| c, loss in descendants per 2.5 energy taken from an adult with a newborn in view | 0.94 [-0.75, 2.80] (c ≤ 0 in 15% of resamples) |
| b/c | **2.9** [undefined, 34] |

**Kill rule met** (b/c with c above 0 below the bare bar 3.3), so the second half did not run. N1-N3 were not evaluated (the stop came first); a positive cost was
not shown either (c's interval includes 0). The registered screen is **not passed**. The interval of b/c still reaches 8.8, so by the reading fixed in advance this is
**inconclusive**, not evidence against; the point estimate lies below even the bare bar.

Predicted: N1 ~55%, N2 ~8%, N3 ~10%, passed ~6%. Outcome: stopped at halfway, not passed.

Described (not tested):

- At 200 steps: b 0.72 [0.36, 1.07], c 0.50 [0.01, 1.00], estimated b/c 1.45.
- Other predators' descendants changed by -0.25 per gift and by +13.6 per adult's loss (very noisy: once a change reaches an animal, the keyed
  copies diverge).
- Of 1,564 adult-newborn pairs within 3 cells, the newborn was the adult's own descendant in 47%, and both descended from one ancestor 500 steps
  back in 57%: by place, a nearby newborn is often the adult's own young.
- Median energy at the fork: newborn 4.55, adult 7.33; k 2.2 per fork; predators about 77.

**Reading.** For newborns that can hunt for themselves, the estimated b/c was 1.45 at 200 steps and 2.9 at 750 steps, with wide intervals;
whether it reaches the corrected bar of about 9 remains unresolved. These are effects of a few sparse gifts per fork, not of one measured
transfer between neighbours. The user had already chosen the next step (2026-12-16):
a world in which infants cannot feed themselves (`kin_selection_helpless_young`).

## Line closed (2026-12-16)

The user closed the kin line on 2026-12-16 at its agreed hard stop (M1 not reached; goal not reached). Summary and what was learned:
[GOALS_KIN.md](../eco_evolutionary_kin_selection/GOALS_KIN.md), closing decision. Related: [kin_selection_helpless_young](../kin_selection_helpless_young/RESULTS.md).
