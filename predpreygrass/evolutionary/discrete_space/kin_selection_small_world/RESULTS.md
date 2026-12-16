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
