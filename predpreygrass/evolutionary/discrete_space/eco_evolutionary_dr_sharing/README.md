# eco_evolutionary_dr_sharing

Goal rung of the EvolvedCooperation **direct-reciprocity ladder**
(`EvolvedCooperation/ecological_models/nowak_mechanisms/direct_reciprocity/ladder/`): the PredPreyGrass
implementation, in which predators that hunt alone share part of a catch with partners they remember. Built on the
`eco_evolutionary_erl_coevolution` step-1 world (150 × 150, learning prey that flee, hand-coded carnivores that
search and hunt, carcasses eaten in bites), like the indirect-reciprocity port `eco_evolutionary_ir_sharing`.

**Status (2026-12-08): STOPPED at the encounter screen (not passed; all four bars fail). No strategy model, no
registered run. Hard stop, as agreed in advance.** Details in `RESULTS.md`.

- With newborns on a random cell, the birth rule meant to keep relatives apart, 0 of 12 runs lasted: prey died out
  early in 6 and predators died out within 329 steps of the end of immigration in the other 6.
- With newborns next to the parent, the runs lasted (4 of 4 under the design's rule), but about half of all donor
  turns were between close relatives (0.48 to 0.52), and the chance of a return turn was 0.48 to 0.49, just under
  the bar of 0.50.

The ladder was closed on 2026-12-08 and reopened the same day for this rung at the user's request. Agreed in
advance: one screen and at most one registered run, then a hard stop. The gift keeps the ladder's assumed
conversion (cost 0.5, worth 1.5 to the recipient, b / c = 3); this rung does not test where that benefit comes from.

## What changes against rung 13d

Rung 13d is a grid model written for the ladder. This rung is a port to an existing PredPreyGrass world, so it
changes a package of things at once (as rung 11a did for space) and its result will be about the package:

- predators search for prey and prey flee (learned), on a grid with walls, trees and one individual per cell;
- food comes as carcasses eaten in bites of 2 energy; a predator has an energy cap of 20;
- about 100 to 130 predators (rung 13d: about 400 to 560);
- **gifts happen only at a catch:** a predator that takes a bite gets one donor turn towards one predator within
  2 cells. In rungs 11a to 13d every pair near each other exchanged 6 turns every step, whether or not anyone had
  eaten. In the indirect-reciprocity port this gave 0.02 decisions per predator per step.

The last point decides whether reciprocity can work at all: a strategy that answers a partner's last act needs to
meet that partner again. For a gift of cost c and benefit b, a refusal can only be punished if the chance of a
later turn in the other direction exceeds c / b = 1 / 3.

## Encounter screen (stated 2026-12-08, before the probe code was run)

A measurement of who meets whom, **without strategies or selection** (allowed on the ladder as a screen since
rung 11a). `world.py` (`DrProbeWorld`), `screen.py`.

- **Donor turn:** after each carcass bite, the biting predator (if alive) looks at the living predators within
  Chebyshev distance 2. None: no turn. Rule **P** (the design): it takes the one it most recently exchanged a turn
  with, in either direction (ties: lowest id); if it has exchanged with none of them, a uniformly random one.
  Rule **R** (reference only, the indirect-reciprocity port's rule): always a uniformly random one.
- **Gift brackets:** `none` (no energy moves) and `all` (every turn gives: donor −0.5, recipient +1.5 up to the cap;
  no gift if the donor has less than 0.5). Real strategies lie between the two.
- **Births:** `local` (the world's rule: nearest empty adjacent cell) and `global` (a uniformly random empty cell;
  no birth if there is none). These are the two birth rules of the planned 2 × 2.
- **Variants:** rule P × {none, all} × {local, global}, and rule R × all × {local, global}: 6 variants,
  seeds 100 to 103, 30,000 steps (immigration ends at step 20,000). Unregistered seeds.
- **Measured** (per run, medians over a variant's surviving runs reported):
  - **w, the return probability:** of the donor turns i → j in steps 20,001 to 25,000, the share followed by a later
    turn j → i up to the last step, 30,000 (the world counts steps 1 to 30,000);
  - informed share: share of turns (steps 20,001 to 30,000) in which the recipient has had an earlier donor turn
    towards this donor;
  - kin share: share of turns between parent and offspring or between siblings (same parent);
  - donor turns per predator per step; predator numbers; predator deaths per mean number of predators
    (turnovers) per 10,000 steps, both over steps 20,001 to 30,000.
- **Usable run:** reaches step 30,000 with predators and prey alive and has at least 200 scored turns (steps
  20,001 to 25,000). Medians are taken over a variant's usable runs. Recency in rule P is by step.

**Bars (all must hold; decided on rule P with gift `all`, the bracket closest to a cooperating population):**

1. **Viable:** in each of the 6 variants at least 3 of 4 runs are usable.
2. **Partners meet again:** median w ≥ 0.50 with global births (the arm meant to remove relatives), and with local
   births.
3. **Global births remove relatives:** median kin share ≤ 0.05 with global births.
4. **Selection has time:** at the median turnover rate of the usable runs, 25 turnovers fit in 100,000 steps,
   with local and with global births.
(Clarified after the Codex review of the probe code and before any run: window ends, the usable-run rule, and how
bar 4 is aggregated. The verdict is printed only for the stated 30,000 steps and full set of runs.)

**Kill rule:** if any bar fails, the goal rung is not attempted: no strategy model, no registered run, hard stop,
and the ladder's closing stands with this screen added. No second encounter rule, radius or gift size is tried.
If all hold, the registered run (five strategies with mutation, bounded memory, 2 × 2 of shuffled memory by birth
rule, the ladder's endpoints) is drafted for the user's agreement.

**What the screen leaves out:** strategies, selection, memory limits and the shuffled control. A pass shows only
that the encounter structure could support reciprocity; it predicts nothing about the control arms.
