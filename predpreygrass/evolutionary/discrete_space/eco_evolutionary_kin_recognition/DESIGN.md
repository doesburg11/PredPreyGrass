# eco_evolutionary_kin_recognition: design (DRAFT, not yet pre-registered)

Rung 4 of the kin selection ladder
([eco_evolutionary_kin_selection](../../continuous_space/eco_evolutionary_kin_selection/DESIGN.md)),
moved to the discrete grid because the continuous ladder stopped at rung 0
(relatives there were not related enough nearby; see its RESULTS.md). Written
2026-12-03. Status: draft for the user's review. Nothing here is fixed until
the user agrees it; then the settings, arms, readout and gate are frozen
before any code runs.

## Question

`eco_evolutionary_ir_sharing` (closed 2026-12-02) found that help to a nearby
carnivore keeps helping up, and help to a random carnivore anywhere on the grid
does not. Nearby recipients were highly related (r 0.88 vs 0.08). It could not
say whether what matters is **shared descent** or **like types sitting
together**, because in that world they always come together: newborns appear
next to the parent.

This rung takes space out of recipient choice and puts a visible tag in. With
recipients drawn from the whole grid:

- if a tag that marks **descent** (a family label) brings helping back, then
  descent is enough, without spatial clustering (kin recognition);
- if a tag that does **not** mark descent (a single shared "beard" that
  non-helpers keep) does not bring it back, then like-looking is not enough
  (the green beard is exploited by falsebeards).

## Base world (not changed)

`IrWorld` from [eco_evolutionary_ir_sharing](../eco_evolutionary_ir_sharing/)
on the `eco_evolutionary_erl_coevolution` step-1 world (150 × 150, ERL prey,
hand-coded carnivores, immigration until step 20,000), with the settings of
its invasion test (`invasion_check.py`):

- after each carcass bite, if another carnivore is within 2 cells, the donor
  may help: cost c = 1.0, benefit 3c (b / c = 3 **assumed**, as there);
- a heritable helping gene g (help probability), mutation 0.05 per birth,
  σ 0.05; founders and immigrants 90% helpers (g = 1), 10% defectors (g = 0);
- newborns next to the parent;
- at step 20,000 each living carnivore becomes a defector (g = 0) with
  probability 0.3.

Changed from ir_sharing: **reputations off** (no views; help probability is g
itself). This module subclasses `IrWorld` and does not edit it.

## The tag and the arms

From step 0 to 20,000 every arm runs as the invasion test's local design
(recipient a random carnivore within 2 cells, no tag condition), so all arms
reach the conversion point with the same helping population. At step 20,000,
together with the conversion, each arm switches to its recipient rule. The
encounter gate stays local (help only happens if someone is within 2 cells), so
how often help happens is unchanged.

| arm | recipient after step 20,000 | tag | expected if descent matters |
| --- | --- | --- | --- |
| **local** | random carnivore within 2 cells | none | defectors lost (replicates the invasion test) |
| **global** | random carnivore anywhere | none | defectors win (replicates the kin check) |
| **kin tag** | random carnivore anywhere with the donor's family label | family label: inherited from the parent; at each birth, with probability 0.05, a new unique label (a new branch) | defectors lost |
| **falsebeard** | random carnivore anywhere with the donor's beard | beard bit: inherited from the parent; founders with g = 1 have it; converted defectors keep it | defectors win |
| **green beard** | random carnivore anywhere with the donor's beard | beard bit = (g ≥ 0.5), recomputed at every birth and at the conversion (honest: only helpers wear it) | defectors lost (positive control) |

No matching recipient: no help (and no cost). Converted defectors in the kin
tag arm keep their family label, so cheats exist inside families, as in the
falsebeard arm; the difference is that family labels track descent and the
beard does not.

## Runs

5 arms × 8 seeds (0-7), 40,000 steps each, one run per seed per arm
(same seeds across arms, so the first 20,000 steps are identical within a
seed).

## Readout (fixed before running)

Per run that is alive at step 20,000:

- defector share (g < 0.5) of living carnivores at step 40,000, and the first
  500-step sample with 0% or 100% defectors;
- in steps 20,000-24,999, for every help decision: r (regression of recipient
  g on donor g across decisions), share of parent-offspring and sibling pairs;
- helps per carnivore-step, and the share of encounters with no matching
  recipient.

## Gate

- **Kin recognition supported** if all three hold:
  1. kin tag: defector share < 0.1 at step 40,000 in at least 75% of runs
     alive then;
  2. falsebeard: defector share > 0.5 at step 40,000 in at least 75% of runs
     alive then;
  3. the controls behave: local loses defectors and global lets them win, in
     at least 75% of runs alive (else the result is not interpreted).
- **Descent not enough** if the kin tag arm also lets defectors win (> 0.5 in
  at least 75% of runs).
- Anything else: reported as inconclusive, no follow-up rescue by retuning.
- r in the kin tag arm is reported against c / b = 1/3.

## Limits, stated before running

- b / c = 3 is assumed, as in ir_sharing, not produced by the ecology.
- Recipients are found by label anywhere on the grid, which real animals
  cannot do. The arm asks whether descent is enough in principle, not how
  animals recognise kin.
- The label mutation rate (0.05) sets how fine families are; it is fixed here,
  not tuned. Its r is reported so the reader can see how related a "family"
  is.
- 8 seeds per arm, and some runs die during the warm-up (2-4 of 8 in
  ir_sharing). This is a screen-sized test.

## Open choices for the user

1. Switching the recipient rule at step 20,000 (a clean invasion test) rather
   than from step 0 (the kin check did that, and helping collapsed during the
   warm-up). Proposed: at 20,000.
2. Label mutation 0.05 per birth (as the helping gene's). Lower makes families
   bigger and less related; higher makes them smaller and more often without a
   matching recipient.
3. Whether to add a sixth arm, **local with births placed at random**, which
   breaks the link between descent and space from the other side (the
   continuous ladder's planned rung 3).
