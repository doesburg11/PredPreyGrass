# KS-04: which costly help, and what Hamilton's rule needs (paper only, 2026-12-15, before any build or run)

The user's condition (CLAUDE.md, section 6): before a world with help is built or run, a calculation must show **r x b clearly above c**, with r, b
and c estimated from the ecology and b and c counted after competition between relatives. Codex's plan names no help for KS-04. In the original
discrete rules predators can only move, eat a prey on their cell and give birth at 12 energy, so the only help that needs no new kind of act is
**giving energy**, for example part of a catch to a predator on a neighbouring cell (who receives it is not chosen by kinship).
Revised the same day after the user's questions and a Codex review; the first version mixed energy, children and ancestry with Hamilton's quantities.

## What b, c and r mean (Hamilton 1964; regression form Price 1970, Queller 1992; competition Taylor 1992, Queller 1994)

- **Census and fitness.** Fix a census interval (for example 100 steps). An animal's fitness is its contribution to the next census: 1 if it is
  itself still alive, plus all its descendants born in the interval and alive at the census (children, and grandchildren if children already
  reproduced), so that the contributions add up to the next census population. Fitness is used **relative** to the mean. Only the frequency
  of a gene counts, not numbers.
- **-c**: the partial regression of an animal's relative fitness on its own help gene, holding its partners' genes fixed.
- **b**: the partial regression of an animal's relative fitness on its partners' help genes (partners defined in advance, for example the predators
  on the 8 surrounding cells), holding its own gene fixed.
- **r**: the regression of the partners' help genes on the animal's own, measured on the gene itself. The family tree only gives a proxy (KS-02 and
  KS-03 measure ancestry clustering, which does not establish relatedness at a help gene; RESULTS.md says so too).
- With these definitions **r x b - c (times the variance of the gene) is the selection part of the change in the gene's frequency** (Price equation).
  Mutation adds a transmission part. So r x b > c says selection favours the gene; the observed frequency also moves by mutation.
- Competition between relatives does not need a separate correction here: it is inside b and c, because fitness is relative to everyone. (The
  alternative of measuring r relative to the local competitors belongs to a different decomposition and is not mixed in.)

Energy moved, prey eaten (KS-03) and children born are **not** Hamilton's b and c. They describe the mechanics of an act and of competition. b, c and
r can only be measured once a help gene exists, by the regressions above, at every census, alongside the gene's frequency.

## A heuristic for an energy gift (not a Hamilton calculation)

- Predators die only by starving, so over a life: prey energy eaten + 5 (start) = 0.15 per step lived + 5 per child. Lives last about 137 steps,
  with about 4 prey caught and 1.05 children per predator that dies (KS-01 runs).
- This is accounting, not a marginal effect: it does not show that giving x energy moves x/5 of a child. A gift changes the giver's and receiver's
  survival, later catches and the timing of births together. **That a gift's effects on giver and receiver are of similar size is a plausible
  hypothesis, not derived.**
- Measured in other worlds, in energy or births (not as regressions on a gene): about 1x the cost (DR ladder rung 9b); 1.3-1.6x where all give and
  2.1-2.6x where nobody gives (`direct_reciprocity_two_foods`, second run, RESULTS.md); for gifts to predators close to starving 2.3-3.1x when giving
  is rare and 4.4-5.1x when all give (`rescue_gift_simulation`, continuous world, RESULTS.md).
- If those ratios carried over as b/c, and if r at a help gene were near the ancestry clustering of next-door neighbours (about 0.35), r x b would be
  below c at ratios near 1 and could be above c at 4-5. Both ifs are untested. **So no verdict on an energy gift follows on paper**; it would have to
  be measured with a help gene.

## What would have to change

Help is more likely to pay if it **creates** value (the third of the eight checks: more food brought in, not food moved). In the original rules no
act clearly does. An act that does needs an ecological change, which leaves Codex's plan ("preserve the original ecology") and needs the user's
approval. Candidates, each with a known problem:

- a cap on stored energy, so that a large catch is partly wasted unless shared: the gift is then nearly free, so no dilemma (the easy case);
- births limited by time rather than by stored energy: screened before (`time_limited_births_screen`), b/c (in births) rose to about 1.7;
- an assisted catch (see `PORT_KIN_MODELS.md`); its value depends on parameters not yet set and on whether a saved catch is only a catch made earlier;
- prey that only two predators can catch together: mutual benefit without a dilemma in earlier lines (`deer_stag_hunt`, `stag_hunt_inherited_defectors`).
