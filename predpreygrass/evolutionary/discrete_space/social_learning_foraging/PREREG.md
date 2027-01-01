# Pre-registration: is another predator's kill site worth copying? (2027-01-01)

Approved by the user on 2027-01-01 ("yes, do the first measurement in PredPreyGrass"). One attempt. No training, no new
behaviour, no cooperation, so no level can be reached. The bars below were written before any data from this world were seen.

**Goal it serves.** Culture as a means to cooperation among predators. Copying can only matter if what is copied stays
true long enough to be used. If it does not, the line stops here, before anything is built.

**Question.** When a predator sees no prey, is the place where another predator just caught prey still richer in food by
the time it could get there, and is it a better tip than the place of its own last kill?

**World.** `eco_evolutionary_erl_coevolution`, preset `step1`, unchanged: 150 x 150 cells, prey that evolve and learn,
predators with a fixed rule (walk to the nearest prey in sight, 6 cells in four directions, else at random). 24 worlds
(seeds 1001-1024) are grown for 22,000 steps (predator immigration stops at 20,000), saved, and followed for 3,000 more.
Only *where* to hunt is measured. *What* to hunt cannot go out of date in this world: what each kind of food yields is a
constant, so there is nothing that changes for culture to track.

**Measure.** Food is prey that can be attacked (not in a tree; each counts 1) and prey carcasses (the part of
their energy still left). Local food at a cell is food per open
cell in the 13 x 13 square around it. Every 50 steps every predator that sees no prey is asked:
- *News:* the nearest site where another predator made a kill in the last 50 steps, if 7 to 60 steps away.
- *Own:* the site of its own last kill, if 7 to 60 steps away.
- *Worth:* local food at the site at the moment it could arrive (walking straight, one cell per step), divided by the
  mean at that moment over all open cells equally far from the predator. Per world: summed over trips, then divided.

**Tests** (world = unit; one-sided Wilcoxon signed-rank tests at 0.01).
1. *Still fresh on arrival:* mean worth of news at least 1.25, and significantly above 1.10.
2. *Better than own memory:* for the same predators at the same moments, local food at the news site on arrival divided
   by local food at the own site on arrival (each relative to the average place at that moment, summed over trips; capped
   at 10) averages at least 1.10, and is significantly above 1.

**Verdict.** INVALID with fewer than 16 usable worlds (one that dies out, before or during the 3,000 steps, is not
usable; a world counts for a test if it has 20 trips for it). STOP if test 1 fails: a fresh kill site was not shown to be
worth the walk; the fall with time (below) tells whether it was ever rich. FRESH, NOT SHOWN BETTER THAN OWN if only test
1 passes: no case here for copying by predators that have a kill of their own. GO if both pass: propose a test in which
predators really copy; the user decides.

The bars are judgements: a tip 25% better than a random place equally far away is taken as the least that could pay for
carrying and using it.

**Outside the verdict:** how the worth of a kill site falls with time (5 to 800 steps) against a predator's life; what
the place itself is worth (the same site 1,500 or more steps away in time); worth by distance; other predators around
the site on arrival; whether predators with more local food make more kills (if not, local food is a poor measure); the
share of searching predators without a kill of their own.

**Known biases.** Favourable to copying: the tip costs nothing, is always received, is the nearest one, and the walk has
no detours; prey count even where rivals would get them first; and a predator may have emptied its own site since. Against
it: cells equally far away can lie near the site, which shrinks the contrast for short walks. The comparison is with a
place, not with a random walk. GO is therefore only a reason to go on.

**Forecast.** INVALID 3%. Test 1 passes 50%: prey are born next to their parents, which makes patches, but prey live
about 80 steps and a kill site is where food was just removed. Test 2 passes 25%. GO 20%, FRESH 30%, STOP 47%. If GO,
real copying helps about 50%; level 3 (cooperation rises from a rare start, clearly above a control) later about 5%.

**Not shown either way:** other worlds (the trained PredPreyGrass base worlds have other movement and densities), smarter
tips (several sites, directions), or learning *how* to hunt.

**Review before the run** (Codex, gpt-6.3-astra, 2027-01-01, before any data): three high, three medium and one low
finding. Taken: kills are logged at the moment of the kill (the draft could name the wrong prey), every step is recorded,
zero scores count, a world needs 20 trips per test, test 2 compares the two destinations themselves, carcasses count by the
energy left, biases named, verdicts worded more carefully, more tests.
