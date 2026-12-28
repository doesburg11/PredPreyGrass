# Why arising fails: selection on weak helping in the grid worlds (2026-12-26)

**Status: closed 2026-12-26 at the user's request; conclusion below. A short probe of four existing grid worlds (sections 1-3, with one placement test in rung 17c's world), then seven follow-up sets there
(sections 3b-3h): stronger help, newborns placed at random, neighbourhoods mixed with occupied cells kept, rung
17c's runs from no helping with neighbourhoods mixed, the same with only a share of newborns mixed (a quarter or more, then 5% and 10%), and a matched swap that moves
individuals but keeps the map of strategies and genes. No rung's model was changed (the mixing runs in a tested copy);
no level was tested. Main result: in rung 17c's world, with standing intact, helping did not become established from
none by state 160,000 once neighbourhoods were mixed (0 of 200, against 75 of 200 in rung 17c's own runs; section 3e), and mixing a quarter of newborns was
already enough to stop it almost entirely (1 of 200; section 3f); with 5% and 10% mixed it fell to 43 and 16 of 200,
so the count fell below half of rung 17c's between neighbour relatedness 0.35 and 0.27 (section 3g). When newborns
were moved just as far but only into the cell of the individual most like them (strategy and genes kept on the map),
helping became established in 80 of 200 runs, about as without any swap (section 3h): in this world the loss was
associated with mixing strategies and genes over the cells, and moving individuals alone did not produce it.** **Reopened 2026-12-27 for one set (section 3i, copying a neighbour's genes with newborns mixed): neutral copying did not bring arising back (0 of 200 at each rate); copying only a neighbour that carried more energy (rung 17b's rule) did in part (35 of 200, against 0 without copying), with the probe's relatedness at only 0.07. With standing shuffled it gave 0 of 200, and relatedness of neighbours during the runs stayed at about 0.08 while helping was rare (section 3j).** **Paper check, 2026-12-28 (section 3k, no runs): a candidate reason for route b found in the rules (food in lumps of 8 and births at 4 units each turn a small cost into carried energy, which the copy rule compares); not measured, and a rough count does not settle its sign.** **Measured 2026-12-28 (section 3l, read-only replays of the stored runs): consistent with the candidate; with standing shuffled the copy channel added +17.7 to the probe's gradient against -5.1 from births, 62% of it credited to sources that had lost a birth to net help.** **Intervention, 2026-12-28 (section 3m): with copying that compares the store before births, helping was established in 13 of 200 runs at E1's copy probability and 0 of 200 at probability 0.25, against 35 of 200 (reduced in both arms, as registered).** **At matched copy rates (section 3n): at E1's copy rate the store-before-births signal gave 2 of 200 against 35; at the low rate both gave almost none (2 and 0); reading split.** **Copying route closed 2026-12-28 at the user's request, without further runs (section 3o).** Asked for by the user on 2026-12-26 (next step 2 after rung 20a). New cooperation lines stay on
hold (PredPreyGrass `CLAUDE.md` section 6). Code and data: EvolvedCooperation
`ecological_models/nowak_mechanisms/indirect_reciprocity/ladder/diag_why_arising_fails` (`probe.py`, `data/probe.json`,
`data/probe_dispersal.json`, `data/probe_bands.json`, `data/probe_nokin.json`, `data/probe_swap.json`, `data/emerge_swap.json`, `data/emerge_swap_dose.json`, `data/probe_swapdose.json`, `data/emerge_swap_fine.json`, `data/probe_swapfine.json`, `data/emerge_swap_match.json`, `data/probe_swapmatch.json`, `model_swap.py`, `emerge_swap.py`, `tests/`). Follows [`../large_gain_aimed_help/README.md`](../large_gain_aimed_help/README.md)
section 10 and [`../base_rules_vs_entry_checks/README.md`](../base_rules_vs_entry_checks/README.md).

## Conclusion (probe closed 2026-12-26)

**What was found, in rung 17c's world** (the one grid world in which helping arose from none and held; help worth 3
times its cost by assumption):
- **Arising from none went with like individuals sitting next to like.** Runs in which helping became established by
  state 160,000, out of 200, against the relatedness of neighbours (sections 3e-3g):

  | Newborns mixed | 0 | 5% | 10% | 25% | 50% or more |
  |---|---|---|---|---|---|
  | Relatedness of neighbours | 0.46 | 0.35 | 0.27 | 0.14 | 0.05 or less |
  | Established (of 200) | 75 | 43 | 16 | 1 | 0 |

  The fall was gradual; half was lost between relatedness 0.35 and 0.27.
- **Moving individuals did not by itself stop arising** (section 3h): newborns moved about as far, but trading cells
  with the individual most like them, gave 80 of 200, about as without any swap. The loss was associated with mixing
  unlike strategies and genes over the cells, not with moving individuals; the matched move does not reproduce every
  other change of the random one.
- **Related neighbours were not enough on their own:** with standing shuffled, rung 17c's control had no first rise in
  200 runs, with newborns beside the parent (section 3e). So in this world arising from none was seen only with both:
  like next to like, and standing that works.
- **A second route, added 2026-12-27 (section 3i):** with newborns mixed, copying the genes of a neighbour that carried
  more energy was associated with helping becoming established in 35 of 200 runs (none without copying), at a probe
  relatedness of only 0.07; neutral copying gave none. With standing shuffled it gave 0 of 200, and relatedness of
  neighbours during the runs stayed at about 0.08 while helping was rare (0.44 in rung 17c's own runs; section 3j). So
  in this world arising from none was seen by two routes, like next to like or copying a richer neighbour, and in the
  tests run only with standing intact.
- **A candidate reason for route b (paper, section 3k, 2026-12-28):** food comes in lumps of 8 and births cost 4
  each, so a small cost of helping often turns a fed helper's second birth into 3 to 4 units of carried energy, and
  the copy rule compares carried energy. A rough count does not settle whether this outweighs the lost birth, and it
  was not measured. If it holds, route b partly rewards paying a cost rather than the help given. **Measured in the
  stored runs (section 3l):** consistent with it. A fifth of fed individuals lost a birth to net help, and losing one
  rose with the help gene. In the probe, copying added more to the help gene than births took away (+17.7 against
  -5.1 with standing shuffled), and about 60% of the copying gain came from copies of such individuals (credited by a
  rule). Correlations, not an intervention.
- **Selection among weak helpers was a poor guide to arising.** Across the four worlds its sign followed the
  relatedness of neighbours (sections 1-3), but in rung 17c's world weak help was still favoured at 5% and 10% mixed,
  where establishment had already fallen to 57% and 21% (section 3g).

**For the three failed pilots (rungs 19a, 19b, 20a):** their low relatedness (0.12 in the chase economy, 0.24 in the
team hunt with newborns moved) is consistent with their failure to arise, but not the whole story: in the team hunt at
0.46 weak help was not favoured overall (section 2).

**What it does not show:** one world, one horizon (160,000 states); relatedness on the traits (identity of strategy and
genes), not on descent; no level was tested and no rung's model was changed; the bar of about 0.3 belongs to this
world's help and population and is not a general threshold.

**For future designs (a hypothesis, paper):** a first check, before any protection is tested, whether like individuals
sit next to like while helping is rare, measured as the relatedness of neighbours on the helping trait, at about 0.3 or
more in a world like rung 17c's; and a protection (here standing) that works once helping is there. PredPreyGrass's
trained base world measured 0.03-0.04 within 200 (0.14-0.16 within 50; section 4, a qualitative comparison), far below
that bar: a PredPreyGrass design relying on this route would first have to keep like with like. Whether to add this
as an entry check is the user's decision (PredPreyGrass `CLAUDE.md` section 3).

**Chances (estimate tracking):** the probe's proposal gave a clear common factor ~50%: found (the relatedness of
neighbours, narrowed by interventions to the clustering of like traits). Level 3 from it stays ~5%, PredPreyGrass level
1 ~0.7%: the probe says what a design must produce, not how. Of the predictions registered for the eight sets (section
6 and the set sections), most were met; misses were too optimistic about arising under mixing (a quarter mixed: 20
predicted, 1 seen) and, during the 5-10% run, a downgrade that was too pessimistic. Level 3 means cooperation rises from
a rare start, clearly above a control; level 1 means cooperation starting rare arises and lasts while defectors keep
arising.

**Question.** Rungs 19a, 19b and 20a of the indirect-reciprocity grid failed at arising, not at lasting: helping never
got started from none, or it rose with standing shuffled too. Rung 17c, in the same grid, passed: helping arose from none
and held in 177 of 200 runs, and with standing shuffled it never reached a mean of 0.5. What does weak helping meet in
each world, and what tells the worlds apart?

**What the probe measures.** Every individual in a world of defectors is given a weak help gene (0 to 0.2), and the probe
measures whether higher genes win (section 1). This is selection on weak helping spread across the whole population. It
is not a test of one rare mutant, nor of how a world gets from no helping to some.

**Short answer.**
- **Relatedness of neighbours went with the sign of selection on weak helping.**
  - Weak help was neutral or favoured only where neighbours were close relatives: about 0.45 on the help gene, with
    newborns placed beside the parent.
  - It was selected against where they were not: in the chase economy (r 0.12) and in the team hunt with some newborns
    moved away (0.24).
  - Relatedness of 0.45 was not enough by itself: in the team hunt at 0.46 it was not favoured overall.
- **One intervention points the same way.**
  - In rung 17c's own world, changing only where newborns are placed lowered relatedness from 0.46 to 0.12 and to about
    0.
  - Selection on weak help went from positive (+2 and +5) to negative (about −5 and −9), with standing intact and
    shuffled alike (table 2).
  - The three predictions written before this run were met.
- **Standing changed selection on weak helping less than relatedness did, and in both directions.**
  - Gaps between standing intact and shuffled of 3.5 to 4.7 SE appeared in four worlds: shuffled did better in rung 19b,
    intact did better in rungs 19a and 20a.
  - Only in the team hunt with newborns beside the parent did the sign differ (+3.0 intact, −3.1 shuffled). In a first
    sample of the same probe that gap was absent.
  - In no world did standing turn strong selection against weak helping into selection for it.
- **A hypothesis from the base probe** (later sets bear on it, below): in this grid, relatives may carry the first steps
  of arising, and standing may matter only as helping becomes common.
  - It fits rung 17c: weak help was favoured with standing shuffled too, while the registered shuffled control never
    passed a mean of 0.5 (highest window mean 0.49).
  - The base probe tested neither part. It did not follow helping from none.
  - A second set (section 3b) looked above 0.2: in the two bands from 0.4, more help was favoured with standing intact
    and strongly selected against with it shuffled (gaps of 28 and 48 SE), at relatedness 0.10-0.33. This concerns help
    strength with every individual already helping, not helping becoming common from rare, so it bears on the second
    half only indirectly; help level, population size and relatedness also change together, so it does not isolate the
    cause.
  - A third set (section 3c) placed newborns at random in the 0.4-0.6 band: then more help was selected against with
    standing intact too (−7.0, against +10.8 with newborns beside the parent), less than with it shuffled (−24.1). In
    that band, newborn placement mattered as well as standing. Placement also changes neighbour counts and population
    size, so this does not say whether relatives in particular matter at strong help; with everyone starting in the
    band, it says nothing direct about arising from rare.
  - A fourth set (section 3d) mixed who sits next to whom while keeping the occupied cells, so mean neighbour counts and
    population stayed within 6%: relatedness fell to about 0 and the signs matched random placement (weak help selected
    against in both arms; strong help selected against with standing intact too). In rung 17c's world, then, related
    neighbours went with more help being favoured at both strengths, and standing intact went with it at strong help
    (the swap also changes position relative to food and whom one meets). This fits "both at both strengths" better
    than "relatives first, standing later"; with everyone starting in the band, it says nothing direct about arising
    from rare.
  - A fifth set (section 3e) followed helping from none in rung 17c's runs with neighbourhoods mixed: helping became
    established in 0 of 200 runs by state 160,000, against 75 of 200 without the swap (p ≈ 1e-26), with standing intact
    in both. In that world, then, establishment from none was seen only with neighbourhoods unmixed and standing
    intact; whether lower relatedness or the swap's other changes stop it is not separated.
  - A sixth set (section 3f) mixed only a share of newborns: with a quarter mixed (neighbour relatedness 0.14 instead of
    0.46) helping became established in 1 of 200 runs, with half or three quarters in none.
  - A seventh set (section 3g) filled the gap: with 5% and 10% mixed (relatedness 0.35 and 0.27), 43 and 16 of 200.
  - An eighth set (section 3h) moved every newborn about as far but kept the map of strategies and genes: 80 of 200,
    as without a swap (75), against 0 with the random swap.
- **Reproductive skew is extreme in the worlds with located food.**
  - Of about 96 founders, about 9 lineages are left after 10 states, and one usually wins within 100-140 states. In the
    chase economy about 46 are left after 10 states.
  - Moving newborns away did not change this early count. So a large change in early skew is not needed to explain
    table 2, but a part for skew is not ruled out.

## 1. The probe

For each world and arm, 200 runs:
1. **Burn-in:** 1,000 states from rung 17c's start (all defectors), mutation off, no immigrants.
2. **Probe:** every living individual gets a help gene G drawn uniformly from 0 to 0.2, and is strict (no help to those
   seen as bad). Then 400 states with mutation off and no immigrants, in chunks of 10 states. The chunks continue the
   state (no start draws, no view reset).

Measures:
- **grad:** the change of the mean help gene by the end, divided by its variance at the start, with its standard error
  over runs. With no selection its expected value is 0.
  - Where runs end near fixation (located food), it is about the slope of a founder lineage's chance to win on its help
    gene.
  - Where most runs have not fixed by state 400 (the chase economy: 14-23% fixed), it is the normalised change by then.
  - So signs compare across worlds, sizes only within each group. Its standard error is 1.1-1.4 in the worlds with located
    food and 0.4-0.5 in the chase economy.
- **r:** the within-state regression of the neighbours' mean help gene on one's own, at the chunk ends before fixation.
  It measures identity by founder lineage. It is not the same measure as rung 20a's relatedness in evolving runs with
  mutation (0.25 at pdisp 0 there, 0.46 here).
- **Lineages:** distinct help-gene values left after 10 states, an early, coarse proxy for reproductive skew.

The worlds are each rung's own keyword settings:
- rung 17c;
- rung 19a's chase economy at its pilot setting A (help joins a chase), and its V1 (rung 17c's help step in the chase
  economy);
- rung 19b at its setting A;
- rung 20a's team hunt with newborns beside the parent (pdisp 0), and moved with probability 0.25.

Arms: standing intact (T), shuffled (X), and for the team hunt no choice (NC). A neutral copy of rung 17c's world (help
worth nothing and costing nothing) checks the measure.

## 2. Results

**Table 1. The worlds as they are** (`data/probe.json`; the gene draw on its own random stream). r, lineages and founders
are from arm T; the other arms differ by at most 0.03 in r.

| World | Founders | r | Lineages after 10 states | grad, T | grad, X | grad, NC |
|---|---|---|---|---|---|---|
| 17c, located food | 98 | 0.46 | 9.4 | +2.5 ± 1.1 | +5.1 ± 1.2 | |
| Neutral copy of 17c | 97 | 0.49 | 7.9 | +0.8 ± 1.3 | | |
| 19a, chase economy, setting A | 95 | 0.12 | 46.4 | −21.6 ± 0.5 | −23.7 ± 0.4 | |
| 19a V1, 17c's help in the chase economy | 95 | 0.12 | 46.2 | −21.0 ± 0.5 | −24.0 ± 0.4 | |
| 19b, located chase, setting A | 76 | 0.46 | 8.5 | +3.7 ± 1.4 | +10.3 ± 1.2 | |
| 20a, team hunt, pdisp 0 | 98 | 0.46 | 9.3 | +3.0 ± 1.2 | −3.1 ± 1.2 | +1.4 ± 1.2 |
| 20a, team hunt, pdisp 0.25 | 97 | 0.24 | 9.0 | −8.4 ± 1.1 | −6.5 ± 1.2 | −7.6 ± 1.2 |

- Population: 90-102 of 320 cells in every world, with 2.3-2.7 occupied neighbours per individual.
- **Rung 19b:** 37 (T) and 28 (X) of 200 runs died out and are left out. That world was fragile in its pilot too. It
  starts with fewer founders (76 in T, 73 in X), so its lineage count is not directly comparable with the others.
- **Gaps between T and X, in SE:**
  - 17c 1.6;
  - 19a 3.5 (T better);
  - 19a V1 4.7 (T better);
  - 19b 3.5 (X better);
  - 20a at pdisp 0 3.5 (T better);
  - 20a at pdisp 0.25 1.2.
- **A first run of the same probe** had its gene draw seeded with the burn-in's seed; that was changed after the Codex
  review. It gave the same signs and similar sizes everywhere except the team hunt at pdisp 0, where it gave T −2.4, X
  −1.0 and NC −0.4. That cell is therefore uncertain; across both samples it is near zero.

**Table 2. Rung 17c's world, changing only newborn placement** (`data/probe_dispersal.json`). pdisp is the chance that a
newborn goes to a random empty cell instead of beside its parent. It runs through rung 20a's model with team hunting off,
which is rung 17c's (tested).

| pdisp | r | Lineages after 10 states | grad, T | grad, X |
|---|---|---|---|---|
| 0 (as rung 17c) | 0.46 | 9.5 | +2.2 ± 1.2 | +5.1 ± 1.1 |
| 0.5 | 0.12 | 9.2 | −4.6 ± 1.3 | −5.1 ± 1.1 |
| 1.0 | −0.01 | 9.2 | −8.1 ± 1.1 | −9.9 ± 1.1 |

**Predictions written before table 2 was run** (in `probe.py`'s docstring), against the outcome:

| Prediction | Chance | Outcome |
|---|---|---|
| At pdisp 1.0, grad below −5 in both arms | ~70% | met (−8.1, −9.9) |
| At pdisp 0.5, grad below pdisp 0's in both arms | ~75% | met |
| T and X within 3 SE of each other at every pdisp | ~80% | met (grad gaps 1.8, 0.3 and 1.2 SE) |

## 3. Reading against the three failed pilots (plausible, not tested)

- **Rung 19a (chase economy).**
  - In its pilot the help gene stayed near 0.001, about 100 times lower than in rung 17c's control runs.
  - Here weak help is selected against, with rung 17c's own help step too (V1). Neighbours are related at r 0.12, and
    early skew is much weaker.
  - One plausible reason: food met anywhere spreads births more evenly, so neighbours are less often siblings.
  - That fits rung 19a's diagnostic, which tied the failure to the food economy as a package. This probe suggests
    relatedness as one part of that package. It did not change relatedness inside the chase economy.
- **Rung 19b (located chase).**
  - In its pilot help rose with standing shuffled too (0.54 and 0.60 in the two surviving shuffled runs).
  - Here weak help is favoured, more with standing shuffled than intact.
  - That fits help spreading among relatives without standing.
- **Rung 20a (team hunt).**
  - Work rose only with newborns beside the parent, in every arm, controls included.
  - Here weak work is near zero at pdisp 0 (uncertain between the two samples), and selected against at pdisp 0.25 in all
    three arms. That fits the pilot.
  - Why relatedness of 0.46 favoured weak help in rung 17c but not here is not measured. One guess is the small teams
    while workers are rare (2.1-2.3 members in rung 20a's pilot, where the Allee check had assumed 4 to 8). This probe
    does not test it.
- **Rung 17c.**
  - Weak help is favoured with standing intact and shuffled alike.
  - Its registered shuffled control kept helping below 0.5 in all 200 runs.
  - Both fit the hypothesis in the short answer. Neither tests it.

## 3b. Stronger help in rung 17c's world (set "bands", 2026-12-26)

Asked for by the user after sections 1-3, to test the second half of the hypothesis: does standing start to matter as
help grows? Rung 17c's own world, unchanged; only the gene draw moves: uniform in 0.2-0.4, 0.4-0.6 or 0.6-0.8 instead of
0-0.2 (same width, so the same starting variance and a comparable grad). Standing intact (T) and shuffled (X), 200 runs
each, seeds apart from the earlier sets. Predictions written in `probe.py` before the run.

Table 3. grad ± SE (neutral 0). r is the relatedness of neighbours on the help gene, n the mean population over the
probe, "fixed" the share of runs with one lineage left by state 400. The first row is table 1's rung 17c.

| Gene band | grad T | grad X | T − X (gap / its SE) | r T / X | n T / X | fixed T / X |
|---|---|---|---|---|---|---|
| 0-0.2 (table 1) | +2.5 ± 1.1 | +5.1 ± 1.2 | −2.6 (−1.6) | 0.46 / 0.46 | | |
| 0.2-0.4 | +5.3 ± 1.2 | +1.5 ± 1.2 | +3.8 (+2.3) | 0.43 / 0.38 | 104 / 117 | 0.97 / 0.94 |
| 0.4-0.6 | +12.2 ± 1.0 | −20.3 ± 0.5 | +32.5 (+28) | 0.33 / 0.22 | 136 / 166 | 0.85 / 0.73 |
| 0.6-0.8 | +15.6 ± 0.8 | −23.6 ± 0.3 | +39.2 (+48) | 0.15 / 0.10 | 245 / 319 | 0.17 / 0.05 |

No run went extinct. Predictions (written before): T above X by more than 3 SE in at least one band ~60%, **met** (0.4-0.6
and 0.6-0.8); X below 0 in the 0.4-0.6 band ~55%, **met**; T above 0 in every band ~50%, **met** (0.2-0.4 at 4.6 SE).

Reading (not a test of the hypothesis, which is about helping becoming common; here every individual already helps,
at the band's strength):
- **Standing mattered clearly in the two bands from 0.4.** There more help was favoured with standing intact and strongly
  selected against with it shuffled. In the two lowest bands the gaps had opposite signs (shuffled ahead at 0-0.2, intact
  at 0.2-0.4), both within 3 SE, so the bands do not locate a threshold.
- **In the strong bands the direction of selection followed standing:** with standing shuffled, help was selected
  against at r 0.22 (0.4-0.6); with standing intact it was favoured at r 0.15 (0.6-0.8). These cells differ in band,
  standing, population size and relatedness at once, so they leave the part played by relatives open. The pattern is
  in line with rung 17c's registered run, where the shuffled control never passed a mean help of 0.5.
- **Help level is not the only thing that changes across bands.** Stronger help also gave larger populations, more
  neighbours, lower relatedness and fewer fixed runs, and these differ between T and X within a band too. So the bands
  show where standing matters, not which of these makes it matter. grad sizes in the 0.6-0.8 band, where most runs had
  not fixed, do not compare with those of the other bands.
- **Still not a rare-invader test**: every individual got a gene in the band, so this is selection among helpers of
  different strength, not a rare helper among defectors, nor a defector among helpers.

## 3c. Strong help with newborns placed at random (set "nokin", 2026-12-26)

Asked for by the user after section 3b. In section 3b help strength, population size and relatedness changed together,
so it could not say whether standing carries strong help without relatives. Here only newborn placement changes: the
0.4-0.6 band in rung 17c's world, run through rung 20a's model as in table 2, with every newborn on a random empty cell
(pdisp 1.0), against newborns beside the parent (pdisp 0) in the same batch. 200 runs per cell; predictions written in
`probe.py` before the run.

Table 4. grad ± SE (neutral 0), gene band 0.4-0.6.

| Newborns | grad T | grad X | T − X (gap / its SE) | r T / X | n T / X | fixed T / X |
|---|---|---|---|---|---|---|
| beside the parent (pdisp 0) | +10.8 ± 1.1 | −19.9 ± 0.5 | +30.7 (+25) | 0.33 / 0.22 | 135 / 166 | 0.87 / 0.68 |
| on a random cell (pdisp 1.0) | −7.0 ± 1.1 | −24.1 ± 0.4 | +17.1 (+14) | −0.01 / −0.01 | 127 / 157 | 0.93 / 0.87 |

The pdisp 0 row matches section 3b's 0.4-0.6 row (T +12.2 ± 1.0, X −20.3 ± 0.5; gaps 0.9 and 0.5 SE), so the reference
holds. No run went extinct. Predictions (written before): at pdisp 1.0, T above 0 ~55%, **not met** (−7.0, 6 SE below
0); X below 0 ~85%, **met**; T above X by more than 3 SE ~75%, **met** (14 SE).

Reading:
- **With newborns placed at random, standing intact did not keep more help favoured in this band.** More help went from
  favoured (+10.8) to selected against (−7.0) when newborn placement was the only setting changed. Placement lowered
  relatedness on the help gene to about 0, but also changed neighbour counts and population size (table 4), so this is
  not a clean test of whether relatives are needed.
- **Standing still cut the penalty a lot:** with it shuffled, more help was selected against at −24.1 with newborns
  placed at random and −19.9 with them beside the parent.
- So in rung 17c's world, in this band, more help was favoured only with newborns beside the parent and standing intact;
  with either changed it was selected against. Section 3b's "the direction followed standing" held only with newborns
  beside the parent.
- **Limits as for table 2:** placement changes the neighbourhood, interactions and later demography together; one band,
  one world; every individual already helps, so this is not a test of helping arising from rare.

## 3d. Relatedness with neighbour counts nearly held (set "swap", 2026-12-26)

Asked for by the user after section 3c. Random placement (tables 2 and 4) changed relatedness, neighbour counts and
population size together. Here newborns are placed beside the parent as in rung 17c, and then, with pswap 1.0, every
newborn exchanges cells with an individual drawn at random from all others alive. The occupied cells stay those of
placement beside the parent; only who sits next to whom is mixed. Code: `model_swap.py`, a copy of rung 20a's model
with this one parameter (pswap 0 reproduces rung 20a's model exactly, tested), in the EvolvedCooperation folder. Rung
17c's world, gene bands 0-0.2 and 0.4-0.6, pswap 0 (same-batch reference) and 1.0, 200 runs per cell; predictions
written in `probe.py` before the run.

Table 5. grad ± SE (neutral 0); nb is the mean number of occupied neighbours, n the mean population.

| Band | Cell swap | grad T | grad X | T − X (gap / its SE) | r T / X | nb T / X | n T / X |
|---|---|---|---|---|---|---|---|
| 0-0.2 | none | +4.4 ± 1.2 | +4.1 ± 1.2 | +0.3 (+0.2) | 0.46 / 0.45 | 2.59 / 2.61 | 96 / 97 |
| 0-0.2 | every newborn | −7.9 ± 1.2 | −8.9 ± 1.1 | +1.0 (+0.6) | −0.01 / −0.01 | 2.59 / 2.60 | 95 / 96 |
| 0.4-0.6 | none | +9.8 ± 1.1 | −20.4 ± 0.6 | +30.2 (+25) | 0.34 / 0.22 | 3.42 / 4.13 | 134 / 165 |
| 0.4-0.6 | every newborn | −5.2 ± 1.2 | −24.3 ± 0.3 | +19.1 (+16) | −0.01 / −0.01 | 3.27 / 3.92 | 127 / 155 |

No run went extinct. The rows without swap match the earlier runs of the same cells (tables 1-4) within 1.6 SE. Predictions (written before): r below 0.1 with the swap in every cell ~80%, **met**; in the 0.4-0.6 band T below
0 with the swap ~55%, **met** (4.4 SE below 0); in the 0-0.2 band both arms below 0 with the swap ~60%, **met**;
population within 15% of the unswapped cell in every cell ~60%, **met** (at most 6% lower).

Reading:
- **With mean neighbour counts and population close to where they were, mixing who sits next to whom turned the same
  signs as random placement did** (tables 2 and 4): weak help went from favoured to selected against in both arms, and
  strong help with standing intact went from +9.8 to −5.2, while relatedness on the help gene fell to about 0.
- So in rung 17c's world the reversal came with only small changes in mean neighbour counts and population (up to 6%
  lower in the strong band): a large part for them seems unlikely, but it is not excluded. Lower relatedness of
  neighbours is consistent with the reversal. The swap is not a pure change of relatedness: each exchange
  also moves individuals relative to food on cells and changes whom they meet and whose standing they see, and close
  means can hide changes in who has many neighbours. One intervention, one world, two bands.
- **Standing still cut the penalty on strong help** (−5.2 against −24.3), but with the swap it did not keep more help
  favoured in this band.
- **Limits:** the swap also moves the individual drawn (to a cell beside the newborn's parent), so it mixes all
  neighbourhoods, not only newborns'; every individual already helps at the band's strength, so this is not a test of
  helping arising from rare; r is relatedness on the help gene by founder lineage, with mutation off.

## 3e. Arising from none with neighbourhoods mixed (set "emerge", 2026-12-26)

Asked for by the user after section 3d. Sections 1-3d gave every individual a gene; this set follows helping from none.
Rung 17c's own runs (start all defectors, mutation on, an immigrant defector every 200 states, standing intact, seeds
2000-2199), with the cell swap of section 3d on for every newborn (`emerge_swap.py`, model `model_swap.py`), to state
160,000. Reference: rung 17c's stored T runs with the same seeds, truncated at 160,000; a rerun of 20 of them without
the swap reproduced them bit for bit (validity check, passed 20 of 20). Rung 17c's definitions: w is the mean help over
1,000 states, a first rise is w ≥ 0.5, established is w ≥ 0.9. 11.5 CPU-hours.

Table 6. Runs out of 200, by state 160,000. Both rung 17c rows are computed from its stored runs (same seeds), truncated
at 160,000 with the same definitions (`analyse_emerge.py`, `data/emerge_swap_analysis.json`).

| | First rise | Established | w ≥ 0.5 at 160,000 | Died out |
|---|---|---|---|---|
| rung 17c, standing intact (reference: its stored T runs) | 107 | 75 | 96 | 0 |
| rung 17c, standing shuffled (its stored X runs) | 0 | 0 | 0 | 0 |
| standing intact, cell swap on | 1 | 0 | 0 | 0 |

Established, swap against reference: Fisher p ≈ 1e-26 (registered); paired by seed (exact McNemar, added after the
Codex review of the script and before the results were read; weak pairing, since the runs diverge from the first birth)
75 discordant pairs, all one way, p ≈ 5e-23. With the swap, the highest w in a run had a median of 0.14 (quartiles 0.10 and
0.19); the single first rise (seed 2128) was at state 140,690, with a highest w of 0.51 (`data/emerge_swap.jsonl`). The mean
population was 96, about that of the 10 rerun reference seeds (S0) in which helping was not established (95-103). Predictions (written before): at most 20 first rises ~60%, **met**
(1); at most 5 established ~60%, **met** (0); fewer established than rung 17c at p < 0.001 ~80%, **met**.

Reading:
- **With neighbourhoods mixed, helping did not become established from none by state 160,000 in rung 17c's world, with
  standing intact** (one run reached a first rise and fell back). The swapped runs looked like rung 17c's shuffled
  control, in which no run even had a first rise. So in this world, establishment from none was seen only with
  neighbourhoods unmixed and standing intact. Which part of the swap stops it, the lower relatedness of neighbours or
  the other changes it brings (position relative to food, whom one meets), is not separated.
- This is the first set of the probe that follows helping from none, so it bears on arising directly, not only on
  selection among helpers already present.
- **Limits:** one world (rung 17c's), one horizon (160,000 of rung 17c's 600,000 states); the swap also moves
  individuals relative to food on cells and changes whom they meet, so it is not a pure change of relatedness (section
  3d); a probe, not a registered rung.

## 3f. Arising from none with a share of newborns mixed (set "dose", 2026-12-26)

Asked for by the user after section 3e ("run the partial swap in the grid"). The same runs as section 3e (rung 17c's
world from all defectors, standing intact, seeds 2000-2199, to state 160,000), with the cell swap applied to a share
pswap of newborns: 0.25, 0.5 and 0.75, 200 runs each (`emerge_swap.py`, `main_dose`; 28.8 CPU-hours). The relatedness
of neighbours at each share comes from a probe set run before (`probe.py` set "swapdose": weak band 0-0.2, everyone
with a gene, mutation off, arm T), so it describes the mixing, not the emerge runs themselves. Analysis
(`analyse_dose.py`, `data/emerge_swap_dose_analysis.json`, written after the run and before the per-run rows were
read): valid (each arm holds seeds 2000-2199 once, recorded pswap correct, section 3e's run valid, rung 17c's count
recomputed from its raw runs agrees).

Table 7. Runs out of 200 established (w ≥ 0.9) by state 160,000, standing intact, against the share of newborns mixed.
The rows for 0 and 1 are rung 17c's stored runs and section 3e.

| Share mixed | Relatedness of neighbours | First rise | Established | Died out | Mean population |
|---|---|---|---|---|---|
| 0 (rung 17c) | 0.46 | 107 | 75 | 0 | not stored |
| 0.25 | 0.14 | 7 | 1 | 0 | 97 |
| 0.5 | 0.05 | 2 | 0 | 0 | 96 |
| 0.75 | 0.01 | 1 | 0 | 0 | 96 |
| 1 (section 3e) | -0.01 | 1 | 0 | 0 | 96 |

Against rung 17c, paired by seed (exact McNemar; weak pairing): 75 discordant pairs at 0.25 (75 one way, 1 the other),
p ≈ 2e-21; 75 all one way at 0.5 and 0.75, p ≈ 5e-23. In the probe, weak help was selected against at every share
above 0 (grad -3.3, -3.6 and -5.1, 2.7, 2.8 and 4.2 SE below 0).

Predictions (written before the run, `emerge_swap.py` docstring):
- established runs do not increase with the share mixed ~75%: **met** (75, 1, 0, 0, 0);
- at a quarter mixed at least 20 established ~55%: **not met** (1);
- at half mixed at most 10 established ~60%: **met** (0);
- the count falls below half of rung 17c's (below 38) at a relatedness between 0.2 and 0.4 ~50%: **not resolved**. The
  first share below half (0.25) already had relatedness 0.14; the one before (0) had 0.46, so the crossing lies
  somewhere between 0.14 and 0.46. The grid of shares was too coarse in relatedness: a quarter mixed already removed
  about 70% of it.

Reading:
- **Mixing a quarter of newborns, which left neighbours at about a third of their usual relatedness, was associated
  with helping almost never becoming established from none** (1 of 200, against 75). So in this world arising from
  none was not robust to a moderate loss of related neighbours; it was seen only near the relatedness the world
  produces by itself.
- As in section 3e, the swap also changes position relative to food and whom one meets, so lower relatedness is one
  plausible explanation, not a separated cause; those other changes were not measured and may contribute.
- **Limits:** one world, one horizon (160,000 states), relatedness taken from a separate probe; the region between
  r 0.14 and 0.46 was not sampled (a share near 0.05-0.1 would be needed).

## 3g. Arising from none with 5% and 10% of newborns mixed (set "fine", 2026-12-26)

Asked for by the user after section 3f, whose fourth prediction could not be decided because a quarter mixed already
lowered relatedness from 0.46 to 0.14. The same runs with shares 0.05 and 0.1 (200 runs each, seeds 2000-2199, to state
160,000; `emerge_swap.py` set "fine", 26.8 CPU-hours), and the relatedness probe at those shares (`probe.py` set
"swapfine", weak band, everyone with a gene, mutation off, arm T). Predictions were committed before either ran
(EvolvedCooperation commit 7d9b5b5). Analysis `analyse_fine.py` (`data/emerge_swap_fine_analysis.json`), written and
reviewed by Codex before the results existed: valid (seeds, recorded shares, horizon, and the dose analysis valid, whose
rung 17c count agrees with the raw runs).

Table 8. Runs out of 200 established (w ≥ 0.9) by state 160,000, standing intact, against the share of newborns mixed
(the rows for 0, 0.25 and 1 repeat tables 6 and 7; 0.5 and 0.75 gave 0).

| Share mixed | Relatedness of neighbours | Probe: selection on weak help (grad ± SE) | First rise | Established | Mean population |
|---|---|---|---|---|---|
| 0 (rung 17c) | 0.46 | +4.4 ± 1.2 | 107 | 75 | not stored |
| 0.05 | 0.35 | +1.9 ± 1.3 | 61 | 43 | 122 |
| 0.1 | 0.27 | +3.8 ± 1.3 | 29 | 16 | 107 |
| 0.25 | 0.14 | -3.3 ± 1.2 | 7 | 1 | 97 |
| 1 (section 3e) | -0.01 | -7.9 ± 1.2 | 1 | 0 | 96 |

Against rung 17c, paired by seed (exact McNemar; weak pairing): at 0.05, 59 pairs established only without mixing and 27
only with it, p ≈ 0.00073; at 0.1, 69 and 10, p ≈ 5.5e-12. No run died out. The higher mean population at 0.05 and
0.1 goes with the larger number of runs in which helping became established (runs with helping established had higher
populations); it is an outcome of the runs, not a difference in setting.

Predictions (written before the runs):
- probe: relatedness 0.30-0.42 at 0.05 and 0.22-0.36 at 0.1 ~60%: **met** (0.35, 0.27);
- established runs do not increase with the share across 0, 0.05, 0.1, 0.25 ~75%: **met** (75, 43, 16, 1);
- fewer established at 0.05 than rung 17c's 75 (paired, p < 0.05) ~55%: **met** (43, p ≈ 0.0007);
- at most 37 established at 0.1 ~55%: **met** (16);
- the count first falls below half of rung 17c's between two shares whose relatedness both lie in 0.2-0.4 ~35%: **met**
  (between 0.05 and 0.1, relatedness 0.35 and 0.27).

Reading:
- **Establishment from none fell steadily as neighbours became less related**, from 75 of 200 at 0.46 to 43 at 0.35,
  16 at 0.27 and 1 at 0.14; it fell below half of rung 17c's count between relatedness 0.35 and 0.27. This is a gradual
  fall, not a sharp threshold, over the range rung 17c's world produces with newborns beside the parent.
- **Establishment changed more across these shares than the probe's selection on weak help did** (different measures,
  compared as outcomes, not as effect sizes). The probe still favoured weak help at
  0.05 and 0.1 (by about 1.5 and 3 SE; the two values do not differ clearly), while established runs had already fallen
  to 57% and 21% of rung 17c's. So a positive selection gradient among weak helpers did not by itself mean helping would
  become established; one plausible reason, not tested, is that a rise from none also needs rare helper lineages to
  persist long enough under these conditions, which a probe of 400 states does not measure.
- As in sections 3e and 3f, mixing also changes position relative to food and whom one meets, so lower relatedness is
  one plausible explanation, not a separated cause; those other changes were not measured and may contribute.
- **Limits:** one world (rung 17c's), one horizon (160,000 states), relatedness from a separate probe with everyone
  holding a gene; the curve is for this world's help (worth 3 times its cost by assumption) and is not a general bar.

## 3h. A matched swap: individuals moved, strategies and genes kept on the map (set "match", 2026-12-26)

Asked for by the user after section 3g, to separate the relatedness of neighbours from the swap's other changes (the
individuals' position relative to food, the views others hold of them and their own views, their energy and age).
Model `model_swap.py` with `swapmatch`: every newborn, after placement beside its parent, trades cells with the
individual most like it, of the same strategy and with the nearest genes (ties drawn at random; a newborn alone in its
strategy does not trade). The individuals move as with the random swap, while the strategy and genes held at each cell
stay nearly as they were. Rung 17c's runs from none (standing intact, seeds 2000-2199, to state 160,000; arm M1), plus
S1c, the random-swap runs rerun on seeds 2000-2019 with swap counters (`emerge_swap.py` set "match", 22.1 CPU-hours).
Registration, analysis (`analyse_match.py`) and reading were committed before the run (EvolvedCooperation commit
4f2e3c6), after a Codex review of the design. Valid: S1c reproduced the stored random-swap runs exactly on all 20 seeds,
the seed sets are complete, and rung 17c's count agrees with its raw runs.

Table 9. The swap's effect on the map and on the individuals, pooled over seeds 2000-2019 (per occupied cell, just
before and after each swap; genes before mutation).

| | Individuals moved per newborn | Mean move (cells) | Cells whose strategy changed | Mean change of gene G per cell |
|---|---|---|---|---|
| random swap (S1c) | 1.24 | 6.0 | 0.26% | 0.00105 |
| matched swap (M1) | 1.39 | 5.9 | 0 | 7.2e-7 |

Table 10. Runs out of 200, by state 160,000, standing intact.

| | First rise | Established | Died out | Mean population |
|---|---|---|---|---|
| rung 17c, no swap (its stored runs) | 107 | 75 | 0 | not stored |
| random swap (section 3e) | 1 | 0 | 0 | 96 |
| matched swap | 109 | 80 | 0 | 148 |

Paired by seed (exact McNemar, two-sided): matched against random swap 80 discordant pairs, all one way, p ≈ 2e-24;
rung 17c against matched swap 44 and 49, p ≈ 0.68. In the probe (set "swapmatch", weak band, everyone with a gene)
the matched swap left relatedness of neighbours at 0.46 (unswapped 0.46, random swap -0.01) and weak help favoured
(grad +2.59, SE 1.24; unswapped +4.43, SE 1.24). The higher mean population goes with the larger number of runs in which helping
became established.

Predictions (written before the run):
- at least 38 established ~45%: **met** (80);
- more established than with the random swap (paired, p < 0.001) ~65%: **met**;
- fewer established than rung 17c's 75 (paired, p < 0.05) ~50%: **not met** (80, p ≈ 0.68);
- mean gene change per cell below a fifth of the random swap's ~70%: **met** (about 1/1,400);
- probe: relatedness at least 0.40 ~70%, **met** (0.46); weak help favoured ~60%, **met**.

Reading (band fixed before the run: 38 or more):
- **Moving individuals about as far as the random swap did, while keeping strategies on the map and changing the gene
  map very little, left arising from none about as common as without any swap** (80 against 75 of 200, paired p ≈
  0.68), whereas the random swap stopped it (0). This weighs against the swap's other changes (position relative to
  food, the views carried along, energy, age) being enough to stop arising, and is consistent with the mixing of
  strategies and genes over the cells, that is the relatedness of neighbours on the traits, being an important part
  of the explanation in this world; it does not isolate it as the only one.
- It does not exclude every other change: the matched swap does not reproduce the random swap's moves exactly (who
  moves and with whom differ; clones often trade with clones), and a newborn whose strategy no one else held (a
  first strategy mutant) did not trade at all, so such first mutants stayed beside their parent in M1 as without a
  swap. Within these limits, the loss under the random swap was associated with mixing the traits over the cells,
  whereas moving individuals while largely keeping that map did not produce it.
- **Limits:** one world (rung 17c's), one horizon (160,000 states); relatedness here is on the traits (identity of
  strategy and genes), not on descent; a diagnostic, not a registered rung.

## 3i. Copying a neighbour's genes with newborns mixed (set "copy", 2026-12-27)

**Why.** Asked for by the user on 2026-12-27 (next step 1 of the paper check in
[`../like_with_like_in_ppg/README.md`](../like_with_like_in_ppg/README.md) section 4b). It reopens the closed probe for
this one set. Question: can copying a neighbour stand in for descent and keep like next to like?

**Design** (registered in `emerge_swap.py`, EvolvedCooperation commit f22aee9, after a Codex design review):
- **Common to all arms:** rung 17c's runs from no helping (seeds 2000-2199, to state 160,000), with every newborn's cell
  swapped (S1: 0 of 200 established, relatedness about 0). After each state's movement, each individual picks a random
  occupied Moore neighbour with probability p and copies its genes.
- **The arms:**
  - neutral copying (whatever the neighbour's energy) at p 0.25, 0.5 and 1.0 (C0.25, C0.5, C1), standing intact;
  - C1X: as C1, with standing shuffled;
  - E1: rung 17b's rule (copy only a neighbour that carries more energy, with probability min(1, d / 4)), at p 1.0,
    standing intact.
- **Gate:** S1 rerun on 20 seeds first; it had to equal the stored runs exactly, and it did.
- **Probe:** set "copy" (weak band, everyone with a gene) gave relatedness and the selection gradient for each arm.

**Results** (52.7 CPU-hours; systemd units `ir-copy-emerge` and `ir-copy-probe`; analysis `analyse_copy.py`, valid):

| Arm | Copies per individual-state | Probe r | Probe grad (± SE) | First rise | Established (of 200) | Mean population |
|---|---|---|---|---|---|---|
| No copying (S1, stored) | 0 | -0.01 | -7.9 ± 1.2 | 1 | 0 | 96 |
| Neutral, p 0.25 | 0.24 | 0.15 | -5.9 ± 1.3 | 1 | 0 | 96 |
| Neutral, p 0.5 | 0.47 | 0.22 | -12.8 ± 1.2 | 2 | 0 | 96 |
| Neutral, p 1.0 | 0.95 | 0.05 | -16.9 ± 0.9 | 0 | 0 | 97 |
| Neutral, p 1.0, standing shuffled | 0.95 | 0.04 | -18.3 ± 0.8 | 0 | 0 | 97 |
| Copy the richer neighbour (E1) | 0.13 | 0.07 | **+13.1 ± 0.8** | 115 | **35** | 128 |
| Reference: rung 17c, no swap | 0 | 0.46 | +4.4 ± 1.2 | 107 | 75 | |

- **Paired by seed** (exact McNemar, two-sided):
  - C1 against S1: no discordant pair (p = 1);
  - rung 17c against C1: 75 against 0 (p ≈ 5e-23);
  - C1 against C1X: no discordant pair;
  - E1 against S1 (not registered): 35 against 0 (p ≈ 6e-11).
- **E1 in more detail (not registered):**
  - 74 runs had the help gene at half or more at state 160,000; in all 35 established runs it was above 0.9 there
    (median 0.9997).
  - Helping was established between states 62,001 and 156,386 (median about 121,000).
  - The mean population was 205 in the established runs and 112 in the others.
- No run died out.

**Predictions (written before the run):**
1. Probe r for C1 at least 0.30 ~40%: **not met** (0.05).
2. Probe r rises with the copying rate ~85%: **not met** (0.15, 0.22, 0.05).
3. C1 at least 20 established ~20%: **not met** (0).
4. C1 above S1 (p < 0.05) ~40%: **not met** (no difference).
5. C1X at most 2 ~85%: **met** (0).
6. E1 at most 5 ~85%: **not met** (35).

Only one of six was met. Prediction 6 missed far, in the other direction. The probe results were seen while the
emergence runs were going; they changed none of the registered tests.

**Reading.**
- **Registered reading of C1:** no detectable improvement over S1. The probe's relatedness for C1 did not reach 0.30.
- **Neutral copying:**
  - It did not bring arising back at any of the three rates.
  - It raised the probe's relatedness to 0.15-0.22 at the two lower rates, but only to 0.05 at p 1.0.
  - One plausible reason for the fall at p 1.0, not tested: all individuals copy from the same state at once, so
    the pair whose genes are copied also changes in the same step.
  - Selection on weak helping stayed negative at every rate (-5.9, -12.8 and -16.9, against -7.9 without copying):
    less negative at the lowest rate, more negative at the two higher ones.
  - The paper analogy (a copy counts like a birth beside the parent) asked for about 1.1 copies per individual-state
    for relatedness 0.3. C1 reached 0.95, a little below that, so the threshold itself was not tested; but the
    analogy predicted the pattern poorly (relatedness fell, not rose, from p 0.5 to 1.0).
- **Copying the richer neighbour (E1):**
  - Arising came back in part (35 of 200, against 0 without copying and 75 in rung 17c's own runs), with copies at
    0.13 per individual-state: about the birth rate implied by background death of 0.1 per state (births were not
    counted in this set).
  - The probe's relatedness was only 0.07. So low relatedness in the weak-helping probe did not rule out arising.
    Relatedness during the emergence runs was not measured: whether like came to sit next to like there, for
    example in the runs that succeeded, is not known.
  - Weak helping was favoured in the probe (+13, three times rung 17c's +4.4).
  - This is a selection process of its own: genes spread when their carriers hold more energy.
  - One plausible reading, not tested: with standing intact, a helper in good standing receives more help than it
    gives, carries more energy, and is copied.
  - Not tested: whether helpers in fact carried more energy, and whether standing is needed under E1 (the set has no
    E1 arm with standing shuffled).
- **Against the paper check:** note 4b expected copying by energy to work against helpers while they are rare, drawing
  on Ohtsuki et al.'s graph models (b / c > k + 2 for imitation, weak selection, regular graphs). Here help is worth 3
  times its cost with about 2.6 occupied neighbours, and yet weak helping was favoured. Putting 2.6 into that bar is only
  a heuristic: the grid differs in its copying rule (a comparison of carried energy), in standing, and in its changing
  neighbourhoods and numbers. The result goes against the note's expectation; it is not a counterexample to Ohtsuki et
  al.'s result.
- **For entry check 11:** E1 challenges the check but does not refute it. In this one world, low relatedness in the
  probe did not rule out arising when copying followed energy; whether like came to sit next to like during those
  runs is not known.
- **Limits:**
  - one world and one horizon;
  - one rate and one rule for E1;
  - no E1 control with standing shuffled;
  - relatedness only from the probe;
  - a diagnostic, not a level test.

## 3j. Copying the richer neighbour with standing shuffled (set "copyx", 2026-12-27/28)

**Why.** Asked for by the user on 2026-12-27, after section 3i. The arm that copies only a richer neighbour (E1) had
helping established in 35 of 200 runs. Two questions were left open: does this route need standing that works, and did
like come to sit next to like during those runs?

**Design** (registered in `emerge_swap.py`, EvolvedCooperation commit 1dd0800, after a Codex design review and re-review):
- **E1X:** E1 with standing shuffled, seeds 2000-2199.
- **E1v:** E1 rerun with relatedness recorded. It had to equal the stored E1 rows, and it did on all 200 seeds.
- **S0r:** rung 17c's own runs (no swap, no copying) on 20 seeds, as a reference. They had to equal the stored runs,
  and they did on all 20.
- **Relatedness during runs:** every 200 states, just before immigrants enter, the slope of the neighbours' mean help
  gene on one's own, also at the final state. Pooled within states by phase of the population's mean gene (rare below
  0.2, rising 0.2-0.9, common 0.9 or more), so states with more gene variation weigh more; not an equal-run average.
- **Probe set "copyx":** the weak band, E1's rule, standing intact (T) and shuffled (X).

**Results** (27.5 CPU-hours; systemd units `ir-copyx-emerge` and `ir-copyx-probe`; analysis `analyse_copyx.py`, valid):

| | E1 (standing intact) | E1X (standing shuffled) | Rung 17c, no swap (20 seeds) |
|---|---|---|---|
| Established (of 200; reference of 20) | 35 | **0** | 10 of 20 |
| First rise | 115 | 0 | 11 of 20 |
| Highest 1,000-state mean gene, median (max) | 0.52 (1.00) | 0.35 (0.425) | |
| Mean population | 128 | 105 | 147.5 |
| Relatedness while helping rare (states sampled) | **0.08** (13,635) | 0.08 (15,372) | **0.44** (2,806) |
| Same, established runs only | 0.06 (731) | – | 0.43 (806) |
| Relatedness while helping rising | 0.075 | 0.074 | 0.22 |
| Probe: relatedness, selection on weak help (± SE) | 0.07, +13.9 ± 0.8 | 0.08, +12.5 ± 0.8 | |

- **Paired by seed** (exact McNemar): E1 against E1X, 35 against 0 (p ≈ 6e-11).
- **E1X had a moderate help gene:** the 1,000-state mean was 0.23 at the end (median), and its highest value in any run
  was 0.425.

**Predictions (written before the run):**
1. The reruns equal the stored runs ~95%: **met**.
2. E1X at most 5 established ~75%: **met** (0).
3. E1 above E1X (p < 0.01) ~80%: **met**.
4. E1's relatedness while helping rare at least 0.30 ~30%: **not met** (0.08).
5. E1's relatedness while helping rare below S0r's ~75%: **met** (0.08 against 0.44).
6. The probe with standing shuffled gives selection below 0 ~70%: **not met** (+12.5).

Four of six met. The status reply during the run had lowered predictions 2 and 3 to ~45% and ~50% after the shuffled
probe came in; that downgrade was wrong. The partial results were looked at during the run and changed nothing
registered.

**Reading.**
- **Registered reading:** establishment was strongly reduced when standing was shuffled (0 of 200, against 35).
- **This tests shuffling standing given copying of the richer neighbour.** It does not show what copying does when
  standing is shuffled, because there is no arm without copying with standing shuffled and newborns swapped. Shuffling
  removes standing's information, but need not remove every effect of the mechanism.
- **Like did not come to sit next to like.** In E1, relatedness of neighbours while helping was rare stayed at about
  0.08, also in the runs that went on to establish (0.06), against 0.44 in rung 17c's own runs.
  - Limits: the samples are taken every 200 states, just before immigrants enter, so short-lived clustering between
    samples is not excluded; and the established-only value conditions on the outcome.
  - Within these limits, in this world, helping arose from none by this route without high sampled relatedness of
    neighbours, and in these runs only with standing intact (which does not show that standing is necessary).
- **Weak help was favoured in the probe with standing shuffled too** (+12.5). In E1X the help gene reached at most 0.425
  (1,000-state mean) and was 0.23 at the end (median); it went beyond 0.5 only with standing intact. Whether selection
  favoured weak help throughout those runs was not measured. This matches the stronger
  help bands (section 3b): there, in the bands from 0.4, more help was favoured with standing intact and selected
  against with it shuffled.
  - Why weak helping pays under copying by energy, with standing shuffled, is not known.
  - Again, a positive probe gradient among weak helpers did not predict establishment.
- **For entry check 11:** in this one world, like next to like (with standing) was one route to arising from none.
  Copying the richer neighbour (with standing) was a second route, and it went without high sampled relatedness of
  neighbours (about 0.08). In both, arising was seen only with standing intact in the tests run.
- **Limits:**
  - one world and one horizon;
  - one copy rule at one rate;
  - relatedness only sampled;
  - a diagnostic, not a level test;
  - help is worth 3 times its cost by assumption.

## 3k. Paper check: why weak helping can pay when the richer neighbour is copied (2026-12-28)

**Why.** Asked for by the user on 2026-12-28, after section 3j. With standing shuffled and newborns mixed, the probe
still favoured weak helping under copying of the richer neighbour (+12.5), while without copying it was disfavoured
(-8.9) and with neutral copying more so (-18.3). Paper only: the model's rules were read and worked through by hand.
No runs and no new code. Code read: EvolvedCooperation
`ecological_models/nowak_mechanisms/indirect_reciprocity/ladder/diag_why_arising_fails/model_swap.py`
(`generation_sp`, `located_catch`, `play_sp`, `imitate`, the copy call in `run_sp`), with the settings of
`probe.kw_17c_copy`.

**The rules that matter** (rung 17c's world, settings as in the probe):
- **Food comes in lumps:** 40 catches of 8 units fall on random cells each state (320 units), a catch is kept only on
  an empty-stock cell, and an individual eats its cell's whole stock. So in a state an individual eats 0 or 8. With
  about 96 individuals, on average at most about 0.42 of them eat in a state (320 units a state; stock left on cells
  nobody visits stays, so in a single state more can eat).
- **The store:** at the start of a state it is the food eaten plus half the energy carried from the last state
  (lam 0.5). Help is paid from it during play: 10 rounds, each individual is donor once per round to a random occupied
  neighbour (no turn without one), a help costs 0.1 and gives the receiver 0.3 (`store[i] -= c / k`,
  `store[j] += b / k`). A helper with help gene G therefore pays about G per state on average (less when it has no
  neighbour, consults and refuses, or cannot afford it; in a single state anything from 0 to 1).
- **Births in lumps of 4:** after play, an individual with a store below 1 starves. Each individual's budget is
  floor(store / 4) births at 4 units each; births are drawn from these budgets (also by individuals that then die by
  background risk) up to the free cells after survival. With about 96 alive at least about 220 cells are free, against
  about 2 births per fed individual, so I assume (not checked) that all budgeted births are funded. Newborns start
  with 0 energy.
- **What is carried:** survivors carry the store left after paying for their funded births, so carried energy is the
  store minus 4 per funded birth.
- **The copy step** (rung 17b's rule, after births, placement and movement): each individual looks at one random
  occupied neighbour. If that neighbour carries more energy, it copies the neighbour's genes with probability
  min(1, difference / 4). So copying compares energy carried after births, not births.

**Step 1: a small cost turns a birth into carried energy.** Take a fed individual whose carried energy from the last
state is below 2 (it then brings in h = half of that, below 1). I assume this is the common case: a fed individual
that keeps both births carries h plus help received minus help paid, mostly below 2; this was not measured. Its store is 8 + h, so it
pays for 2 births and carries h.
- If it pays a cost x per state and h is below x, its store falls below 8. It then pays for 1 birth and carries
  4 + h - x, about 3 to 4, instead of 0 to 1.
- If h is above x, it still has 2 births and carries x less.
- With h spread evenly over [0, 1), x up to 1, no help received and all budgeted births funded: births fall by x per
  fed state, and the mean energy carried rises from 0.5 to 0.5 + 3x.
  The energy balances: x paid, 4x not spent on births, 3x more carried.
- Help received works the other way round. For an individual that keeps both births it adds a birth only if it
  brings the store to 12, which at weak help (a few tenths per state) seems rare; for one whose cost took it below 8
  it can restore the second birth. Help received partly offsets the effect above (not measured).

**Step 2: carried energy is what copying rewards, and it also keeps an individual alive.**
- **Copying:** an individual carrying 3 to 4 is copied by a poorer neighbour that picks it with probability about
  (3 to 4 - the neighbour's energy) / 4. A newborn with 0 energy picking it copies it with probability about 0.75 to 1. One
  carrying 0 to 1 is seldom copied and itself copies richer neighbours. As a rough count:
  - each individual is picked by about one neighbour per state (about 2.6 occupied neighbours, each picking one of its
    own about 2.6);
  - so, in a neighbourhood where picks are about even and the min(1, ...) limit does not bind, one more unit carried
    adds about a quarter of a copy per state: fewer copies lost, more gained. Neighbourhoods are uneven, and a copy
    between individuals with the same genes changes nothing, so this is an order of magnitude only.
  - At x per state, that is of the order of 3x / 4 copies gained per fed state, against x births lost.
- **Survival:** in a state without food, an individual starves unless half its carried energy plus help received,
  minus help paid, reaches 1. At weak help and little help received, one carrying 0 to 1 starves and one carrying 3
  to 4 escapes starvation (background death still applies); enough net help received or paid can change either. A newborn that is not fed in its first state starves unless help received
  reaches 1.
- So the lost birth buys two things: more copies (of the order of 0.75 per unit of cost in a fed state), and escape
  from starvation in the next state without food.

**Step 3: what this does and does not explain.**
- **Consistent with the probe signs.**
  - Without copying, the survival part acts alongside births and help given and received, and weak helping was
    disfavoured (-7.9 and -8.9 with newborns mixed).
  - Copying the richer neighbour adds the copy part, and it was favoured (+13.9 intact, +12.5 shuffled).
  - The copy rule ignores standing, and the copy part comes from the paying helper's own carried energy. Standing can
    still change who pays and who receives, so it is not independent of standing; the close T and X values in the
    probe are consistent with a small role for standing among weak helpers, and do not show it.
- **The rough count does not settle the sign.** Copies gained of the order of 0.75 per unit of cost, against 1 birth
  lost, cannot be compared at this precision. The other terms all have uncertain size:
  - what a birth is worth against a copy is not known: newborns often copy a richer neighbour before they first eat,
    and starve unless fed in their first state, but copied adults also die and are copied over;
  - surviving a state without food is worth something;
  - help paid in states without food lowers carried energy and raises the risk of starving;
  - help given makes neighbours richer, and the helper may then copy a richer neighbour.
  So this is a candidate mechanism found in the rules, not a measured cause.
- **Why standing may matter for stronger help** (a reading, not tested). In the paper example the copy part grows with the
  cost paid up to about 1 per state (whether it does in the runs is not known). The last term above grows with help given: a helper that also helps defectors makes them carry
  more, and then copies them. With standing intact, a strict helper refuses those seen in bad standing, which limits
  this. That fits help gene values staying at 0.2 to 0.43 with standing shuffled, and rising beyond 0.5 only with it
  intact (section 3j), but none of it was measured.
- **Why neutral copying hurt helping (-17 to -18) is not explained here.**

**Relation to the entry checks.** This is the lumpy-births case of entry check 10 (PredPreyGrass `CLAUDE.md` section 3):
the same small cost costs a whole birth in some fed states and no birth (only carried energy) in others. Here the
birth not paid for stays as carried energy, and copying compares carried energy. Route b of entry check 11 may therefore depend on this
mismatch between what copying compares and what reproduction counts, more than on copying as such.
- This suggests (not tested) that a PredPreyGrass design using route b should first check what the copy rule compares
  and how a cost shifts it.
- The effect needs both: a cost that can push a store below a threshold for a funded birth, and a copy rule that
  rewards the energy then kept. Where a design has both, a cost could make the payer look richer there too: a reward
  for paying, not for the help given.

**What would test it** (no run proposed here; the folder was reopened only for sets copy and copyx): a read-only
replay of E1X runs recording, per state and by help gene, the share of fed individuals whose cost took them from
2 births to 1, carried energy after births, copies made and copies received. A sharper test is a copy of the model in
which copying compares the store before births, or births in the last state, instead of carried energy. If the
mechanism carries much of the effect, the probe gradient of E1X should fall there, perhaps below zero; the other
terms above could keep it positive.

**Limits:**
- paper only;
- one world;
- h assumed spread evenly over [0, 1);
- the copy count is rough (it ignores the min(1, ...) cap and the changing neighbourhoods);
- the share of individuals fed, newborns' copying and states without food were not measured.

## 3l. Measuring the lumpy-births candidate in the stored runs (set "mech", 2026-12-28)

**Why.** Asked for by the user on 2026-12-28, after the paper check of section 3k. That check found a candidate reason
in the rules, but a rough count could not say whether it outweighs the lost birth.

**What was done.** Read only: no model was changed and no random number was added.
- **Recording:** inside each worker, three of the model's functions were wrapped to record, per state and individual:
  food eaten, the store before and after play, births, energy kept after births, and copies made and received.
- **Replays:**
  - the probe of section 3j (`copyx`), standing intact (T) and shuffled (X), 200 seeds each;
  - the 200 runs with standing shuffled (E1X), split by the mean help gene at play.
- **Gate:** all 400 probe rows and all 200 E1X rows equalled the stored ones exactly. The measurement's own checks
  held: food only 0 or 8, every changed copy matched to a source, and the parts of the copy channel summed to it.
- **Predictions** were written before the run (EvolvedCooperation commit 4e16a95), after one test seed had been looked
  at.
- **Code and data:** EvolvedCooperation `.../diag_why_arising_fails/measure_copy.py` and `analyse_mech.py`, output
  `data/measure_copy.json` and `data/measure_copy_analysis.json`. Run time 31 minutes, 12.1 CPU-hours.

**Results (probe; per unit of help gene; mean over seeds, SE in brackets).**

| | Standing intact (T) | Standing shuffled (X) |
|---|---|---|
| Fed individuals who lost a birth to net help | 21% | 21% |
| Slope of losing a birth, among the fed | 1.31 (0.03) | 1.25 (0.03) |
| Slope of births, among the fed | -1.31 (0.03) | -1.25 (0.03) |
| Slope of energy kept after births, among the fed | 6.1 (0.1) | 5.5 (0.1) |
| Slope of starving, among the unfed | -0.52 (0.01) | -0.48 (0.01) |
| Slope of copies received, survivors | 0.70 (0.04) | 0.71 (0.04) |
| Change in the mean gene: births channel | -5.3 (1.1) | -5.1 (1.0) |
| Change in the mean gene: copy channel | +19.1 (0.9) | +17.7 (0.9) |
| Probe gradient (last 10 states; the channels sum over all 400) | +13.9 | +12.5 |
| Share of the copy channel credited to sources that lost a birth | 60% | 62% |

- **Channels:** the change in the mean gene in gradient units, split into births (births, starvation and deaths)
  and copying.
- **Credit:** a copy is credited to the richer neighbours whose genes the copier took. About a fifth of the copy channel
  came from copies with more than one such neighbour.
- **Checks on assumptions in 3k:**
  - the free-space cap on births never bound;
  - help received almost never added a birth to a fed individual (31 times in about 5.4 million);
  - about three quarters of the copies were made by newborns.

**E1X runs (standing shuffled, from no helping), per run:**
- **While helping was rare** (mean gene below 0.2): the same pattern.
  - Slope of losing a birth 0.83 (SE 0.004); slope of energy kept 3.5 (SE 0.02).
  - The copy channel added +2.0 to the mean gene and the births channel took away 0.5.
- **While helping was higher** (mean gene at play 0.2 or more; in these runs the 1,000-state mean never passed 0.425):
  the effect per unit of gene was about half.
  - Slope of losing a birth 0.44; slope of energy kept 1.5.
  - The two channels about cancelled: copy +2.2, births -2.2.
  - This was looked at after the run, not registered. It is consistent with the help gene levelling off at 0.2 to
    0.43 there (section 3j), but does not show why.

**Predictions** (written before the run; probe X arm unless stated). All six met:

| | Prediction | Chance | Outcome |
|---|---|---|---|
| m1 | births channel below 0 and copy channel above 0, each beyond 2 SE | ~70% | met (-5.1, +17.7) |
| m2 | slope of losing a birth on the gene above 0, beyond 3 SE | ~90% | met (1.25, 50 SE) |
| m3 | slope of energy kept on the gene above 0, beyond 3 SE | ~85% | met (5.5, 45 SE) |
| m4 | copy channel summed over seeds above 0, and more than half of it from sources that lost a birth | ~55% | met (62%) |
| m5 | free-space cap binds in under 1% of states, in each probe arm and in E1X | ~85% | met (never) |
| m6 | E1X while helping was rare: both slopes above 0 beyond 3 SE, copy channel above 0 beyond 2 SE | ~60% | met |

**Reading** (as registered): the measurement is consistent with the candidate carrying much of the copy channel,
under the attribution rule.
- In these runs a small cost of helping often took a fed helper from 2 births to 1. The birth not paid for stayed as
  kept energy, and richer neighbours were copied.
- Copying added more to the help gene than births took away. With standing intact the numbers were about the same.
- **Not shown:**
  - that the lost births cause the copies: an intervention would be needed, for example copying that compares the
    store before births;
  - what carries the other 40% of the copy channel;
  - why standing mattered for helping to become established (section 3j).
- **For the goal:** if this reading holds, route b is weaker evidence for cooperation in this world than it looked.
  - The numbers fit the reading that paying the cost, by making the payer look richer to the copy rule, carried much
    of the copying gain. The 62% is a net share credited by a rule; the measurement cannot separate this from other
    benefits of helping that go with the same individuals.
  - A PredPreyGrass design that relies on copying by success would first have to check what its copy rule compares
    (entry check 10's lumpy births).

**Limits:**
- one world;
- one copy rule at one rate;
- the source of a copy is credited by a rule;
- correlations within states, not an intervention;
- help is worth 3 times its cost by assumption;
- a diagnostic, not a level test.

## 3m. Copying that compares the store before births (set "pre", 2026-12-28)

**Why.** Asked for by the user on 2026-12-28 ("Do next steps", step 1 after section 3l). Section 3l was a correlation:
copying gained most where a helper had just lost a birth. This set is the intervention it named: the copy rule
compares a signal in which a birth no longer counts against the parent.

**What was changed.** One option in the tested copy of the model (`model_swap.py`, `imit_sig`, off by default; the
default reproduces every stored run):
- **E1** (stored, section 3i): the copy signal is the energy kept after births (each birth takes 4 units).
- **"pre"**: the store before births (food, help received and half of last state's kept energy). A birth weighs 0
  in the signal instead of -4, for every parent, not only for births lost to helping.
- **"income"**: the store minus the carried energy, so neither births nor carry-over enter. This is not a
  one-variable change.
- Newborns compare 0 in every case. Copy rule, newborn mixing (every newborn moved) and standing intact as in E1.

**Arms** (seeds 2000-2199, from no helping, to state 160,000; registered before the run, EvolvedCooperation commit
21ee9ca, with predictions):
- **P1**: "pre" at E1's copy probability (1.0);
- **P0.25**: "pre" at probability 0.25, chosen to match E1's copy rate in a timing check (first 4,000 states,
  3 seeds: E1 0.056-0.077, P0.25 0.052-0.054 copies per individual-state);
- **I0.25**: "income" at 0.25, reported separately;
- **E1r**: E1 rerun on 20 seeds, which had to equal the stored rows (gate).
- P1 and P0.25 co-primary; each differs from E1 in one further thing, the copy rate or the probability.
- **Probe** (as in section 3j, weak band, standing intact T and shuffled X): the copyx world rerun (had to equal the
  stored rows) and the three new signals. Each world has its own seeds.

**Gates:** the 20 E1r rows and all 400 copyx probe rows equalled the stored ones exactly; valid. 31.3 CPU-hours
(emergence) plus 0.6 (probe); systemd units `ir-pre-emerge`, `ir-pre-probe`; analysis `analyse_pre.py`, output
`data/emerge_swap_pre_analysis.json`.

**Results, from no helping (of 200 runs; McNemar exact, paired by seed, against E1):**

| Arm | Copy signal | Probability | Established | First rise | High at end | Copies per individual-state (whole runs) | Against E1 |
|---|---|---|---|---|---|---|---|
| E1 (stored) | energy kept after births | 1.0 | **35** | 115 | | 0.13 | |
| P1 | store before births | 1.0 | **13** | 53 | 33 | 0.23 | 32 vs 10, p ≈ 0.0009 |
| P0.25 | store before births | 0.25 | **0** | 1 | 1 | 0.055 | 35 vs 0, p ≈ 6e-11 |
| I0.25 | this state's income | 0.25 | **0** | 0 | 0 | 0.053 | 35 vs 0, p ≈ 6e-11 |

**Probe (gradient on the help gene ± SE; neighbour relatedness r):**

| World | Standing intact (T) | Standing shuffled (X) |
|---|---|---|
| E1's signal (copyx rerun) | +13.9 ± 0.8, r 0.07 | +12.5 ± 0.8, r 0.08 |
| Store before births, p 1.0 | -0.4 ± 1.2, r 0.21 | +3.4 ± 1.1, r 0.21 |
| Store before births, p 0.25 | -1.6 ± 1.3, r 0.04 | -5.5 ± 1.1, r 0.04 |
| Income, p 0.25 | -4.9 ± 1.3, r 0.04 | -6.1 ± 1.2, r 0.04 |

**Correction to the registration (found after the run, in the results review).** The registration said E1 copied
0.05 times per individual-state over its whole runs in set "copy"; the stored rows give 0.13 (as in section 3i's
table). The choice of 0.25 rested on the 4,000-state timing check, where the rates matched. Over whole runs the match
failed: P0.25 copied less than half as often as E1 (0.055 against 0.13; E1's runs without establishment 0.105), and
P1 about 1.8 times as often. The two co-primary arms bracket E1's realised rate.

**Predictions** (written before the run):

| | Prediction | Chance | Outcome |
|---|---|---|---|
| 1 | gates pass | ~95% | met |
| 2 | P0.25 at most 10 established | ~60% | met (0) |
| 3 | E1 above P0.25, McNemar p < 0.01 | ~60% | met (p ≈ 6e-11) |
| 4 | I0.25 at most 10 established | ~65% | met (0) |
| 5 | P1 at most 10 established | ~55% | **not met** (13) |
| 6a | probe X: P0.25 gradient below 0 | ~55% | met (-5.5) |
| 6b | probe X: I0.25 gradient below 0 | ~65% | met (-6.1) |
| 7 | probe T: P0.25 below the copyx gradient by more than 3 SE of the difference | ~85% | met (15.5, SE 1.5) |

**Reading** (as registered): **reduced in both arms.** The strong band (both arms at most 10) was missed, because P1
had 13.
- At E1's copy probability, with funded births no longer counted against the copy signal, establishment fell from 35
  to 13 of 200 (63% fewer), although P1 copied more often than E1. P0.25, which copied less than half as often as E1,
  gave none.
- In the probe, weak helping was no longer favoured with standing shuffled at probability 0.25 (-5.5 and -6.1, against
  +12.5), but still was at probability 1 (+3.4 ± 1.1). With standing intact P1's gradient was about zero (-0.4 ± 1.2),
  so the probe does not explain the 13 established runs.
- Consistent with route b being sensitive, in this world, to the copy signal and the copy rate that changed with it;
  their separate parts were not identified, nor the share of the route that the birth charge carries.
- **Not settled:**
  - the part played by the changed copy rates (bracketing cannot exclude an effect of the rate that is not monotonic,
    and whole-run rates follow the runs' own course);
  - carried energy (half of last state's kept energy is still in the "pre" signal);
  - changes in how neighbours rank and how often a difference saturates the copy probability;
  - births lost to helping are not separated from other births.
- **For the goal:** together with section 3l, route b in this world is consistent with some of its apparent support
  for helping coming from a copy signal, energy kept after births, that goes with paying the cost of helping; the data
  do not show that the rule rewards paying the cost, or how much. A PredPreyGrass design that relies on copying
  by success must check that its copy rule does not reward the cost itself (entry check 11, caution added 2026-12-28).

**Limits:** one world; one copy rule; two probabilities; help worth 3 times its cost by assumption; a diagnostic, not
a level test.

## 3n. The two copy signals at each other's copy rates (set "rate", 2026-12-28)

**Why.** Asked for by the user on 2026-12-28, after section 3m: in set "pre" each new arm changed the realised copy
rate as well as the copy signal, so the two could not be told apart.

**What was done.** Only the copy probability p changed. Each signal ran at the other's realised whole-run copy rate:
- **old signal** (energy kept after births, E1's rule) at the rate of "pre" at p 0.25 (0.0547 copies per
  individual-state);
- **new signal** (store before births) at E1's rate (0.127).
- **Choice of p:** fixed before any test run, inside the same job. A calibration on other seeds (2200-2219, full runs)
  gave each signal's rate at two values of p; p was read off the straight line through them. The old signal's p was
  extrapolated (0.56, from 0.35 and 0.5), the new signal's interpolated (0.57, from 0.45 and 0.65). Then 200 runs each
  on seeds 2000-2199, compared paired by seed with the stored runs (exact McNemar).
- **Registered before the run** (EvolvedCooperation commit a164bf9), after a Codex design review and a targeted
  re-review.
- **Caveats in the design:** the match is of the aggregate rate only. When copying happens, who copies whom and the
  direct effect of p are not matched. The targets came from stored runs on the same seeds, whose outcomes were known,
  so the p-values are those of a follow-up diagnostic, not independent confirmation.
- 25.1 CPU-hours; systemd unit `ir-rate-emerge`; analysis `analyse_rate.py`, output
  `data/emerge_swap_rate_analysis.json`; valid.

**Results** (established of 200 runs; copies per individual-state over whole runs):

| Copy rate | Old signal (energy kept after births) | New signal (store before births) | Paired test |
|---|---|---|---|
| about 0.055 | **2** (p 0.56, this set; rate 0.057, +3.5% off target) | **0** (p 0.25, set "pre") | 2 vs 0, p = 0.5 |
| about 0.127 | **35** (p 1.0, E1) | **2** (p 0.57, this set; rate 0.128, +1% off target) | 34 vs 1, p ≈ 2e-9 |
| about 0.233 | not reachable (p would exceed 1) | 13 (p 1.0, set "pre") | |

- Both test arms were matched (within 20% of their targets). First rises: 40 (old signal, p 0.56) and 13 (new
  signal, p 0.57). No run died out.
- **Calibration** (20 seeds each, not tested): no run established at any of the four calibration values.
- **Secondary comparisons:**
  - old signal at p 0.56 against E1: 2 vs 35, p ≈ 1e-8;
  - new signal at p 0.57 against p 1.0: 2 vs 13, p ≈ 0.007;
  - new signal at p 0.57 against p 0.25: 2 vs 0, p = 0.5.

**Predictions** (written before the run):

| | Prediction | Chance | Outcome |
|---|---|---|---|
| 1a | old signal's arm matched | ~75% | met (+3.5%) |
| 1b | new signal's arm matched | ~80% | met (+1%) |
| 2 | old signal above P0.25, p < 0.01 | ~65% | **not met** (2 vs 0) |
| 3 | E1 above the new signal at E1's rate, p < 0.01 | ~75% | met |
| 4 | new signal at E1's rate at most 10 | ~65% | met (2) |
| 5 | old signal at the low rate below E1, p < 0.05 | ~55% | met (2 vs 35) |
| 6 | reading "both persisted" | ~50% | **not met** |

**Reading** (as registered): **split.** No difference was shown in the low-rate pair; in the high-rate pair the
difference persisted.
- **High-rate pair:** at similar aggregate copy rates (about 0.127), the old signal gave 35 established runs and the
  new one 2. Matching the aggregate rate did not remove the difference there. This is consistent with the copy signal
  mattering beyond the aggregate rate.
- **Low-rate pair:** both signals gave almost none (2 and 0). This pair is near a floor: it cannot distinguish a
  rate-only explanation of set "pre"'s 0 at p 0.25 from an additional effect of the signal.
- **Under both signals establishment rose steeply as p increased:**
  - old signal: 2 at a rate of 0.057, 35 at 0.127;
  - new signal: 0 at 0.055, 2 at 0.128, 13 at 0.233.
  So set "pre"'s 13 at p 1.0 came at almost twice E1's copy rate.
- **Not separated:** when copying happens, who copies whom, the direct effect of p, and births lost to helping as
  against other births.
- **For the goal:** in this world establishment was sensitive to both the overall copy rate and the copy signal: at
  about E1's rate, with a birth no longer counted against the parent in the signal, it went from 35 to 2 of 200.
  Together with section 3l, this is consistent with some of route b's apparent copying gain going with copying that
  compares energy kept after births. Because the 62% credited share is a correlation and the copying dynamics were not
  matched, these results do not show how much; they do weaken route b as evidence that helping itself pays.

**Limits:**
- one world and one copy rule shape;
- aggregate rates matched, nothing finer;
- the old signal could not be run at the new signal's highest rate;
- help worth 3 times its cost by assumption;
- a diagnostic, not a level test.

## 3o. The copying route closed (2026-12-28)

Closed at the user's request, without further runs. What sections 3i-3n leave, in rung 17c's world with all newborns
mixed (help worth 3 times its cost by assumption):
- Copying the genes of a neighbour that carried more energy was associated with helping becoming established from
  none in 35 of 200 runs; none without copying, with copying a random neighbour or with standing shuffled (3i-3j).
- That copy rule compared energy kept after births paid in lumps. In the stored runs a crediting rule linked 62% of the copying gain to
  sources that had lost a birth to net help (a correlation, not shown to be the cause; 3l). With the rule comparing the
  store before births, helping was established in 13 of 200 runs at the same prescribed copy probability, at almost
  twice the realised copy rate (0.233 against 0.127 copies per individual-step; 3m), and in 2 of 200 at the old rule's
  realised rate, against 35 (paired McNemar, 34 against 1, p about 2e-9; 3n).
- Reading: in this world route b gives at most weak, model-specific evidence that helping itself pays, and not a
  clean test of it. Once the copy signal compared the store before births instead of the energy kept after them,
  helping became established in 13 of 200 runs at the highest copy rate tried, and in 2 of 200 at the old rule's
  rate.
- Left open, not pursued: copy timing and who copies whom were not matched; one world, one copy rule shape.
- For PredPreyGrass: neither of its base worlds has copying, so route b would first need copying of a neighbour's
  traits, with the caution in entry check 11 (the copy signal must not reward paying the cost). Not proposed.

Reopening needs the user's approval.

## 4. What this may mean for future designs (paper)

- **In the worlds probed, weak helping was not favoured without close relatives as neighbours.**
  - Help worth 3 times its cost by assumption did not change that (rung 17c's help in the chase economy).
  - Whether a design needs relatives for the start is not shown: the probe gave every individual a weak gene and did not
    follow helping from none.
- **If relatives are needed for the start, that sits uneasily with entry check 8,** which asks that the control lose
  cooperation also when newborns start next to their parent.
  - In rung 17c both happened: helping arose among neighbours at r about 0.45, and the shuffled control still lost common
    helping.
  - In rungs 19b and 20a the controls rose too.
  - So a design might need relatives for the start, and a protection that relatives alone cannot replace for the rise to
    common. Rung 17c is the one world where both were seen.
  - Sections 3c and 3d add that in rung 17c's world, in one strong band, standing did not keep more help favoured once
    neighbours were unrelated, also with mean neighbour counts and population about held (3d). If that holds elsewhere, a
    design may need related neighbours at strong help too, not only at the start; this is not shown (helping was not
    followed from rare, one world, two bands).
  - Section 3e adds a test from none: in rung 17c's world, with standing intact but neighbourhoods mixed, helping did
    not become established by state 160,000 (0 of 200, against 75). For a design this suggests (does not show) a first
    check: how related neighbours are while helping is rare, before any protection is tested. This need not clash with
    entry check 8 (the control must lose cooperation also with newborns next to the parent): in rung 17c, related
    neighbours alone did not get helping going (its shuffled control had no first rise in 200 runs, with newborns
    beside the parent). Whether that control loses helping once it is common is not tested here.
  - Section 3f adds that a quarter of newborns mixed (relatedness 0.14) already stopped it almost entirely (1 of 200),
    so the margin was small: in that world, arising from none was seen only near r 0.46.
  - Section 3g fills in the curve: 43 of 200 established at relatedness 0.35, 16 at 0.27, so half of rung 17c's count
    was lost between 0.35 and 0.27. For a design this suggests (does not show) a rough first bar of about 0.3 for the
    relatedness of neighbours while helping is rare, in a world like rung 17c's; PredPreyGrass's 0.03-0.04 within 200
    is far below it (the comparison is qualitative).
  - Section 3h adds that, in rung 17c's world, keeping like next to like while moving individuals kept arising (80 of
    200); so what such a design would need to keep is the clustering of the traits, not individuals staying in place.
- **For PredPreyGrass** (paper, then one measurement):
  - Newborns are placed beside the parent (discrete world) or 2 radii away (continuous world), so neighbours may be
    closely related.
  - But food is spread (grass everywhere, prey met by moving). In the grid, spread food went with less skew and less
    related neighbours.
  - Measured afterwards (2026-12-26, `predpreygrass/non_evolutionary/continuous_space/base_environment_continuous`
    RESULTS.md section 6, trained policies of BE-01 to BE-05): within 200, where a predator has about 2.5 neighbours
    (the grid's 2.6), relatedness by founder lineage was 0.03-0.04, against the grid's 0.46; 0.08-0.09 within 100 and
    0.14-0.16 within 50 (possibly mostly parents and recent newborns; not separated). The comparison is qualitative
    (different neighbourhoods, and an identity measure instead of the grid's slope), but these values are nearer the
    grid's mixed cases, where weak help was selected against and, with neighbourhoods mixed, helping did not become
    established from none. If a PredPreyGrass design needed related neighbours, it would have to keep relatives
    together; whether it needs them is not shown.
  - A paper check followed (2026-12-26, [`../like_with_like_in_ppg/README.md`](../like_with_like_in_ppg/README.md)):
    under a simple model fitted to that measurement, relatives stay within 200 for about 100 steps after a birth, and
    0.3 would need about 11-12 times longer; newborns placed closer would barely help, so only a structural change
    (home ranges, camps that offspring stay in, or copying of neighbours) could reach the bar.
  - The discrete base world, measured on 2026-12-27 (its RESULTS.md section 1), comes much closer: 0.24-0.28 among the
    8 Moore neighbours and 0.16-0.19 within 4 cells (about 2.6 neighbours), still below about 0.3.

## 5. What this does not show

- **Sections 1-3d are not rare-invader tests:** every individual got a gene, and helping was not followed from none.
  Sections 3e-3h follow helping from none, but only in rung 17c's world and to state 160,000.
- **Weak help in sections 1-3,** at most 0.2 and strict, over 400 states. Section 3b adds bands up to 0.8 in rung 17c's
  world only; there standing mattered clearly in the bands from 0.4 (no threshold located), but band, population size
  and relatedness change together. Section 3c places newborns at random in one band (0.4-0.6) only. Section 3d mixes neighbourhoods in two bands (0-0.2 and 0.4-0.6) only.
- **grad compares by sign** across the two groups of worlds (fixing and not fixing by state 400), not by size.
- **r is identity by founder lineage** with mutation off, which is higher than relatedness in evolving runs.
- **One intervention (newborn placement), in one world,** used in table 2 (weak help) and table 4 (one strong band).
  - Newborn placement changes the neighbourhood, interactions and later demography together.
  - It shows that placement can turn selection on weak help negative in rung 17c's world. It does not show which of
    those parts does it, nor that placement explains the chase economy.
- **The lineage count** is a coarse proxy for skew, taken after 10 states only.

## 6. Chances (judgement, for estimate tracking)

- **Proposal (2026-12-26):** a clear common factor ~50%; a design reaching level 3 from it ~5%. Level 3 means
  cooperation rises from a rare start above a control.
- **Outcome:** one common factor found, the relatedness of neighbours, for selection on weak helping. It is supported by
  one intervention in one world, and it is not the whole story: the team hunt at r 0.46 was not favoured overall.
- **New:** a design reaching level 3 from this ~5%, unchanged.
  - The factor suggests what to keep: newborns near the parent, and help that pays among relatives when weak.
  - But it was already present in rungs 19b and 20a, where the controls rose too.
- **Level 1** (cooperation starting rare arises and lasts while defectors keep arising) in PredPreyGrass stays ~0.7%.
- **Bands (section 3b), proposal (2026-12-26):** standing intact clearly beats shuffled in some band ~60%; a design
  reaching level 3 from it ~5%. **Outcome:** met (bands 0.4-0.6 and 0.6-0.8, by 28 and 48 SE). Level 3 from it stays ~5%:
  in this grid weak help was favoured where neighbours were relatives and strong help only with standing intact, which
  suggests (does not show) that a design may need both; rung 17c already had both, and how to get both into
  PredPreyGrass is the open part.
- **Newborns placed at random (section 3c), proposal (2026-12-26):** a clear answer either way ~75%; a design reaching level 3 from
  it ~5%. Registered predictions: T above 0 at pdisp 1.0 ~55% (not met), X below 0 ~85% (met), T above X by 3 SE ~75%
  (met). **Outcome:** a clear answer for this band: with newborns placed at random, standing intact
  did not keep more help favoured. Level 3 from it stays ~5%: it hints (does not show) that a design may need newborns
  near the parent as well as a protection at strong help too.
- **Cell swap (section 3d), proposal (2026-12-26):** a clean separation ~50%; a design reaching level 3 from it ~5%.
  Registered predictions all met (r below 0.1 ~80%, T below 0 in the strong band ~55%, both arms below 0 in the weak
  band ~60%, population within 15% ~60%). **Outcome:** a partial separation in this world: with mean neighbour counts
  and population close, mixing neighbourhoods turned the same signs as random placement with only small changes in
  those means, so a large part for them seems unlikely but is not excluded (the swap also changes position relative
  to food and whom one meets). Level 3 from it stays ~5%:
  it sharpens what a PredPreyGrass design would need to check first (how related a predator's neighbours are), but
  does not give a design.

- **From none with the swap (section 3e), proposal (2026-12-26):** a clear difference (helping rises without the swap,
  rarely with it) ~60%; a design reaching level 3 from it ~5%. Registered predictions all met. **Outcome:** a clear
  difference (0 against 75 of 200 established). Level 3 from it stays ~5%, PredPreyGrass level 1 ~0.7%: it suggests a
  first check for a design (how related neighbours are while helping is rare), but the swap does not separate
  relatedness from its other changes, and PredPreyGrass predators' neighbours were then measured at r 0.03-0.04 within 200 (section 4).
- **PredPreyGrass measurement (section 4), proposal (2026-12-26):** the measurement works ~70%; a design reaching level
  3 from it ~3%. **Outcome:** it worked (shuffled-tag control about 0; RESULTS.md section 6 of the base world): r 0.03-0.04
  within 200, nearer the grid's mixed cases. Level 3 from it ~3%, unchanged: it says that a design relying on related
  neighbours would first have to keep relatives together, which no design so far does.
- **Share of newborns mixed (section 3f), proposal (2026-12-26):** registered predictions above (no separate level
  chance was stated; ~5% assumed, as for section 3e). **Outcome:** two met, one not met (at a quarter mixed 1 established,
  20 predicted), one not resolved (the relatedness grid jumped from 0.46 to 0.14). The prediction at a quarter mixed was
  too optimistic: arising was less robust than expected. Level 3 from it stays ~5%, PredPreyGrass level 1 ~0.7%; it
  makes the bar a PredPreyGrass design would have to clear higher (its measured 0.03-0.04 within 200 is below the 0.14
  at which arising already almost stopped in the grid; the comparison is qualitative).
- **5% and 10% mixed (section 3g), proposal (2026-12-26):** registered predictions above, ~35-75%; level 3 from it ~5%.
  The status reply during the run lowered three of them (to ~40%, ~40% and ~25%) after seeing the probe's positive
  gradients; all five were met, so that downgrade was too pessimistic: the probe's gradient was a poor guide to
  arising. **Outcome:** the curve is placed (half lost between relatedness 0.35 and 0.27). Level 3 from it stays ~5%,
  PredPreyGrass level 1 ~0.7%: it gives a rough bar (about 0.3 in a world like rung 17c's) that PredPreyGrass's
  measured 0.03-0.04 is far below, but no design that would reach it.
- **Matched swap (section 3h), proposal (2026-12-26):** a clear answer ~50% (in the next-step list); registered
  predictions 45-70%. **Outcome:** a clear answer: arising kept (80 of 200) with the trait map kept and individuals
  moved. Three of four registered predictions met; "fewer than rung 17c" (~50%) was not (no loss at all). Level 3
  from it stays ~5%, PredPreyGrass level 1 ~0.7%: it narrows the factor to the clustering of like traits, which a
  PredPreyGrass design would have to produce, but gives no design.
- **Copying (section 3i), proposal (2026-12-27):** in the paper check (like_with_like_in_ppg section 6) a clear answer
  ~60%; registered predictions 20-85%, one of six met. **Outcome:** a clear answer for neutral copying (no help to
  arising), and an unexpected one for copying the richer neighbour (35 of 200; at most 5 predicted at ~85%). The
  predictions were too pessimistic about payoff-biased copying and too optimistic about neutral copying raising
  relatedness. Level 3 from it ~5%, unchanged, and PredPreyGrass level 1 ~0.7%, unchanged: it points to a possible second route
  in the grid, but the route is untested without standing and in PredPreyGrass.
- **Standing shuffled under copying (section 3j), proposal (2026-12-27):** a clear answer ~75%; level 3 from this route
  in the grid ~10% if the control stays near 0. Registered predictions: four of six met. **Outcome:** a clear answer
  (0 of 200 with standing shuffled; relatedness during the runs about 0.08). The mid-run downgrade of predictions 2 and 3
  was wrong. Level 3 itself (cooperation rises from a rare start, clearly above a control) was not tested: this is a
  diagnostic with an assumed benefit. PredPreyGrass level 1 (cooperation starting rare arises and lasts while defectors
  keep arising) stays ~0.7%. The route was seen only with standing intact, which PredPreyGrass lines have not kept.

- **Paper check of route b (section 3k), proposal (2026-12-28):** a clear explanation ~50%; level 3 (cooperation rises
  from a rare start, clearly above a control) from it ~5%. **Outcome:** partly met. A candidate mechanism was found
  in the rules: births in lumps of 4 turn a small cost into carried energy, which copying compares. But a rough count
  does not settle its sign, and it was not measured. Level 3 from it ~5%, unchanged; PredPreyGrass level 1 (cooperation
  starting rare arises and lasts while defectors keep arising) stays ~0.7%. If the mechanism holds, route b is
  weaker evidence for cooperation than it looked: it would partly reward paying a cost, not the help given.

- **Measurement of the candidate (section 3l), proposal (2026-12-28):** a clear measurement ~75%; level 3 from it ~5%.
  Registered predictions 55-90%, all six met. **Outcome:** a clear measurement, consistent with the candidate. Level 3
  (cooperation rises from a rare start, clearly above a control) from this route ~3%, down from ~5%: the numbers fit
  the reading that the route partly rewards paying rather than helping. PredPreyGrass level 1 (cooperation starting rare arises and lasts
  while defectors keep arising) stays ~0.7%.

- **Intervention: copying compares the store before births (section 3m), proposal (2026-12-28):** a clear answer ~70%;
  level 3 from route b ~3%. Registered predictions 55-95%, seven of eight met (P1 at most 10 not met: 13).
  **Outcome:** a clear answer in one direction (reduced in both arms), not the strong band. Level 3 (cooperation rises
  from a rare start, clearly above a control) from route b ~2%, down from ~3%: with the birth no longer counted against
  the copy signal, most established runs went (copy rates changed too). PredPreyGrass level 1 (cooperation starting rare arises and lasts while
  defectors keep arising) stays ~0.7%.

- **The two signals at matched copy rates (section 3n), proposal (2026-12-28):** a clear answer ~65%; level 3 from
  route b stays ~2%. Registered predictions 50-80%, five of seven met (the old signal above P0.25 and "both persisted"
  not met). **Outcome:** a clear answer at E1's rate (35 against 2), none at the low rate (a floor). Level 3
  (cooperation rises from a rare start, clearly above a control) from route b ~1.5%, down from ~2%: at a similar
  aggregate copy rate, helping hardly arose once births no longer counted in the copy signal. PredPreyGrass level 1
  (cooperation starting rare arises and lasts while defectors keep arising) stays ~0.7%.

- **Copying route closed (section 3o, 2026-12-28):** no runs, no prediction (wording reviewed by Codex, gpt-reserve:
  "prescribed" probability, realised rates and the paired test added, the reading limited to "at most weak,
  model-specific evidence, not a clean test"). Level 3 (cooperation rises from a rare
  start, clearly above a control) from route b stays ~1.5%; PredPreyGrass level 1 (cooperation starting rare arises
  and lasts while defectors keep arising) stays ~0.7%.

## Review

- **Tests:** 5 pass (exit 0): neighbour counts on a hand-made grid and across the torus edge, the within-state slope
  ignoring drift of the mean, distinct seeds, complete world sets.
- **Codex, full review** (gpt-reserve, medium, 2026-12-26; `data/codex_review.txt` in the EvolvedCooperation folder).
  It ran on gpt-reserve by mistake: the model script gave gpt-6.3-astra for a verdict review, since weekly usage had
  just reset.
  - No indexing or pooling bug.
  - It asked whether `reseed=True` with `init` is a pure continuation. It is: with `init`, `run_sp` makes no start draws
    and no view reset, and `reseed` only reseeds the random stream (rung 20a's model, docstring and lines 3159-3175), as
    rung 17c's blocks do.
  - Fixed: the gene draw has its own random stream (rerun gives table 1); a guard for zero starting variance; a count of
    runs with r defined.
  - Wording taken: T and X differ in some worlds; r of 0.45 is not sufficient; the lineage count is only an early proxy;
    grad sizes do not compare between fixing and non-fixing worlds; table 2 isolates placement only within rung 17c's
    world.
- **Codex, targeted re-review** (gpt-6.3-astra, medium; `data/codex_rereview.txt`), on the fixes and this note. All
  points taken:
  - T-X gaps of 3.5 SE were understated. They are now listed, and "did not decide" became "less than relatedness did".
  - The probe tests weak helping spread across all, not rare invasion. The "two phases" reading is now a hypothesis,
    section 4 is conditional, and the site sentence was changed to match.
  - The cross-world claim "more strongly than anywhere else" and the team-size mechanism were removed or marked as a
    guess.
  - The SEs quoted for the predictions were dG's. grad SEs are now computed per run and quoted.
  - The tables now give founders, say that r and lineages are from arm T, and flag rung 19b's fewer founders.
  - The zero-variance guard labelled excluded runs as extinct. It now marks them excluded; none occurred, and the rerun
    gave identical numbers.
- **Codex, review of the bands set** (gpt-6.2-sol, medium, 2026-12-26; `data/codex_review_bands.txt`). Band draw
  correct, earlier seeds unchanged, table and prediction verdicts match the raw output. All four points taken:
  - the gap column is the gap divided by its SE, now labelled so;
  - the test did not exercise the draw: the draw is now a function (`draw_genes`, same random calls, so the results are
    unchanged) with its own test (8 tests pass after the re-review, exit 0);
  - "the sign turned between 0.2 and 0.4" claimed a threshold the bands cannot locate (both low gaps within 3 SE): now
    "mattered clearly in the two bands from 0.4";
  - "relatives no longer carried it" and "what a design needs at each stage" went beyond a design in which help level,
    population size and relatedness change together: now hedged, and the site sentence names that everyone started
    with a gene in the band.
- **Codex, targeted re-review of these fixes** (gpt-6.2-sol, medium; `data/codex_rereview_bands.txt`). Four leftovers,
  all taken: the gap column now carries the sign; a test now checks that `job()` uses `draw_genes`; the note and site no
  longer say the bands fit the "becoming common" half (they vary help strength with everyone helping); "relatedness did
  not by itself" became "the direction followed standing; the part played by relatives is left open".
- **Codex, review of the nokin set** (gpt-6.2-sol, medium, 2026-12-26; `data/codex_review_nokin.txt`). No code or number
  issue. Two wording points, both taken: random placement is not a direct test of whether relatives are needed (it also
  changes neighbour counts and population size, and r is a regression on the help gene), so "relatives removed" and the
  design claim "throughout" were replaced; the ladder README and site now say that only the 0.4-0.6 band was placed at
  random, and the site no longer says "nothing else changed". 9 tests pass (exit 0).
- **Codex, targeted re-review of these fixes** (gpt-6.2-sol, medium; `data/codex_rereview_nokin.txt`). One leftover,
  taken: the short answer still used placement to weigh the kin-first hypothesis, and the chances heading said "no
  relatives"; both now speak of placement only.
- **Codex, review of the swap set** (gpt-6.2-sol, medium, 2026-12-26; `data/codex_review_swap.txt`). The swap itself
  correct (grid and positions consistent, no self-swap, occupancy kept, placed after the placement checks and before
  inheritance; no draw at pswap 0). Three points, all taken:
  - "clean separation" and "unrelated neighbours alone" overstated what the swap isolates (it also moves individuals
    relative to food and changes whom they meet; only the means were held): reworded in the note, folder README,
    ladder README and site;
  - four table entries were misrounded: fixed;
  - the tests did not check the swap directly: it is now a function, `swap_cells`, with direct tests (no move at
    pswap 0, one swap per newborn at 1, occupied cells kept, no self-swap, survivors drawn as partners, partner uniform
    over the others); 18 tests pass (exit 0), and a rerun of the set gave a byte-identical output file.
- **Codex, targeted re-review of these fixes** (gpt-6.2-sol, medium; `data/codex_rereview_swap.txt`). Three leftovers,
  all taken: the folder README had the nokin predictions under the swap paragraph (moved); "not needed to explain"
  still overstated, since the means fell up to 6% in the strong band (now "a large part for them seems unlikely, not
  excluded", and the heading says "nearly held"); the direct tests could not tell partners drawn from survivors only
  (a test now requires that another newborn is drawn as a partner, about half the time with three individuals); 19
  tests pass (exit 0).
- **Codex, review of `emerge_swap.py` before its results were read** (gpt-6.2-sol, medium;
  `data/codex_review_emerge.txt`). The copied run logic and the definitions were found faithful; two points, both
  taken in a separate script (`analyse_emerge.py`, written before the results were read, the running script left
  untouched): the run is marked invalid and no inference printed unless all 20 identity seeds match (they did); a paired
  test by seed is reported next to the registered unpaired Fisher test. 23 tests pass (exit 0).
- **Codex, review of the results** (gpt-6.2-sol, medium; `data/codex_review_emerge_results.txt`). Four points, all
  taken: the validity gate now checks the exact seed sets and rejects duplicates (the result is unchanged: valid);
  "needed related neighbours" and "removing either one stopped it" attributed the result to relatedness, which the swap
  does not separate from its other changes (reworded); "did not arise" became "did not become established by
  160,000" (one run had a first rise), and the shuffled control is described by its zero first rises; table 6 and the
  population comparison now name their sources (rung 17c's stored T and X runs computed by `analyse_emerge.py`; the
  10 unestablished S0 seeds).
- **Codex, targeted re-review** (gpt-6.2-sol, medium; `data/codex_rereview_emerge_results.txt`). One leftover, taken: the
  entry check 8 sentence read the shuffled control's zero first rises as losing cooperation; it now says only that
  related neighbours alone did not get helping going there.
- **Codex, review of the dose set** (gpt-6.2-sol, medium, 2026-12-26; `data/codex_review_dose.txt`). It agreed with the
  four verdicts (met, not met, met, not resolved). Points taken: the validity check covered seeds only (now also the
  recorded share, the horizon, and the validity of section 3e's run); the arms share seeds, so an exact McNemar test
  paired by seed is now the main comparison, with the unpaired Fisher test kept for comparison only. A point on
  extinction clearing establishment changes nothing (no run died out). The job queue does not stop early on a failure
  (housekeeping, left as is: the run finished).
- **Codex, targeted re-review** (gpt-6.2-sol, medium; `data/codex_rereview_dose.txt`). Two leftovers, both taken: the
  docstring still named only Fisher (now says McNemar is primary); the cached rung 17c count was not checked against the
  raw runs (now part of validity; they agree, 75). 26 tests pass (exit 0).
- **Codex, review of `analyse_fine.py` before its results existed** (gpt-6.2-sol, medium, 2026-12-26;
  `data/codex_review_fine.txt`). It found the predictions judged as registered and the McNemar correct; two validity
  gaps, both fixed before the results were read: the cached rung 17c count is now checked against the raw runs, and
  only whole-number states within the horizon count as established (with the paired direction also required for the
  "fewer at 0.05" prediction). 27 tests pass (exit 0).
- **Codex, wording review of section 3g and the site sentence** (gpt-reserve, medium; `data/codex_review_fine_wording.txt`).
  Taken: "helping raises numbers" became an association; "responded more strongly" now says the measures differ;
  the reason given for the gap is marked untested and no longer names immigrant defectors; "the other changes are small"
  (here and in section 3f) became "not measured and may contribute"; p-values given to two figures. Its point on the
  populations of 96-97 and no deaths is answered by the dose and emerge analyses, which give them; its "incomplete
  sentence" was a cut in the extract sent for review.
- **Codex, review of the matched-swap design before the run** (gpt-6.2-sol, medium, 2026-12-26;
  `data/codex_review_match.txt`). Matching found correct (blocks, keys of survivors and newborns, ties, no new draws
  when off). Points taken before the run: the reading claimed too much (now hedged, with a band 11-37 left undecided);
  the trait map was not shown to be kept in the evolving runs (swap counters added, no draws, with a rule to draw no
  reading if the map was not kept); the comparison with the random swap is a paired two-sided McNemar; a test of the
  key routing (`test_swstat_counters_wiring`).
- **Codex, targeted re-review** (gpt-6.2-sol, medium; `data/codex_rereview_match.txt`). Taken before the run: the
  reading no longer says the other changes are excluded; the counter gate is pooled over runs on the same 20 seeds and
  invalid if the random swap's change is 0; the S1c identity check is in `analyse_match.py`. Not taken: a job-level
  test (the S1c identity check exercises the job path on 20 seeds). 32 tests pass (exit 0).
- **Codex, wording review of section 3h and the site sentence** (gpt-reserve, medium;
  `data/codex_review_match_wording.txt`). Numbers confirmed. Taken: "the main factor" became "an important part of the
  explanation, not isolated as the only one"; "went with ... not with moving individuals" became an association
  ("moving individuals while largely keeping that map did not produce it"); the site sentence now says the newborn
  traded cells with the most similar individual and the gene map changed very little; the probe gradients are given
  with their SE spelled out.
- **Codex, review of the set "pre" design before the run** (gpt-6.3-astra, medium, 2026-12-28;
  `data/codex_review_pre_design.txt`). Taken before the run: P1 and P0.25 made co-primary; the reading says "how births
  are charged" and that births lost to helping are not separated; realised copy rates reported instead of claimed
  matched; independent probe seeds, SE of the difference from both SEs, finite SEs checked; the probe gate checks
  coverage and duplicates; the signal test captures carried energy before the state is run. Targeted re-review
  (`data/codex_rereview_pre_design.txt`): the rate wording and exact expected seeds fixed. 51 tests pass (exit 0).
- **Codex, results review of set "pre"** (gpt-6.3-astra, medium, 2026-12-28; `data/codex_review_pre_results.txt`).
  Reading and prediction scoring confirmed. Taken: "most of route b" dropped (the 63% fewer at P1 is an effect size, not
  the share carried by births); the rate bracket stated as description, not excluding a rate effect that is not
  monotonic; P1's probe gradient with standing intact (about zero) added; the registration's 0.05 for E1's whole-run
  copy rate corrected (0.13); ranking and saturation of the copy probability added to what is not settled.
- **Codex, wording review of set "pre"** (gpt-reserve, medium, 2026-12-28; `data/codex_review_pre_wording.txt`), of the
  entry-check caution, the site sentence, the ladder README sentence and the note's goal line. Numbers confirmed.
  Taken: "a small cost often turned a birth into kept energy" became "could", with the 62% credited share named as a
  correlation; "same copy probability" became nominal, with realised rates changed; "substantial sensitivity to how
  births are charged" became sensitivity to the copy signal and the copy rate that changed with it, parts not
  identified; the goal line no longer says route b "looks in large part like" rewarding the cost.
- **Codex, review of the set "rate" design before the run** (gpt-6.3-astra, medium, 2026-12-28;
  `data/codex_review_rate_design.txt`). Taken before the run: a bug if a chosen p equalled a calibration p (arms of the
  same name mixed); readings per pair instead of a low-pair-only reading (the "at most 10" bar was redundant against 0);
  the design described as a comparison at similar aggregate rates, not a clean separation; targets from the test seeds'
  own history stated; interpolated, extrapolated or clipped p and the relative rate differences reported; predictions 2
  and 3 scored as written, with eligibility reported. Targeted re-review (`data/codex_rereview_rate_design.txt`): a
  significant reversal got its own reading; stricter checks of the stored comparators and the calibration record;
  "clipped" judged on the unrounded p. 56 tests pass (exit 0).
- **Codex, results review of set "rate"** (gpt-6.3-astra, medium, 2026-12-28; `data/codex_review_rate_results.txt`).
  Reading and prediction scoring confirmed. Taken: the low-rate pair "cannot distinguish" a rate-only explanation
  (instead of "consistent with the rate alone"); "rose as p increased"; "similar aggregate rates"; who copies whom
  added to what is not matched; the p-values called a follow-up diagnostic; the secondary comparison of p 0.57 against
  p 0.25 added.
- **Codex, wording review of set "rate"** (gpt-reserve, medium, 2026-12-28; `data/codex_review_rate_wording.txt`), of
  the site sentence, the ladder README sentence and the note's goal line. Numbers confirmed. Taken: the rise with the
  copy rate stated as a pattern in these runs, not an isolated effect; "consistent with a difference between the copy
  signals at the higher rate, not isolated"; the goal line no longer says route b "needs" both or that "much of" it went
  with the birth-counting signal.
