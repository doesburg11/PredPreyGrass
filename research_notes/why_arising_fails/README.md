# Why arising fails: selection on weak helping in the grid worlds (2026-12-26)

**Status: a short probe of four existing grid worlds, plus one intervention in rung 17c's world. No model was changed and
no level was tested.** Asked for by the user on 2026-12-26 (next step 2 after rung 20a). New cooperation lines stay on
hold (PredPreyGrass `CLAUDE.md` section 6). Code and data: EvolvedCooperation
`ecological_models/nowak_mechanisms/indirect_reciprocity/ladder/diag_why_arising_fails` (`probe.py`, `data/probe.json`,
`data/probe_dispersal.json`, `tests/`). Follows [`../large_gain_aimed_help/README.md`](../large_gain_aimed_help/README.md)
section 10 and [`../base_rules_vs_entry_checks/README.md`](../base_rules_vs_entry_checks/README.md).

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
- **A hypothesis, not a result:** in this grid, relatives may carry the first steps of arising, and standing may matter
  only as helping becomes common.
  - It fits rung 17c: weak help was favoured with standing shuffled too, while the registered shuffled control never
    passed a mean of 0.5 (highest window mean 0.49).
  - The probe tested neither part. It did not follow helping from none, and it did not look above a gene of 0.2.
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
- **For PredPreyGrass** (paper, not measured):
  - Newborns are placed beside the parent (discrete world) or 2 radii away (continuous world), so neighbours may be
    closely related.
  - But food is spread (grass everywhere, prey met by moving). In the grid, spread food went with less skew and less
    related neighbours.
  - How related a PredPreyGrass predator's neighbours are, and how skewed its births are, has not been measured.

## 5. What this does not show

- **Not a rare-invader test.** Every individual got a weak gene, and helping was not followed from none.
- **Only weak help,** at most 0.2 and strict, over 400 states. Where standing starts to matter as helping grows is not
  measured.
- **grad compares by sign** across the two groups of worlds (fixing and not fixing by state 400), not by size.
- **r is identity by founder lineage** with mutation off, which is higher than relatedness in evolving runs.
- **One intervention, in one world.**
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
