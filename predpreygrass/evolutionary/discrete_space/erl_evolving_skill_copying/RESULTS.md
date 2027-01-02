# Results: does an inherited willingness to copy spread among predators?

## 2027-01-02: passed at both learning speeds

A gene that makes young predators copy what their parent does now, learning included, spread from 10% of the predators, also at the world's own learning speed.
Registration: [PREREG.md](PREREG.md) (commit 59c7fc21, before the run). Run 11:07 to 12:13, 66 minutes on 30 cores, 300 populations in 25 worlds
(`python -m predpreygrass.evolutionary.discrete_space.erl_evolving_skill_copying.run`, systemd unit `evolving-skill-copying`, ended with success).

**No cooperation was tested, so this is no level.**

Mean share of willing predators after 5,000 steps (about 20 generations), from 9.9% at the start:

| | Learned: copy the parent as it is now | Neutral: the gene does nothing | Swapped: all learn from others' rewards |
| --- | --- | --- | --- |
| Fast learning (25 populations per arm) | **82%** | 10% | 0% |
| Own speed (75 per arm) | **39%** | 11% | 9% |

Registered comparisons, in percentage points (95% bootstrap interval over the 25 worlds, added afterwards):

| | Bar | Learned minus Neutral | Learned minus Swapped |
| --- | --- | --- | --- |
| Fast | 50 | **72** (58-84), more in 22 worlds, less in 1, p = 0.00002 | **82** (68-93), 22 and 0, p = 0.00002 |
| Own speed | 15 | **29** (18-38), 23 and 2, p = 0.00002 | **31** (19-42), 21 and 3, p = 0.0002 |

- Collapsed populations (bar: at most a fifth in Learned): none in Learned or Neutral at either speed. In Swapped the predators died out in 10 of 25 with fast learning and 2 of 75
  at the own speed.
- The verdict was recomputed from the raw values with separate code: the same.

**Outside the verdict**
- **Chance is still strong at the own speed.** The gene was lost in 28 of 75 Learned populations (48 of 75 in Neutral), and had passed one half in 34 (7 in Neutral). It was everywhere in 2. It was still rising on
  average at the end (34% at step 4,000, 39% at 5,000).
- With fast learning it was lost in 3 of 25, and was everywhere in 11.
- **Behaviour got better, genes did not.** In the Learned populations the predators chased prey more strongly than in Neutral (fast: in 23 of 25 worlds; own: 21 of 25), while the
  hunting rule in their *genes* was weaker (fast: weaker in 22 of 25 worlds, p = 0.0001; own: 17 of 25, small, p = 0.01). This is consistent with copied skill taking over from the
  genes, so that selection on them weakens. Looked at afterwards, not registered.
- **Fewer predators with fast learning.** From step 3,000 on, Learned populations were 23% smaller than Neutral ones (smaller in 24 of 25 worlds, p = 0.00005); at the own speed there was no difference
  (+1%, p = 0.8). One plausible explanation is that better hunters keep their prey scarcer. So what spreads is not shown to be good for the population. Looked at afterwards, not registered.

**Forecast against outcome**

| | Forecast | Outcome |
| --- | --- | --- |
| INVALID | 3% | no |
| Fast learning passes | 96% | yes |
| Own speed passes too | 88% | yes |

The pilots, in other worlds, had shown nearly the same (90% and 42% in Learned). The 45% given in the proposal, before any pilot, was too low: it was based on how little one round of copying
gives, and did not count that the advantage grows with every generation.

Partial results were looked at twice during the run (11:43 and 11:53), for status reports. Nothing was changed.

**What it does not show**
- That copying *others than the parent* spreads. Copying the parent comes close to inheriting what was learned.
- That the gene spreads from a single mutant, or stays when unwilling predators keep arising.
- That it would spread if copying had a cost. Here it has only errors, as large as mutations.
- That it would spread among predators born skilled, as they normally are here. These were born with a tenth of the hunting rule.
- That Swapped failed *because* bad habits were copied: all predators learn badly in it, also the unwilling.
- Anything about cooperation.

**Decision.** The registered question is answered. **Line closed by the user on 2027-01-02**, together with `erl_skill_copying`: more runs on hunting skill would refine
the result on culture without bringing cooperation closer. Reopening needs the user's approval.

**Raw data:** `data/result.json` (every population, every 250 steps). Pilots: `runs/` (not in git).
