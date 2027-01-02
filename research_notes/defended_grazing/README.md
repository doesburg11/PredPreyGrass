# Does chasing an over-grazer off the grass pay the one who does it? (2027-01-02)

**A measurement in an existing world (`check.py`); nobody chases by itself and nothing evolves.** Asked for by the user on 2027-01-02 as the paper part of "defended grazing", an exception to the stop on new cooperation lines. Building anything
needs a new decision.

## Conclusion: chasing pays, but mostly because it removes a neighbour, not because it removes an over-grazer

- **The two conditions fixed beforehand are met, the second narrowly.** (1) Putting an over-grazer away once gave its nearest neighbour about 1.0 more births, against an estimated cost of 0.06 to 0.27. (2) That was worth more than putting away a
  restrained neighbour for the mild over-grazer (+0.19, interval 0.03 to 0.35); for the strong one this just missed (+0.15, 0.00 to 0.30). One of the two was enough under the rule.
- **But putting away a restrained neighbour gave 0.8 too.** Only about a sixth to a fifth of the gain was extra for over-grazers. This suggests that a gatherer that chases everybody would gain nearly as much, and perhaps an over-grazer that
  chases as well; neither was tested.
- **Being put away was not shown to cost the over-grazer births.** The mild one had more births elsewhere; for the strong one a small loss is not excluded. So here a chase moves the problem to other grass.
- **That chasing favours restraint is therefore not shown.** It would need over-grazers to be chased more often than others and to lose by it. Nothing evolved here, so this was not tested.

## What was measured

The layout of [`restrained_grazing_map`](../../predpreygrass/evolutionary/continuous_space/restrained_grazing_map/README.md) in which restraint was kept (8 patches per cluster, spacing 270, children near the parent). In a settled
population that stops grazing at 0.55, one gatherer becomes the intruder. It stays, or is put 270 away once (and may walk back), or is taken out for good. 100 populations, 1,600 trials, births counted over 10,000 steps, 138 gatherers, about 9 cluster-mates.
Brackets: 95% intervals over populations.

| Intruder stops grazing at | Nearest neighbour, intruder put away once | Nearest neighbour, intruder gone for good | Each other cluster-mate, put away once | Extra over a restrained neighbour, put away once | The same, gone for good |
| --- | --- | --- | --- | --- | --- |
| 0.55 (restrained, as the rest) | +0.81 (0.66 to 0.97) | +0.86 (0.72 to 1.01) | +0.06 (0.02 to 0.09) | – | – |
| 0.45 (mild over-grazer) | +1.00 (0.87 to 1.14) | +1.08 (0.96 to 1.22) | +0.28 (0.24 to 0.33) | +0.19 (0.03 to 0.35) | +0.23 (0.14 to 0.31) |
| 0.2 (strong over-grazer) | +0.96 (0.82 to 1.10) | +1.06 (0.93 to 1.20) | +0.25 (0.21 to 0.30) | +0.15 (0.00 to 0.30) | +0.20 (0.10 to 0.30) |

- **Size:** with the intruder staying, the nearest neighbour had 0.8 to 1.1 births left, so the gain about doubles them.
- **Few were back after one push:** 2,000 steps later, in a sample of 400 trials, 4% of the over-grazers put away (or their young) were back in the cluster, against 42 to 44% still there if left alone.
- **The others profit too.** Each other cluster-mate gains about 0.25 to 0.28 for nothing, together about 2 births. That is a reason to leave chasing to others. Still, the nearest neighbour gains most, so in this
  measurement guarding pays the guard: it is not itself a sacrifice.
- **Births of the intruder, put away minus staying:** +0.09 (−0.08 to +0.26) at 0.55, +0.21 (+0.06 to +0.35) at 0.45, +0.06 (−0.06 to +0.17) at 0.2.
- **Distance:** for a restrained intruder the nearest neighbour gained 0.75 (closer than 1), 0.97 (1 to 12), 0.78 (12 to 31) and 0.80 (beyond 33). Few (2%) were at the distance of a just-born child. Whether neighbours are relatives was not recorded.
- **Cost of a chase** is a rough estimate, not an upper limit: walking 60 or 270 there and back (20 or 90 steps) plus food missed. Left out: fights, injuries, chases that fail, finding out who over-grazes.
- **Review** (Codex, gpt-6.2-sol): design right. Taken over: condition 2 has to be judged on putting away once, not on removal for good (hence "narrowly"), and several statements were too strong.
- 2% of the nearest neighbours were still alive at the end, so their later births are missing.

## What others found

| Source | Finding | Read |
| --- | --- | --- |
| Zandee, Waring & Ringsmuth, *Cultural multilevel selection of institutions for sustainable social metabolism*, [preprint of November 2026](https://arxiv.org/abs/2611.38332) | Very close to this idea: agents on local, regrowing patches defend borders, watch how others harvest and shut out over-harvesters. Restraint won where the resource was local; with one shared resource it collapsed. Defending **as a group** became dominant when groups began as clusters of like agents; attacking **everybody** died out. The authors ascribe this to selection between groups | model, results, discussion |
| Brede & Boschetti, *Commons and anticommons in a simple renewable resource harvest model* ([manuscript of 2007](https://per.marine.csiro.au/staff/fabio.boschetti/papers/Anticommons.pdf)) | Blocking others' harvest, at a cost, can pay the blocker and let the resource recover, but only if it is cheap enough and enough others block. With too much blocking nobody harvests | parts on costs and outcomes |
| Waser 1981, *Sociality or territorial defense? The influence of resource renewal* ([page](https://link.springer.com/article/10.1007/BF00299835)) | The benefit of shutting others out depends on how fast food is taken and how it renews | search summary only |

The preprint starts from groups of like agents, not from rare, so it does not answer whether defence can start rare.

## What it means

- **The rule fixed beforehand says: a small evolving trial may follow.** It did not foresee that the chased intruder loses nothing and that chasing anybody pays nearly as well. Those two lower the chance that restraint, rather than plain
  territoriality, would win.
- **Chance, new:** a small trial shows restraint kept better with defence than without ~20% (was ~25%); if so, level 1 (restraint that starts rare spreads, and lasts while over-grazers keep arising) ~15% (was ~20%); about 3% overall.
- **If it is ever built:** chasing must evolve separately from restraint, over-grazers must be able to chase too, and there must be a control in which chasers cannot tell who over-grazes.
- **For food stores:** the same question returns there. Keeping others off one's own store can pay the guard directly; whether it favours those who cooperate is a separate question.

```bash
PYTHONPATH=. .conda/bin/python research_notes/defended_grazing/check.py --read research_notes/defended_grazing/trials.json.gz   # seconds
PYTHONPATH=. .conda/bin/python research_notes/defended_grazing/check.py --out <file.json.gz>                                    # 13 minutes on 24 cores
```
