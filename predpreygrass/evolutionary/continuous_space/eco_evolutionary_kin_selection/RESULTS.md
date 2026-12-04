# eco_evolutionary_kin_selection: results

## Closed 2026-12-03: stop at rung 0 (and rung 1)

Both pre-registered gates ([DESIGN.md](DESIGN.md)) say stop, so the ladder
ends here. No rung 2 is built, and rung 3's birth-placement switch is not used
to rescue it.

- **Rung 0:** relatives do stay somewhat closer than average, but the L arm's
  excess r near − r all is 0.058 (95% interval 0.049 to 0.067), below the 0.1
  the gate needs.
- **Rung 1:** the catch recipients' excess r has a lower bound of 0.054, so
  helping would need b / c ≈ 23 (with the margin) to pay. That is a food source,
  not a transfer (F1), and it would create about ten times a median catch (F2).

Hedged reading: in this world, families keep some spatial structure, but the
genetic excess near a hunter is small. Hamilton's rule would then only favour
helping at benefit-to-cost ratios the world cannot carry. The open question
from `eco_evolutionary_ir_sharing` (shared descent vs like types clustering)
cannot be tested here.

## Runs

- The final checkpoints of the stag hunt's section 3 runs, `main3_L1-6` and
  `main3_B1-6`, 50 episodes each (seeds 0-49), played as its `evaluate.py`
  plays them (`launchers/run_gate.sh`, at commit f284da0).
- Pooled per arm: 300 episodes each. L: 294 coexisting, 6 only deer. B: 299
  coexisting, 1 only deer.
- Run on the user's workstation, 2026-12-03, 600 episodes in 28 minutes.
- Outputs: [results/rung0/](results/rung0/) (`arm_L` and `arm_B` hold the
  pooled summary.json, gate.json and rung1.json; `main3_*` hold each run's
  gate.json). The records themselves (records.jsonl) are not committed.

## Rung 0 gate

Neutral gene; near means < 128 units apart, far ≥ 400; 95% bootstrap intervals
over episodes (2000 resamples, seed 0).

| arm | r near | r far | r all | excess near − all | near − far | b / c needed | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **L** (decides) | −0.058 | −0.129 | −0.116 | **0.058** (0.049 to 0.067) | 0.072 (0.060 to 0.083) | 17.2 | **stop** |
| B | −0.053 | −0.116 | −0.107 | 0.054 (0.045 to 0.064) | 0.063 (0.050 to 0.075) | 18.4 | stop |

Pairs, L: 59,739 near, 243,889 far, 1,102,959 in all. B: 77,695 near,
289,077 far, 1,311,118 in all.

The raw r values are negative because r is measured against the population of
each snapshot: the all-pairs mean is exactly −1 / (n − 1), about −0.11 for the
roughly ten hunters alive. That is why the gate uses the excess.

### Each run

Excess r near − r all (95% interval). No single run comes near 0.1.

| run | L | B |
| --- | --- | --- |
| 1 | 0.044 (0.029 to 0.060) | 0.058 (0.041 to 0.075) |
| 2 | 0.062 (0.039 to 0.088) | 0.054 (0.023 to 0.088) |
| 3 | 0.063 (0.037 to 0.090) | 0.049 (0.026 to 0.071) |
| 4 | 0.062 (0.033 to 0.093) | 0.053 (0.030 to 0.076) |
| 5 | 0.055 (0.032 to 0.078) | 0.052 (0.030 to 0.075) |
| 6 | 0.072 (0.043 to 0.102) | 0.056 (0.035 to 0.077) |

### By distance (L)

| distance | pairs | parent-child share | pedigree d ≤ 4 share | r neutral |
| --- | --- | --- | --- | --- |
| 0-64 | 16,256 | 0.246 | 0.427 | −0.005 |
| 64-128 | 43,483 | 0.168 | 0.363 | −0.077 |
| 128-200 | 120,541 | 0.134 | 0.340 | −0.101 |
| 200-400 | 678,790 | 0.117 | 0.327 | −0.119 |
| ≥ 400 | 243,889 | 0.108 | 0.320 | −0.129 |

Relatedness falls with distance in both pedigree and gene: a pair within 64
units is a parent and child about a quarter of the time, against about a tenth
far apart. B shows the same pattern (parent-child 0.228 within 64 units, 0.103
far).

### Near pairs by time in the episode (L)

| physics step | pairs | parent-child share | r neutral |
| --- | --- | --- | --- |
| 0-1000 | 2,852 | 0.041 | −0.180 |
| 1000-2000 | 2,472 | 0.242 | −0.062 |
| 2000-4000 | 13,152 | 0.231 | −0.038 |
| ≥ 4000 | 41,263 | 0.183 | −0.055 |

Founders are scattered at random at each reset, so structure only builds up
with births during the episode. After the first thousand steps it levels off
rather than growing.

### Catch recipients (L)

The recipient a helping act would pick (the nearest other hunter within 128
units at a catch): 69,310 events; parent-child share 0.205, pedigree d ≤ 4
share 0.389. Co-catchers are slightly closer kin (parent-child 0.228) than
bystanders (0.197).

## Rung 1 screen

| | L (decides) | B |
| --- | --- | --- |
| catch-recipient excess r | 0.066 (0.054 to 0.077) | 0.059 (0.048 to 0.071) |
| r_low | 0.054 | 0.048 |
| k* = 1 / r_low | 18.5 | 21.0 |
| k_run = 1.25 k* | 23.1 | 26.3 |
| catch events / with a recipient | 191,988 / 69,310 | 204,410 / 84,662 |
| recipient share | 0.361 | 0.414 |
| median catcher gain | 1.13 | 1.13 |
| energy created per act, (k_run − 1) c | 11.0 | 12.7 |
| headroom share (room for k_run c) | 1.00 | 0.98 |
| share of gains cut by the cap | 0 | 0 |

| check | L | B |
| --- | --- | --- |
| F0, the act happens (recipient share ≥ 0.25) | pass | pass |
| F1, a transfer, not a food source (k_run ≤ 5) | **fail** | fail |
| F2, the ecology is kept ((k_run − 1) c ≤ median gain) | **fail** | fail |
| F3, the benefit is not capped (headroom ≥ 0.75) | pass | pass |
| verdict | **stop** | stop |

Rung 1 counts only if rung 0 said go, so it is reported for completeness. It
gives the same answer independently: passing F1 and F2 would have needed
r_low of at least 0.25 to 0.35 (DESIGN.md), about five times what was
measured.

## What this does and does not show

- **Shows:** with the section 3 learned hunters, the birth rule (newborns 32
  units from the parent) leaves measurable family clustering. It is far too
  weak for the helping act rung 2 would test to pay.
- **Likely reason, not tested:** populations are about ten hunters drawn from
  a few families, so even distant pairs are often kin (pedigree d ≤ 4 share
  0.32 at ≥ 400 units). Near kin are then only a little more related than the
  population they are measured against. Small catches (median gain 1.1
  energy) leave no room for a large b.
- **Does not show:** that kin selection cannot work in continuous space in
  general. A larger population, a lower mutation rate or founders placed with
  their families would all change the numbers. Those are different worlds,
  and per the pre-registration they are not tried here to rescue the gate.
- **Limits:** evaluation founders come from a pooled gene pool, so pedigree
  only covers births within the episode; the neutral gene carries older
  descent. One snapshot interval (80 steps) and fixed radii (128, 400), as
  pre-registered.

## Follow-up A (2026-12-03): a family label would make helping pay: pass

Pre-registered in [DESIGN.md](DESIGN.md) ("Follow-up A") before any number
was computed. Same records as rung 0, no new simulation. The act: at a catch,
the catcher helps a **family member anywhere** (pedigree distance d ≤ 4 within
the episode, drawn uniformly), not the nearest hunter. Run on the user's
workstation with `follow_a.py` from commit c00839f; outputs in
[results/follow_a/](results/follow_a/).

| | L (decides) | B |
| --- | --- | --- |
| catch events with a family member alive | 77% (148,660 of 191,988) | 79% (161,525 of 204,410) |
| family members per such catch (mean) | 3.5 | 3.3 |
| **r_family** (d ≤ 4), 95% interval | **0.75 (0.72 to 0.79)** | 0.83 (0.80 to 0.86) |
| r, parent and child (d = 1) | 0.81 (0.78 to 0.84) | 0.86 (0.84 to 0.89) |
| r, d = 2 (siblings, grandparent) | 0.56 (0.52 to 0.60) | 0.65 (0.62 to 0.69) |
| k* = 1 / r_low | 1.40 | 1.25 |
| k_run = 1.25 k* | 1.75 | 1.57 |
| median catcher gain | 1.01 | 1.08 |
| energy created per act, (k_run − 1) c | 0.37 | 0.28 |

| check | L | B |
| --- | --- | --- |
| F0, the act happens (≥ 25% of catches) | pass | pass |
| F1, a transfer, not a food source (k_run ≤ 5) | pass | pass |
| F2, the ecology is kept (created ≤ median gain) | pass | pass |
| verdict | **pass** | pass |

Hedged reading: in this world, family members are highly related (r about
0.75 against the population of hunters alive), although hunters near each
other are not (rung 0: excess about 0.06). The difference is that families
spread out: most of a hunter's relatives are not its neighbours. Helping
aimed at family would pay at b / c ≈ 1.75, a small benefit that creates about
a third of a median catch. So, by Hamilton's rule with linear fitness, a
family label could make helping pay in continuous space where nearness could
not.

Limits:

- **A screen, not evolution.** It says helping *could* pay, not that it
  evolves. Rung 2-style runs (a helping gene with family labels, and a
  global-recipient control) are needed for that.
- **Relative r is high partly by construction.** r is measured against the
  roughly ten hunters alive, which come from a few families, and inheritance
  mutates genes only slightly. So parent-child r (0.81) is above the textbook
  0.5. That is the right r for Hamilton's rule in this population, but it is
  specific to it.
- **Families are within-episode only.** Founders have no recorded parents, so
  older kinship is missed (`any` ≈ `d ≤ 4`: families are shallow).
- **Recognition is idealised:** the label finds family anywhere, as in the
  grid's kin tag arm.
- Rung 1's F3 (room for the benefit) was not checkable; the cap almost never
  bit in rung 1.
- The median gain here is over all catch events (1.01), as pre-registered;
  rung 1 used catches with a recipient (1.13).

## Follow-up B (2026-12-03): helping family does not evolve here: not supported

Pre-registered in [DESIGN.md](DESIGN.md) ("Follow-up B") before any code was
written. A heritable helping gene h (start 0.5) on the frozen `main3_L1-6`
policies, 200 consecutive episodes per run; at each catch the catcher helps
with probability h, giving c = 0.5 for b = 1.75 c. Three arms per checkpoint:
**family** (recipient: a hunter with pedigree d ≤ 4, anywhere), **global**
(any other hunter) and **neutral** (h never acts). Run on the user's
workstation with `follow_b.py` from commit e1f5527 (18 runs, about 1.5 hours);
outputs in [results/follow_b/](results/follow_b/). The per-run records (about
850 kB) stay on the workstation under `runs/follow_b/`.

h_late is the mean over episodes 151-200 of the end-of-episode mean of h:

| checkpoint | family | global | neutral | family recipients' r | max generation |
| --- | --- | --- | --- | --- | --- |
| main3_L1 | 0.077 | 0.044 | 0.605 | 0.38 | 687 |
| main3_L2 | 0.062 | 0.067 | 0.907 | 0.18 | 645 |
| main3_L3 | 0.069 | 0.043 | 0.909 | 0.27 | 650 |
| main3_L4 | 0.071 | 0.046 | 0.207 | 0.24 | 683 |
| main3_L5 | **0.855** | 0.063 | 0.844 | 0.18 | 618 |
| main3_L6 | 0.058 | 0.073 | 0.085 | 0.22 | 496 |

| gate check | needed | result |
| --- | --- | --- |
| family > neutral | ≥ 5 of 6 | 1 of 6 |
| global < neutral | ≥ 5 of 6 | 6 of 6 |
| mean family − global | ≥ 0.1 | 0.14 (driven by L5 alone) |
| family ≤ neutral (the "not supported" rule) | ≥ 3 of 6 | 5 of 6 |
| verdict | | **not supported** |

Hunters survived in nearly every late episode (45-50 of 50 per run), so no
run was missing.

Hedged reading: helping was selected against in **both** helping arms. It
fell to about 0.05-0.08 when help went to anyone, as expected, and also when
it went to family, in 5 of 6 checkpoints. The neutral arm shows strong drift
(h_late from 0.09 to 0.91), so "family ≤ neutral" partly reflects where drift
happened to take the neutral gene; but family and global ended at the same
low level, which drift alone does not explain. The one family run that stayed
high (L5) matched its neutral run, and its h swung widely along the way
(about 0.05 at episode 50, 0.92 at episode 150): drift, not selection.

The likely reason, from the readout but not separately tested: the
recipients' r was much lower than Follow-up A's. Recipients of family help
were related r 0.18-0.38 (at b / c = 1.75, Hamilton's rule needs r above
0.57), against Follow-up A's 0.75. In the first episodes it was higher (L1:
0.65 over episodes 1-10), then fell. A plausible cause is that families now
span episodes: founders are copies of the previous survivors and their link
counts 0 births, so after a few episodes most hunters alive are within
d ≤ 4 of each other, and a family label no longer singles out the closer
relatives. Follow-up A measured families within single episodes, so it could
not see this.

Limits:

- **Frozen policies**, trained without helping; hunters cannot learn to seek
  family. This tests genetic evolution only.
- **The family label's reach (d ≤ 4) was fixed from Follow-up A**, where
  families were within one episode. A tighter label (d ≤ 1 or 2), which
  would keep r high across episodes, was not tested.
- **One run per checkpoint and arm** with small populations (about ten to
  twenty hunters); drift is large.
- The cause above (families merging across episodes) is an interpretation of
  the recipient r trend, not a measured result.

## Follow-up C (2026-12-03): a parent-and-child label keeps r high enough: go to follow-up D

Pre-registered in [DESIGN.md](DESIGN.md) ("Follow-up C") before any code was
written. A screen on Follow-up B's neutral world (frozen `main3_L1-6`
policies, 200 consecutive episodes, nothing acts): at each catch, the excess
r between the catcher and the hunters each label counts as family. Window:
episodes 151-200, pooled over the six checkpoints (183,327 catcher events;
bootstrap over 300 episodes). Run on the user's workstation with
`follow_c.py` from commit ea5ae7b (6 runs, about 2 hours); outputs in
[results/follow_c/](results/follow_c/). The per-run records (about 2.9 MB)
stay on the workstation under `runs/follow_c/`.

| label | r (95% interval) | k_run | catches with family | members per catch | share of others that are family | created per act | F0 | F1 | F2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **d ≤ 1** | **0.58 (0.55 to 0.61)** | **2.27** | 83% | 1.5 | 20% | 0.63 | pass | pass | pass |
| d ≤ 2 | 0.47 (0.44 to 0.50) | 2.86 | 92% | 2.7 | 36% | 0.93 | pass | pass | pass |
| d ≤ 3 | 0.39 (0.35 to 0.42) | 3.53 | 95% | 3.8 | 49% | 1.26 | pass | pass | fail |
| d ≤ 4 (B's label) | 0.32 (0.29 to 0.35) | 4.37 | 96% | 4.7 | 60% | 1.69 | pass | pass | fail |
| episode d ≤ 4 (A's label) | 0.45 (0.41 to 0.49) | 3.03 | 77% | 3.5 | 42% | 1.01 | pass | pass | pass |

Median catcher gain in the window: 1.02 (F2's limit on the energy created).

**Verdict: go to follow-up D with d ≤ 1, k = 2.27** (the passing label with
the smallest k_run). Three labels pass; d ≤ 1 needs the smallest benefit.

r over episodes (d ≤ 1 and d ≤ 4, each checkpoint):

| checkpoint | d ≤ 1: 1-10 | 11-50 | 51-150 | 151-200 | d ≤ 4: 1-10 | 11-50 | 51-150 | 151-200 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| main3_L1 | 0.72 | 0.58 | 0.62 | 0.66 | 0.55 | 0.34 | 0.38 | 0.47 |
| main3_L2 | 0.73 | 0.59 | 0.58 | 0.53 | 0.37 | 0.37 | 0.28 | 0.20 |
| main3_L3 | 0.69 | 0.52 | 0.59 | 0.46 | 0.50 | 0.21 | 0.32 | 0.21 |
| main3_L4 | 0.53 | 0.57 | 0.56 | 0.55 | 0.28 | 0.31 | 0.32 | 0.29 |
| main3_L5 | 0.87 | 0.72 | 0.58 | 0.70 | 0.77 | 0.48 | 0.30 | 0.44 |
| main3_L6 | 0.58 | 0.61 | 0.56 | 0.52 | 0.34 | 0.37 | 0.27 | 0.23 |

Hedged reading: the screen agrees with Follow-up B and explains it. B's label
(lifetime d ≤ 4) counts 60% of the other hunters as family late in a run, and
their r (0.32) is too low for helping at B's b / c = 1.75; B measured 0.18 to
0.38 for its actual recipients. A narrower label keeps r higher: parent and
child (d ≤ 1) stay at r about 0.58 across all 200 episodes, with a family
member alive at 83% of catches. Restarting families each episode (A's label)
also helps (0.45), but less. So Hamilton's rule says helping parents and
children should pay at b / c ≈ 2.3, creating about 0.6 energy per act, about
two thirds of a median catch.

Limits:

- **A screen in the world without helping.** Follow-up D tests whether the
  gene actually spreads with this label.
- **d ≤ 1 includes co-copies.** Founders copied from the same survivor are at
  d = 0 from each other, as B counted; part of d ≤ 1's family is these
  clones, which raises r.
- **The margin is thin for F2:** d ≤ 1 creates 0.63 per act against a median
  catch of 1.02, so helping adds a noticeable food source.
- **r is relative to the ten to twenty hunters alive**, as in A and B.
- The r trend is not monotone (L1 and L5 recover late), so "families merge
  across episodes" describes the broad labels' level, not a steady decline.

## Follow-up D (2026-12-04): helping parents and children: the gate says not supported

Pre-registered in [DESIGN.md](DESIGN.md) ("Follow-up D") before any code was
written: Follow-up B with Follow-up C's label (lifetime d ≤ 1) and k = 2.27,
nothing else changed. Run on the user's workstation with `follow_d.py` from
commit e2091e6 (18 runs, about 2.3 hours, sharing the machine with another
job); outputs in [results/follow_d/](results/follow_d/). The per-run records
stay on the workstation under `runs/follow_d/`.

| checkpoint | family | global | neutral | family recipients' r | family helps per catcher event |
| --- | --- | --- | --- | --- | --- |
| main3_L1 | **0.778** | 0.060 | 0.605 | 0.32 | 0.57 |
| main3_L2 | 0.887 | 0.060 | 0.907 | 0.27 | 0.75 |
| main3_L3 | 0.511 | 0.048 | 0.909 | 0.31 | 0.55 |
| main3_L4 | **0.548** | 0.057 | 0.207 | 0.25 | 0.61 |
| main3_L5 | 0.805 | 0.041 | 0.844 | 0.26 | 0.64 |
| main3_L6 | **0.844** | 0.125 | 0.085 | 0.21 | 0.65 |

(h_late: the mean over episodes 151-200 of the end-of-episode mean of h;
bold where family > neutral.) Hunters survived in 45-50 of the 50 late
episodes in every run. The six neutral runs are identical, row for row, to
Follow-up B's, as expected.

| gate check | needed | result |
| --- | --- | --- |
| family > neutral | ≥ 5 of 6 | 3 of 6 |
| global < neutral | ≥ 5 of 6 | 5 of 6 |
| mean family − global | ≥ 0.1 | 0.66 |
| family ≤ neutral (the "not supported" rule) | ≥ 3 of 6 | 3 of 6 |
| verdict | | **not supported** |

**The pre-registered verdict is not supported**, by the narrowest margin the
rule allows, and it stands.

Reported, not gated (these comparisons were not the pre-registered test):

- **Family against global: family higher in 6 of 6**, by 0.39 to 0.83
  (mean 0.66). With global recipients helping fell to about 0.05 in every
  checkpoint, as in B; with parent-and-child recipients it stayed between
  0.51 and 0.89. In B, family and global ended at the same low level.
- **Family against its start (0.5): higher in 6 of 6**, though L3 (0.511)
  barely.
- **The three failures are against neutral runs that drifted high.** In L2,
  L3 and L5 the neutral gene, under no selection, ended at 0.84 to 0.91;
  family was at 0.51 to 0.89 there. The neutral arm is one drift path per
  checkpoint, so "family > neutral" partly tests where drift happened to go.
  This weakness of the gate is visible only after the fact; it is a reason
  to design the next test differently, not to change this verdict.

Hedged reading: with parent-and-child recipients, helping was clearly
favoured over helping anyone, unlike B; but it did not beat drift in at
least five of six checkpoints, which is what the gate asked. So helping
relatives can be kept up here by a family label, but this test could not
separate it from drift.

Other observations:

- **The recipients' r (0.21-0.32) was well below C's 0.58** for the same
  label. C measured the mean over all d ≤ 1 hunters in the world without
  helping; with helping on, who survives and breeds changes (family runs
  reached fewer generations, 408-559 against 537-712 in the global arm). By
  Hamilton's rule with this r, r b − c is negative (0.27 × 1.14 − 0.5);
  why helping still held up is not explained by this readout.
- Helping happened at 0.55-0.75 of catcher events in the family arm, close
  to h.

Limits: frozen policies (genetic evolution only); idealised recognition;
the label includes co-copies (clones); one run per checkpoint with ten to
twenty hunters, so drift is large; k = 2.27 makes helping partly a food
source (0.63 energy per act).

## Follow-up E (2026-12-04): helping parents and children beats drift: kin selection supported

Pre-registered in [DESIGN.md](DESIGN.md) ("Follow-up E") before any code was
written: Follow-up D's world (parent-and-child recipients, k = 2.27) with
**four replicate runs per checkpoint and arm**, help seeds 1-4 (D's seed 0
not reused), 72 runs. Run on the user's workstation with `follow_e.py` from
commit de9e88f (about 6.6 hours); outputs in
[results/follow_e/](results/follow_e/). The per-run records (about 7.5 MB)
stay on the workstation under `runs/follow_e/`.

H is the mean over the four replicates of h_late (the mean over episodes
151-200 of the end-of-episode mean of h). Every replicate had an h_late.

| checkpoint | H family | H global | H neutral | family replicates | neutral replicates |
| --- | --- | --- | --- | --- | --- |
| main3_L1 | **0.763** | 0.048 | 0.573 | 0.51, 0.71, 0.93, 0.91 | 0.69, 0.73, 0.61, 0.25 |
| main3_L2 | 0.781 | 0.055 | 0.811 | 0.90, 0.65, 0.78, 0.80 | 0.72, 0.85, 0.85, 0.83 |
| main3_L3 | **0.654** | 0.059 | 0.485 | 0.61, 0.32, 0.92, 0.78 | 0.30, 0.52, 0.28, 0.84 |
| main3_L4 | **0.604** | 0.054 | 0.287 | 0.33, 0.56, 0.86, 0.66 | 0.15, 0.25, 0.43, 0.33 |
| main3_L5 | **0.744** | 0.050 | 0.558 | 0.85, 0.57, 0.75, 0.81 | 0.64, 0.42, 0.66, 0.52 |
| main3_L6 | **0.641** | 0.056 | 0.491 | 0.09, 0.87, 0.81, 0.79 | 0.90, 0.82, 0.15, 0.10 |

(Bold: H family > H neutral. Global replicates were 0.04-0.09 in all 24
runs.)

| gate check | needed | result |
| --- | --- | --- |
| H family > H neutral | ≥ 5 of 6 | 5 of 6 (not L2) |
| H global < H neutral | ≥ 5 of 6 | 6 of 6 |
| mean H family − H neutral (all six) | ≥ 0.1 | 0.16 |
| H family ≤ H neutral (the "not supported" rule) | ≥ 3 of 6 | 1 of 6 |
| verdict | | **kin selection supported** |

Hedged reading: in this continuous world, with frozen policies and an
idealised family label, a helping gene aimed at parents and children was
kept up above drift (H family 0.60-0.78, against H neutral 0.29-0.81) while
the same gene aimed at anyone was driven down to about 0.05 in every run.
The energy the act creates is the same in both helping arms, so the
difference comes from who receives it. The margins are modest: L2 failed,
condition 3 cleared 0.1 by 0.06, and single replicates still spread widely
(family 0.09 to 0.93), so one run per checkpoint, as in D, was too few.

Readout on D's open question (all episodes, pooled; not gated):

| | family arm | global arm |
| --- | --- | --- |
| helps per catcher event | 0.56 | 0.07 |
| recipients: parent / child / co-copy / not family | 83% / 17% / 0.03% / 0 | 7% / 6% / 0 / 88% |
| recipient r: parent / child | 0.25 / 0.45 | 0.63 / 0.64 |
| mean family members alive at a catch | 1.66 | 1.22 |
| catches with no family member alive | 10% | 17% |
| max generation | 622 | 744 |

- **Most help goes to parents** (83%), and helped parents are related to the
  catcher only r 0.25 on the neutral gene, helped children 0.45. So the
  average recipient r is about 0.28, close to D's 0.21-0.32 and well below
  Follow-up C's 0.58 for the same label in the world without helping. In the
  global arm, the few parents and children it happened to help were related
  about 0.63, as C measured. Helping relatives seems to change which
  relatives there are: in the family arm, family members alive at a catch
  are more numerous (1.66 against 1.22) and, as parents, less similar on the
  neutral gene. Why is not settled by this readout.
- **Hamilton's rule with this r does not account for the result:**
  0.28 × 1.14 − 0.5 < 0, yet h was kept up. Possible reasons, none tested:
  the neutral gene's r understates relatedness at the h locus, which is
  selected and copied along the same lines; the value of energy is not
  linear (a unit helps a hungry parent breed more than it costs a fed
  catcher); or help to parents pays through the siblings they then produce.
- Co-copies were almost never helped, so the clone caveat of C and D is
  negligible here.

Limits:

- **Frozen policies**, trained without helping: genetic evolution only.
- **Recognition is idealised:** parents and children are found anywhere.
- **Replicates share checkpoints and episode seeds;** they are independent
  paths of h, not independent ecologies.
- **k = 2.27** makes helping partly a food source (0.63 energy per act); the
  global arm controls for this, but only at the same k.
- This supports kin selection *in this setup*; it is the first gate in the
  continuous ladder to pass on evolution rather than on a screen.

## Follow-up F (2026-12-04): helping pays in births, through siblings; not through relatedness on the helping gene

Pre-registered in [DESIGN.md](DESIGN.md) ("Follow-up F") before any code was
written: E's family arm (24 runs) rerun with a trace that draws no random
numbers. All 24 runs reproduced E's family runs row for row, so none was
void. Run on the user's workstation with `follow_f.py` from commit e191005
(about 2.1 hours); outputs in [results/follow_f/](results/follow_f/). The
per-run traces (about 45 MB) stay on the workstation under `runs/follow_f/`.

Episodes 151-200, pooled: 785,547 catcher events with a family member alive
(551,516 with a help, 234,031 where the draw against h said no). 95%
intervals from 2000 bootstrap resamples over run × episode units.

| measure | value (95% interval) |
| --- | --- |
| r on the helping gene h, over helps | 0.267 (0.253 to 0.282) |
| r on the neutral gene, same helps | 0.248 (0.234 to 0.262) |
| births by the catcher within 1000 steps, help − no help (Δ_catcher) | **+0.046** (0.006 to 0.084) |
| births by its family pool (Δ_family) | **+0.288** (0.202 to 0.378) |
| of which by its parent line, the catcher's siblings (Δ_siblings) | +0.274 (0.186 to 0.364) |
| birth balance r Δ_family + Δ_catcher | **+0.118** (0.078 to 0.155) |
| sibling balance r Δ_siblings + Δ_catcher | +0.114 (0.075 to 0.152) |
| helps with the recipient within k c below the birth threshold | 14.5% |
| helps whose cost left the catcher just below the threshold after its meal | 1.3% |

| explanation | criterion | result |
| --- | --- | --- |
| (1) relatedness on h | lower bound ≥ 1 / k = 0.44 | **no** (0.253) |
| (2)+(3) the help's effect on births | birth balance interval above 0 | **yes** |
| (3) siblings as the main channel | r Δ_siblings > −Δ_catcher | **yes** |

Hedged reading: relatives share the helping gene no more than the neutral
gene (0.27 against 0.25), so explanation (1) is out. What makes helping pay
is that the 0.5 energy it costs **does not cost the catcher births**: the
help comes just before the catcher's meal, and the cost left it just short
of the birth threshold in only 1.3% of helps. The 1.14 energy the recipient
gains does make births: a helped hunter's family, almost all of it the
catcher's parent, had 0.29 more births within 1000 steps, and those births
are the catcher's siblings. In births, then, the cost is about zero and
the benefit positive, so Hamilton's rule holds for any positive r; the
energy accounting in E (r b − c < 0) was the wrong currency.

Caveats on these numbers:

- **Δ_catcher is biased upwards a little.** Catchers that drew "help" but
  had less than c energy (3.1% of such draws) are left out of the treated
  group, as pre-registered, but the equally poor catchers that drew "no"
  stay in the untreated group. If those catchers had no births in the
  window, the bias is at most about 0.02; so Δ_catcher is best read as about
  zero, not as a gain. The birth balance stays above zero without it
  (r × Δ_family alone is about 0.07, lower bound about 0.05).
- **Births within 1000 steps only**, in both groups; later effects are not
  counted.
- **Randomisation holds given h**; comparing within h deciles removes most,
  not all, of h's link to lineage.
- Family births are counted over the whole family pool, as pre-registered
  (mean pool 1.7), not just the recipient.
- A screen on E's runs: it explains E, it does not retest it.

**Correction (2026-12-04, after writing the reading above).** The reading
says the cost is free because "the help comes just before the catcher's
meal". That ordering hardly matters: energy adds up, and the cap that could
absorb the cost (24) is twice the birth threshold (12), so a catcher rarely
reaches it. What F measured stands (the help cost the catcher no births
within 1000 steps); *why* it cost none is not established. Candidates: the
frozen policies see their own energy and may hunt harder when it is lower;
0.5 energy is a small delay against the 5 a birth needs; or the window is
too short. Follow-up G tests this directly.

## Follow-up G (2026-12-04): helping survives a cost booked as a birth debt, but most of the debt is never paid

Pre-registered in [DESIGN.md](DESIGN.md) ("Follow-up G") before any code was
written: E's family and global arms (24 runs each, `main3_L1-6` × help seeds
1-4, 200 episodes) with the help cost booked as a birth debt instead of
taken from energy; E's family, global and neutral runs as references. Run on
the user's workstation with `follow_g.py` from commit 53cb723 (48 runs,
about 5.6 hours); outputs in [results/follow_g/](results/follow_g/).

| checkpoint | H family debt | H family E | H global debt | H global E | H neutral E |
| --- | --- | --- | --- | --- | --- |
| main3_L1 | 0.913 | 0.763 | 0.069 | 0.048 | 0.573 |
| main3_L2 | 0.852 | 0.781 | 0.077 | 0.055 | 0.811 |
| main3_L3 | 0.854 | 0.654 | 0.070 | 0.059 | 0.485 |
| main3_L4 | 0.884 | 0.604 | 0.084 | 0.054 | 0.287 |
| main3_L5 | 0.818 | 0.744 | 0.064 | 0.050 | 0.558 |
| main3_L6 | 0.740 | 0.641 | 0.093 | 0.056 | 0.491 |

| gate | criterion | result |
| --- | --- | --- |
| A: does a birth cost lower helping? | debt < E in ≥ 5 of 6 and mean E − debt ≥ 0.1 | **no**: debt ≥ E in 6 of 6, mean E − debt −0.146 |
| B: still favoured with a birth cost? | family debt > neutral ≥ 5 of 6, global debt < neutral ≥ 5 of 6, mean ≥ 0.1 | **supported**: 6 of 6, 6 of 6, mean +0.309 |

Debt accounting, all episodes pooled:

| arm | helps per catcher event | births | debt paid per birth | debt never paid | of which lost at death | of which still owed at episode end |
| --- | --- | --- | --- | --- | --- | --- |
| family | 0.662 | 419,930 | 0.656 | 77.0% | 57.9% | 19.1% |
| global | 0.105 | 84,390 | 1.202 | 41.4% | 17.6% | 23.8% |

Hedged reading: by the pre-registered reading, A no and B supported means
helping parents and children is favoured even when its cost is booked
against births, so under this debt rule F's "free" energy cost was not
necessary for helping to pay.
Helping in the family arm even rose above E (in 6 of 6), which fits the
pre-registered limit that debt is softer on survival than an energy cost
(a help no longer brings starvation nearer).

The debt accounting limits this reading. Over three quarters of the family
arm's debt was never paid: most of it was lost when the indebted helper
died before reaching the birth threshold, the rest was still owed when the
episode ended. Paid debt was 0.66 energy per birth, against a birth cost of
5. So a help did delay births for helpers that went on to breed, but most
of the unpaid debt was carried to death by helpers that did not reach the
threshold again. The test shows
helping survives a cost **on future births**; it does not show it survives a
cost that is actually collected in most cases. Whether the helpers that die
in debt would have bred again, and so what the debt truly cost, is not
measured here.

Caveats:

- **Debt removes the survival cost** (pre-registered limit), so the debt
  arms are not simply harsher than E; the rise of H family above E is
  probably this, not a test result.
- **Policies are frozen** and see energy they cannot spend on births while
  in debt; they were trained without debt.
- Idealised parent-and-child recognition, k = 2.27, four replicates per
  checkpoint, as in E; E's references are reused, not rerun.

## Closing decision (2026-12-04)

**Line closed (2026-12-04, the user's decision after follow-up G).** No
follow-up H. What is shown: a helping gene aimed at parents and children
spreads in the ecological world against neutral and global-recipient
controls (E: 5/6 and 6/6; G with a birth-debt cost: 6/6 and 6/6), and it
pays through the helper's relatives, mainly its parent's births (the
helper's siblings), so Hamilton's rule holds in births (F). The scope is
narrow: frozen policies (only the helping gene evolves), idealised
parent-and-child recognition, a fixed transfer with k = 2.27, four
replicates per checkpoint, and a cost that was nearly free (E) or mostly
never collected (G: 77% of family debt unpaid). Relatedness on the helping
gene was only 0.27, no higher than on a neutral gene, so this is a weak,
almost-free form of kin selection, not costly altruism. Against the human-cooperation-site definition (a real cost, spread from rare, a control) it does not count: h started at 0.5, not rare, and the cost in births was about zero; the site lists it as a reference row marked not met. Open threads:
whether helpers that die in debt would have bred again (the true cost of
the debt); help to relatives other than parents and children; a cost that
is clearly paid; recognition that evolves or is learned; policies trained
with helping switched on.
