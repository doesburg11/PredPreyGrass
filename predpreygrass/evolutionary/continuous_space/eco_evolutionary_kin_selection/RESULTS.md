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
