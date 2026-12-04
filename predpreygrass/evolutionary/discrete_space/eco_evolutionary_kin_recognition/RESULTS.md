# eco_evolutionary_kin_recognition: results

## Rung 4 (run 2026-12-03): kin recognition supported

The pre-registered gate ([DESIGN.md](DESIGN.md)) says **kin recognition
supported**. With recipients drawn from the whole grid, a family label brought
helping back, and the shared beard did not:

- **kin tag:** defectors lost in 6 of 6 runs alive at step 40,000 (share 0 in
  all six);
- **falsebeard:** defectors won in 6 of 6 (share 1.0 in all six);
- **controls behaved:** local recipients lost the defectors (6 of 6), global
  recipients let them win (6 of 6), and the honest green beard lost them (4 of
  4).

Hedged reading: in this world, recognising shared descent is enough to keep
helping up without space doing the sorting, while a tag that nearly everyone
wears gives defectors a free ride. This answers the question
`eco_evolutionary_ir_sharing` left open: help to nearby relatives worked there
because the neighbours were kin (descent), not merely because like types sat
together. See the limits below, especially on the falsebeard arm.

## Runs

- 5 arms × 8 seeds (0-7), 40,000 steps, on the user's workstation, 2026-12-03,
  at commit 8033548 (`run_rung4.py --workers 40`; about 50 minutes).
- Two seeds (2 and 4) died in the warm-up (steps 650 and 1,854) in every arm,
  before the switch. Two green beard runs died late (steps 33,893 and 39,280),
  after their defectors were already gone.
- Outputs: [results/output.txt](results/output.txt) (per-run table and
  summary) and [results/verdict.json](results/verdict.json). The raw
  `runs.json` (time series, 68 KB) is on the workstation.

## Per arm

At step 40,000, runs alive then. r: regression of recipient g on donor g over
help decisions in steps 20,000-24,999 (median over runs with ≥ 50 decisions).
Kin shares: share of those decisions between parent and offspring, and
between siblings (range over runs).

| arm | alive | defector share at 40k | gate | median r | parent-offspring | siblings | helps per carnivore-step |
| --- | --- | --- | --- | --- | --- | --- | --- |
| local | 6/8 | 0 in all | lost | 0.87 | 0.36-0.42 | 0.08-0.09 | 0.016-0.018 |
| global | 6/8 | 1.0 in all | won | 0.15 | 0.01-0.02 | 0.01 | 0.001-0.003 |
| **kin tag** | 6/8 | **0 in all** | **lost** | **0.78** | 0.09-0.14 | 0.04-0.05 | 0.015-0.017 |
| **falsebeard** | 6/8 | **1.0 in all** | **won** | **0.13** | 0.01-0.02 | 0.01 | 0.001-0.003 |
| green beard | 4/8 | 0 in all | lost | 0.98 | 0.01-0.03 | 0.01-0.02 | 0.015-0.018 |

Defectors started at 33-41% of the carnivores after the conversion. Where they
were lost, the first sample at 0% came between steps 21,500 and 29,500; where
they won, the first sample at 100% came between steps 23,000 and 27,500.

In the kin tag arm, 2.3-2.8% of encounters found no carnivore with the
donor's label (no help, no cost); in the other arms none did.

## What this does and does not show

- **Shows:** a label that marks descent keeps helping up even when the
  recipient can be anywhere on the grid. The label's recipients were related
  (median r 0.78, above Hamilton's 1/3 for the assumed b / c = 3 in all 6
  runs; the lowest was 0.37) although few were parents, offspring or siblings
  (about 13-19% together, against about 44-50% with local recipients). So the
  family label reached more distant kin.
- **Falsebeard is effectively the global arm.** By step 20,000 helpers had
  taken over (defectors from the warm-up were gone), so nearly every carnivore
  wore the beard when the rule switched, and the beard pool was almost the
  whole population. In 5 of 6 surviving seeds the falsebeard and global
  results are identical to the reported digits; only seed 6 differs. The arm
  therefore shows that a tag almost everyone wears gives no assortment, as
  expected. It is not a separate test of cheats copying a rare tag.
- **Recognition is idealised:** donors find label-mates anywhere on the grid,
  which real animals cannot do. The arm asks whether descent is enough in
  principle, not how animals recognise kin.
- **b / c = 3 is assumed**, as in ir_sharing, not produced by the ecology.
- **Small:** 6 runs per arm reached the end (4 for the green beard), one
  label split rate (5%), one conversion level (30%). The all-or-nothing
  outcomes are clear, but this is a screen-sized test.

## Back to continuous space

The continuous ladder stopped because relatives were not related enough
nearby (excess r about 0.06). This rung shows that, where descent is
recognised, helping survives without spatial sorting. A natural next question
for continuous space is therefore whether a family label (or a kin structure
strong enough to give r well above 1/3) would let helping evolve there; that
needs its own pre-registration.
