# eco_evolutionary_ir_sharing

Indirect-reciprocity sharing ported from the EvolvedCooperation IR ladder (rung 17a2 stack) to the
`eco_evolutionary_erl_coevolution` step-1 world (learning prey, hand-coded carnivores, 150 × 150). After each carcass
bite a carnivore meets another carnivore within 2 cells and may help it (cost c, benefit 3c, b / c = 3 assumed)
according to heritable genes g (help someone good) and b (help someone bad) and its private view of the recipient's
standing. `world.py` (`IrWorld`, a subclass of `ErlWorld`; with `ir_sharing` off it equals `ErlWorld` exactly).

## Status: CLOSED (2026-12-02, the user's decision, together with the whole IR ladder); all checks screens, not registered

| check | script | result |
| --- | --- | --- |
| screen | `screen.py` | helping high with real and shuffled reputations; no reputation contrast |
| drift check | `drift_check.py` | defectors lost around the end of immigration also with genes not expressed: consistent with drift |
| invasion test | `invasion_check.py` | 30% defectors at step 20,000 lost in all test and shuffled runs, later in neutral: selection, not reputation-dependent |
| kin check | `kin_check.py` | recipient drawn from the whole grid: defectors took over in all surviving test and shuffled runs |
| relatedness | `relatedness_check.py` | r (recipient g on donor g) median 0.88 local vs 0.08 global; about half of local encounters close kin |
| information density | `info_density_check.py` | 0.02 decisions per carnivore-step, 0.34 observers per act, 37% of decisions informed (lifetime), vs ladder 10, 3.5, 82% (same step) |
| recipient age | `age_check.py` | relatives were helped across the observed age bins: parent-to-offspring help 45% to offspring under 20 steps, 55% older; offspring help parents almost as often (18% vs 22% of encounters) |

Summary (hedged): in this setting helping is consistent with being maintained by kin selection or spatial assortment
(help to nearby relatives), with no evidence that reputations are required. Not distinguished: shared descent vs.
spatial clustering of like types. Details and limits: `RESULTS.md`. Tests: `tests/test_ir_world.py`.
