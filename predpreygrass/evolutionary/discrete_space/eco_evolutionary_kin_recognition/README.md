# eco_evolutionary_kin_recognition

Rung 4 of the kin selection ladder, on the grid: does recognising **descent**
(a family label) keep helping up when recipients are drawn from the whole
grid, while a tag that does not mark descent (a falsebeard) does not?
Pre-registered in [DESIGN.md](DESIGN.md) on 2026-12-03.

## Status (2026-12-03): run; kin recognition supported

With recipients drawn from the whole grid, a family label kept helping up
(defectors lost in 6 of 6 runs) and a shared beard did not (defectors won in 6
of 6); the controls behaved. The falsebeard arm turned out to be effectively
the global arm, since nearly everyone wore the beard. See
[RESULTS.md](RESULTS.md).

| file | what |
| --- | --- |
| [DESIGN.md](DESIGN.md) | question, arms, readout and gate (pre-registered) |
| [RESULTS.md](RESULTS.md) | the run: kin recognition supported, with limits |
| [results/](results/) | `output.txt` (per-run table, summary) and `verdict.json` |
| [world.py](world.py) | `KinTagWorld`: `eco_evolutionary_ir_sharing`'s `IrWorld` with reputations off, family labels and beards, and five recipient rules from step 20,000 |
| [run_rung4.py](run_rung4.py) | 5 arms × 8 seeds × 40,000 steps; writes `results/runs.json`, `output.txt`, `verdict.json` |
| [tests/](tests/) | arms identical until the switch; equal to `IrWorld` before it; tags; recipient pools; the gate |

## Running

From the repository root:

```bash
python -m predpreygrass.evolutionary.discrete_space.eco_evolutionary_kin_recognition.run_rung4 --workers 40
# recompute output.txt and verdict.json from runs.json
python -m predpreygrass.evolutionary.discrete_space.eco_evolutionary_kin_recognition.run_rung4 --report
```
