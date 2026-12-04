# eco_evolutionary_kin_selection

A ladder from the continuous PredPreyGrass world towards kin selection, one new
mechanism per rung, each with a gate ([DESIGN.md](DESIGN.md)). It is built on
[eco_evolutionary_deer_stag_hunt](../eco_evolutionary_deer_stag_hunt/)'s touch world,
which it subclasses and never edits.

## Status (2026-12-04): LINE CLOSED; ladder closed at rung 0; follow-ups: A pass, B not supported, C go, D not supported, E kin selection supported, F explains it (siblings), G survives a birth-debt cost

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

**Follow-up A** (pre-registered, same records): helping aimed at a **family
member anywhere** rather than the nearest hunter would pay. Family members
are related r 0.75 (95% interval 0.72 to 0.79, L arm), so b / c ≈ 1.75 is
enough; all three checks pass. See [RESULTS.md](RESULTS.md#follow-up-a-2026-12-03-a-family-label-would-make-helping-pay-pass).

**Follow-up B** (pre-registered, new runs): a heritable helping gene with
family recipients (d ≤ 4) on the frozen L policies, 200 consecutive episodes,
against global-recipient and neutral arms. **Not supported**: helping fell to
about 0.06 with family recipients as with global ones (family above neutral
in 1 of 6 checkpoints). Recipients' r was only 0.18-0.38, far below
Follow-up A's 0.75, likely because families merge across episodes. See
[RESULTS.md](RESULTS.md#follow-up-b-2026-12-03-helping-family-does-not-evolve-here-not-supported).

**Follow-up C** (pre-registered screen on B's neutral world): which family
label keeps relatives related across episodes? Parent and child (d ≤ 1):
r 0.58 (0.55 to 0.61), so b / c ≈ 2.3 would pay; B's d ≤ 4 gives only 0.32.
Verdict: **go to follow-up D** (B rerun with d ≤ 1, k = 2.27). See
[RESULTS.md](RESULTS.md#follow-up-c-2026-12-03-a-parent-and-child-label-keeps-r-high-enough-go-to-follow-up-d).

**Follow-up D** (pre-registered, new runs): B with parent-and-child
recipients and k = 2.27. **Not supported** by the gate: family above neutral
in 3 of 6 checkpoints (5 needed); the three misses are against neutral runs
that drifted to 0.84-0.91. Not gated: helping stayed far above the global
arm in 6 of 6 (0.51-0.89 against about 0.05). See
[RESULTS.md](RESULTS.md#follow-up-d-2026-12-04-helping-parents-and-children-the-gate-says-not-supported).

**Follow-up E** (pre-registered, new runs): D with four replicate seeds per
checkpoint and arm, compared on replicate means. **Kin selection
supported**: family above neutral in 5 of 6 checkpoints, global below
neutral in 6 of 6, mean family − neutral 0.16. Most help went to parents
(83%), related only r 0.25 on the neutral gene; why helping still paid is
open. See
[RESULTS.md](RESULTS.md#follow-up-e-2026-12-04-helping-parents-and-children-beats-drift-kin-selection-supported).

**Follow-up F** (pre-registered screen on E's family runs): why helping paid.
Not relatedness on the helping gene (0.27, like the neutral gene). In
births, the help costs the catcher about nothing within 1000 steps (why is
not settled; see the correction in RESULTS.md) and adds 0.29 births within 1000 steps to its family, nearly all by
its parent: the catcher's siblings. So Hamilton's rule holds in births
(balance +0.12, 0.08 to 0.16), though not in energy. See
[RESULTS.md](RESULTS.md#follow-up-f-2026-12-04-helping-pays-in-births-through-siblings-not-through-relatedness-on-the-helping-gene).

**Follow-up G** (pre-registered, 48 runs): E's helping arms with the help
cost booked as a birth debt. Helping did not fall (family debt ≥ E in 6 of
6) and kin selection is still supported (family > neutral 6 of 6, global <
neutral 6 of 6, mean +0.31). But 77% of the family debt was never paid
(helpers mostly died first), so the cost was mostly not collected. See
[RESULTS.md](RESULTS.md#follow-up-g-2026-12-04-helping-survives-a-cost-booked-as-a-birth-debt-but-most-of-the-debt-is-never-paid).

The ladder itself:

Both gates said stop ([RESULTS.md](RESULTS.md)). Relatives stay somewhat
closer than average, but the L arm's excess r near − r all is 0.058 (95%
interval 0.049 to 0.067), below the 0.1 needed. Rung 1 agrees: helping would
need b / c ≈ 23, which fails F1 and F2.

| rung | what | status |
| --- | --- | --- |
| 0 | measure whether relatives stay close (pedigree and neutral-gene r by distance) | **stop**: excess 0.058 (L), 0.054 (B) |
| 1 | theory screen: Hamilton's rule with the catch recipients' r, four feasibility checks | **stop**: k_run 23.1 (L); F1 and F2 fail |
| 2 | unconditional helping gene, evolution only, frozen L policy | not built |
| 3 | births next to the parent vs at random | not built |
| 4 | kin recognition vs green beard (visible tag) | not built |
| 5 | nature, nurture and both: helping gene (E), learned share action (L), both (B); gene vs selfish learner | not built |

**Rung 0 gate** (pre-registered in DESIGN.md): on the final checkpoints of
`main3_L1-6`, 50 episodes each, the 95% interval of the excess r near − r all
on the neutral gene must lie at or above 0.1. Near means within 128 units; the
excess is measured against all pairs of the same snapshots. `main3_B1-6` is
reported alongside.

**Rung 1 screen** (pre-registered in DESIGN.md; counts only if rung 0 says go):
from the L arm's catch recipients, r_low (lower 95% bound of their excess r)
sets k* = 1 / r_low and k_run = 1.25 k*. Pass needs: a recipient at ≥ 25% of
catches; k_run ≤ 5; the energy the act creates at most doubles a median
catch; the recipient has room for the benefit in ≥ 75% of events. In practice
r_low must reach about 0.25-0.35.

**Screen** (hand-coded hunters and deer, no trained policies; tests the
pipeline, not the gate; [results/screen_seed0/](results/screen_seed0/)): 30
episodes, only 4 coexisting. Excess r near − r all −0.015 (95% interval −0.060
to 0.027). Hedged: with these hand-coded hunters, nearby relatives were no
more related than average. Rung 1 on it: catch-recipient excess r 0.009
(−0.066 to 0.078), stop.

## Running

From the repository root:

```bash
# The gate: all twelve section 3 checkpoints, then each arm pooled
# (needs eco_evolutionary_deer_stag_hunt/runs/main3_*; writes runs/rung0/)
systemd-run --user --unit kin-rung0 bash $PWD/predpreygrass/evolutionary/continuous_space/eco_evolutionary_kin_selection/launchers/run_gate.sh

# One checkpoint
python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.run_rung0 checkpoint CHECKPOINT 50 OUT --workers 10

# Screen without trained policies
python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.run_rung0 screen 30 OUT --seed 0

# Rung 1's screen on rung 0 records (run_gate.sh does this per arm)
python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.rung1 OUT --from DIR [DIR ...]

# Follow-up B: 3 arms x the given checkpoints, 200 consecutive episodes each
# (writes OUT/<arm>_<checkpoint>.json, then summary.json and output.txt)
python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_b OUT --checkpoints CKPT [CKPT ...] --workers 18

# Recompute summary.json and gate.json, optionally pooling runs
python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.run_rung0 analyse OUT [--from DIR ...] [--workers N]
```

## Files

| file | what |
| --- | --- |
| [DESIGN.md](DESIGN.md) | the ladder, rung 0's pre-registration, the screen result |
| [RESULTS.md](RESULTS.md) | the rung 0 gate and rung 1 screen on the section 3 checkpoints (stop); follow-ups A (pass), B (not supported), C (go to D), D (not supported), E (supported), F (explained by siblings) and G (survives a birth debt) |
| [results/](results/) | screen (`screen_seed0/`), gate (`rung0/`), `follow_a/` to `follow_g/` outputs |
| [kin_tracking.py](kin_tracking.py) | `KinTrackingDeerStagHunt`: the stag hunt world plus a draw-free record of parents, genomes, positions and catch recipients |
| [relatedness.py](relatedness.py) | pedigree distance, neutral-gene r, summaries by distance and time, the bootstrap gate |
| [run_rung0.py](run_rung0.py) | checkpoint, screen and analyse modes |
| [rung1.py](rung1.py) | rung 1's theory screen on rung 0's records |
| [follow_a.py](follow_a.py) | follow-up A: the family-label screen on rung 0's records |
| [follow_c.py](follow_c.py) | follow-up C: the family label screen across episodes on B's neutral world |
| [follow_d.py](follow_d.py) | follow-up D: B's helping world with parent-and-child recipients and k = 2.27 |
| [follow_e.py](follow_e.py) | follow-up E: D with four replicate seeds per checkpoint, the recipient-relation log and its gate |
| [follow_f.py](follow_f.py) | follow-up F: E's family arm rerun with a trace; r on h and the help's effect on births |
| [follow_g.py](follow_g.py) | follow-up G: E's helping arms with the cost as a birth debt, and gates A and B against E |
| [follow_b.py](follow_b.py) | follow-up B: `HelpingDeerStagHunt`, the helping gene with family, global and neutral arms, and its gate |
| [launchers/run_gate.sh](launchers/run_gate.sh) | the rung 0 gate and rung 1 screen over `main3_L1-6` and `main3_B1-6` |
| [tests/](tests/) | same episodes as the parent world; family links; pedigree and r on synthetic records; the gate |
