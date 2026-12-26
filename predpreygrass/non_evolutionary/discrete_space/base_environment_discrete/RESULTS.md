# base_environment_discrete: results

Earlier results (training, the sparse-reward comparison, the coevolution checks, centralized against decentralized
training) are in [README.md](README.md). This file starts with the first measurement recorded here.

## 1. How related a predator's neighbours are (2026-12-27, a measurement, no test)

Asked for by the user on 2026-12-27, after `research_notes/like_with_like_in_ppg`, which checked on paper whether
PredPreyGrass could meet entry check 11 (`CLAUDE.md` section 3: like sits next to like while helping is rare,
relatedness of neighbours about 0.3 or more in the IR grid). The continuous base world measured 0.03-0.04 at about 2.5
neighbours; this world had not been measured.

**Method.** [`analysis/neighbour_relatedness.py`](analysis/neighbour_relatedness.py) is read-only, with the same
identity measure and shuffled-tag control as the continuous world's script. Final checkpoints of the six trained runs
(SEED42, 1,000 iterations, `checkpoint_000099`; SEED43-SEED47, `checkpoint_000029`), each with its own
`run_config.json`; 20 episodes each (seeds 0-19), actions sampled from the policies.
- Every W steps every living predator founds its own lineage; a newborn takes its parent's tag. The parent is found
  from the environment's spawn call (parent cell, newborn cell); all 17,067 births were matched.
- After every step, for each predator with at least one other predator within Chebyshev radius R (cells, no
  wrap-around): x = share of those neighbours in its lineage, p = share of all other living predators in its lineage;
  r = sum(x − p) / sum(1 − p), pooled over predators and steps with 2 or more lineages. Control: tags shuffled among
  the living. SE: bootstrap over episodes. R = 1 is the 8 Moore neighbours, as in the IR grid.
- W = 250 was registered in the script before the run, with the predictions below; W = 1,000 (one tagging per
  episode) is descriptive.
- Command: `python -m predpreygrass.non_evolutionary.discrete_space.base_environment_discrete.analysis.neighbour_relatedness --episodes 20 --window <W> --out <json> <checkpoint_dir>`.
  Output: `analysis/results/neighbour_relatedness/` (with `codex_review.txt`). About 5 minutes in all.

**Results** (W = 250; nb: mean neighbours of a predator that has any).

| Run | r, R = 1 | r, R = 2 | r, R = 4 | nb at R = 1 / 2 / 4 | Shuffled tags (R = 1) | Mean predators | Births per predator-step | Founders' lineages left per window | Births by the most fertile lineage |
|---|---|---|---|---|---|---|---|---|---|
| SEED42 | 0.278 ± 0.008 | 0.233 | 0.191 | 1.16 / 1.48 / 2.54 | −0.001 | 15.9 | 0.0086 | 33% | 41% |
| SEED43 | 0.256 ± 0.007 | 0.214 | 0.174 | 1.19 / 1.57 / 2.74 | −0.003 | 17.9 | 0.0081 | 35% | 39% |
| SEED44 | 0.240 ± 0.010 | 0.199 | 0.163 | 1.19 / 1.58 / 2.83 | +0.000 | 18.1 | 0.0082 | 36% | 38% |
| SEED45 | 0.257 ± 0.010 | 0.209 | 0.169 | 1.15 / 1.48 / 2.62 | +0.003 | 18.2 | 0.0078 | 37% | 34% |
| SEED46 | 0.252 ± 0.011 | 0.209 | 0.164 | 1.16 / 1.52 / 2.73 | +0.001 | 18.2 | 0.0078 | 36% | 39% |
| SEED47 | 0.256 ± 0.008 | 0.211 | 0.172 | 1.16 / 1.51 / 2.68 | +0.000 | 18.3 | 0.0080 | 39% | 34% |

SEs at R = 2 and 4 were 0.006-0.010. One SEED45 episode ended early (predators died out; mean length 959 steps).
- With W = 1,000 (descriptive), r was 0.27-0.31 at R = 1, 0.23-0.27 at R = 2 and 0.20-0.22 at R = 4.
- By time since the tag (W = 250), r at R = 1 was 0.19-0.23 in the first quarter and 0.22-0.30 later.
- About 16-18 predators; 0.008 births per predator-step, so a generation is about 125 steps and an episode of 1,000
  steps holds about 8.
- Predictions (written in the script before the run):
  - r at R = 1 at least 0.2 in every run ~55%: **met** (0.24-0.28);
  - r at R = 1 higher than at R = 4 in every run ~85%: **met**;
  - r at R = 1 at least 0.3 in every run ~30%: **not met** (0.24-0.28; with the descriptive W = 1,000, 0.27-0.31).
- Changed after the Codex review: at the time limit the environment returns truncation without advancing, and the
  first version measured that duplicate frame (with W = 250 under a fresh tagging). The fix changed r by at most
  0.001; the outputs above are from the rerun.

**Reading.**
- Predators' neighbours in the discrete world are far more related than in the continuous one: at about 2.6
  neighbours (R = 4 here, R = 200 there) r is 0.16-0.19 against 0.03-0.04; among the Moore neighbours 0.24-0.28, with
  about 1.2 neighbours. Newborns start next to the parent, predators move at most one cell per step on a 25 × 25 grid,
  and generations are short (about 125 steps), which is consistent with this; the causes are not separated here.
- Against entry check 11 (about 0.3 in the IR grid, rung 17c's world): close, but below it at the grid's neighbour
  count. In the grid's own curve, 0.27 went with 16 of 200 runs established from none and 0.14 with 1 (research note
  `why_arising_fails`, section 3g). The two worlds differ in many ways (prey and grass on the cells, trained movement,
  bounded grid, a different measure than the grid probe's), so the comparison is qualitative.
- Limits: trained, fixed policies (lineage is the only thing relatives share); lineages counted from tags every 250
  or 1,000 steps, not from the start of a run; episodes restart from 6 unrelated predators.
- For the cooperation goal: the discrete world comes much nearer entry check 11 than the continuous one, without any
  change; a design in this world would start close to the bar, and entry check 8 would ask that its control still lose
  cooperation with relatives together.
- Prediction against outcome (estimate tracking): proposed with "the measurement works ~65%; level 3 from it ~3%"
  (level 3: cooperation rises from a rare start, clearly above a control). It worked; level 3 from it ~3%, unchanged.
