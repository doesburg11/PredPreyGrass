# Pre-registration: the first screen's world with the giving group treated alone (2026-12-15)

Branch `research/kin-selection-ks00-02`, module
`PredPreyGrass/predpreygrass/evolutionary/discrete_space/eco_evolutionary_kin_selection`. Runner `ageing_runs.py --screen isolated`.
Approved by the user ("do as you suggested", 2026-12-15). Written before the run.

## Question

What does help cost a 40-50-year-old in the first screen's world (fertility ends at 50) when only the giving group is treated?
The first screen (PREREG_AGEING.md) found 0.15 [0.03, 0.27] with all age groups treated at once; `early` (PREREG_AGEING2.md, fertility
ends at 45, giving group alone) found 0.018 [−0.04, 0.07]. KS-04 (PROPOSAL_KS04.md) needs to know at which ages help costs. This screen
does **not** separate why the earlier costs differ: there is no same-batch mixed-treatment arm, and other things (seeds, number of
forks, ecological effects on existing descendants) also differ; any comparison with earlier screens is descriptive and "consistent
with", not an attribution.

- **Goal**: groundwork for KS-04 (level 2: once help is common, rare non-helpers are selected out; level 1: help starting rare
  spreads and lasts while non-helpers keep arising), both with a cost to the helper.
- **How**: KS-04 tests whether help evolves into ages where it costs; this screen measures the cost at 40-50 with fertility to 50.
- **Chance**: S3 met ~55%; c measured with an interval narrow enough to classify it (below) ~60%.

## Design and tests

As PREREG_AGEING2.md (same code, 40 runs: policies 43-47 × 8 seeds, seeds 7000 + 100·policy index + i, 30 forks, burn 1,500,
window 200, scale 8, only the giving group and only mothers treated), with fertility ending at 50 (`ageing=True`) and the giving
group 40-50. Tests S1 (≥ 36 of 40 viable), S2 (≥ 50% of 40+ hold more than two gifts), S3 (margin b − 6c > 0, p < 0.05, ≥ 4 of 5
policies). **No halfway stop**: the stop rule depends on c, and stopping would bias the main estimate; all 40 runs are run.

**Main description (registered reading, not a pass/fail test)**: c for 40-50 with its 95% interval over runs (bootstrap over runs).
- **cheap** if the upper bound is below 0.10;
- **costly** if the lower bound is above 0.05;
- otherwise **undecided**.
Also reported: c over the first 15 forks only (the first screen's observation period), and b. Reported beside the earlier screens'
values, without a test between screens.

## Predictions

S1 ~95%, S2 ~90%, S3 ~55%; c about 0.05; reading: cheap ~45%, costly ~20%, undecided ~35%.

## Run

As PREREG_AGEING2.md, with `--screen isolated --out .../data/ageing_isolated`, unit `ageing-screen3`. About 1.5 hours.

## Second opinion (Codex, gpt-6.1-sol medium, before the run)

Four points, addressed: the screen cannot attribute the earlier difference (question reframed as a measurement; comparisons
descriptive only); the observation period differs (c over the first 15 forks also reported); reading thresholds now use the
interval, not the point estimate; the halfway stop would bias the cost estimate (dropped for this screen).
