# base_environment_continuous: results

## Runs

**Setup.** All five runs train the milestone world from scratch with the
same PPO settings (constant learning rate 3e-4, 4,800 steps per iteration,
one shared policy per species).

| Run | Folder (`runs/base_environment_continuous_...`) | Environment | Trained in | Ray | Simulation workers | Iterations | Purpose |
|---|---|---|---|---|---:|---:|---|
| BE-01 | `2026-10-13_11-25-07_420466` | exact (`add_walls`'s quirks) | development repository | 2.58 | 14 | 3,000 | validation against `add_walls` (as AW-21 and AW-22) |
| BE-02 | `2026-10-13_11-25-27_332055` | exact | development repository | 2.58 | 14 | 3,000 | replicate of BE-01 (new training randomness) |
| BE-03 | `2026-10-14_00-27-11_018144` | exact | this repository | 2.59 | 28 | 4,000 | longer training; arms-race test |
| BE-04 | `2026-10-14_21-35-19_937331` | every quirk fixed (`environment.FIXES`, SPEC.md section 9) | this repository | 2.59 | 14 | 3,000 | do coexistence and the arms race survive without the quirks? |
| BE-05 | `2026-10-14_21-35-40_020808` | every quirk fixed | this repository | 2.59 | 14 | 3,000 | replicate of BE-04 (new training randomness) |

BE-01 and BE-02 ran side by side, as did BE-04 and BE-05; BE-03 had the
machine to itself.

**Outcome.**

| Run | Status | Wall time | Settled at iteration | Episodes per iteration at the end | Final check: coexisting | Newer prey harder to catch | Newer predators catch more |
|---|---|---:|---:|---:|---:|---:|---:|
| BE-01 | completed | 9.1 h | 1,653 | 4.4 | 35 of 50 | 90% (88–91) | 80% (76–82) |
| BE-02 | completed | 8.9 h | 2,270 | 4.8 | 37 of 50 | 96% (93–96) | 72% (68–75) |
| BE-03 | completed | 8.8 h (4,000 iterations) | 347 | 4.2 | 43 of 50 | 69% (64–72) | 72% (66–74) |
| BE-04 | completed | 14.2 h | 371 | 4.1 | 47 of 50 | 84% (80–85) | 83% (78–83) |
| BE-05 | completed | 12.7 h | 1,366 | 4.1 | 46 of 50 | 97% (94–97) | 83% (79–84) |

*Settled at iteration:* the first iteration from which the mean number of
episodes per iteration over the next 100 iterations is at most 5, i.e.
most episodes last the full time limit instead of ending in an extinction.
*Episodes per iteration at the end:* mean over the last 100 iterations.
*Final check:* 50 evaluation episodes of the final policies (section 1;
BE-03's final policies are those of iteration 4,000).
The last two columns: share of comparisons against a fixed opponent in
which the newer checkpoint does better, checkpoints 300–2,990, with 95%
intervals (section 2).

BE-01 and BE-02 were trained in the [PredPreyGrassContinuous](https://github.com/doesburg11/PredPreyGrassContinuous)
development repository; the run folders, launchers (`be01.py`, `be02.py`), evaluation
script (`evaluate_be.sh`, which refers to that repository's paths) and outputs are
in this module's `runs/` folder (gitignored). AW-21 and AW-22
are runs of that repository's `add_walls` module.

## 1. Validation against add_walls (runs BE-01 and BE-02)

**Question.** This environment reproduces `add_walls` exactly for the same
seeds and actions (SPEC.md, section 10). Does training with it also give the
same result as training with `add_walls`?

**Setup.** BE-01 and BE-02 train the milestone world (no walls, 75% of the
energy cost from movement, prey top speed 6.0, grass in 20 clusters of 5)
from scratch for 3,000 iterations, side by side on 14 simulation workers
each, exactly as `add_walls` runs AW-21 and AW-22 did. Same PPO settings;
training randomness is not seeded, so the runs can only agree
statistically.

**Learning curves**, per episode in blocks of 500 iterations (predator
births / prey births / episode length in decisions; births are the policy
returns divided by the +10 birth reward):

| Iterations | AW-21 | AW-22 | BE-01 | BE-02 |
|---|---|---|---|---|
| 1–500 | 7.7 / 56 / 152 | 10.8 / 102 / 283 | 10.0 / 88 / 242 | 9.5 / 82 / 228 |
| 501–1000 | 10.2 / 98 / 257 | 18.9 / 217 / 590 | 17.5 / 193 / 529 | 11.1 / 109 / 287 |
| 1001–1500 | 16.6 / 193 / 522 | 27.2 / 336 / 917 | 25.4 / 304 / 833 | 14.7 / 155 / 419 |
| 1501–2000 | 26.1 / 329 / 899 | 29.7 / 373 / 1,023 | 28.7 / 351 / 966 | 20.9 / 241 / 662 |
| 2001–2500 | 29.6 / 384 / 1,043 | 31.7 / 403 / 1,102 | 31.1 / 385 / 1,058 | 27.9 / 345 / 944 |
| 2501–3000 | 31.0 / 394 / 1,072 | 31.5 / 403 / 1,102 | 32.0 / 403 / 1,103 | 29.9 / 374 / 1,023 |

BE-01 learned about as fast as AW-22, BE-02 about as slowly as AW-21: the
same spread between replicates. All four ended near 30–32 predator births,
375–405 prey births and 1,020–1,100 decisions per episode.

**Final checks after 3,000 iterations** (50 episodes, seeds 0–49).
All four runs measured with the same script (`analysis/final_check.py`) in
this environment, with the same seeds and action sampling. Checkpoints of
`add_walls` runs play identically here, so this compares training, not
environments. (AW-21 and AW-22 score 33 and 38 here against 37 and 41 in
`add_walls`'s [RESULTS.md](https://github.com/doesburg11/PredPreyGrassContinuous/blob/master/add_walls/RESULTS.md),
because the actions are sampled differently.)

| | AW-21 | AW-22 | BE-01 | BE-02 |
|---|---:|---:|---:|---:|
| Coexisting | 33 | 38 | 35 | 37 |
| Prey extinct | 17 | 12 | 15 | 13 |
| Predators extinct | 0 | 0 | 0 | 0 |
| Catch risk (per prey per 1,000 steps) | 3.67 | 3.46 | 3.63 | 3.74 |
| Predators / prey alive on average | 11.6 / 16.1 | 11.6 / 16.3 | 11.4 / 15.8 | 11.7 / 14.9 |
| Predators stopped | 45% | 44% | 41% | 47% |
| Predators' time near grass | 39% | 40% | 39% | 38% |
| Prey's time near grass | 21% | 20% | 21% | 21% |
| Catches near grass | 44% | 45% | 46% | 46% |

"Near grass": within 64 units of an available patch.

**Tournaments** (checkpoints every 300 iterations, 10 episodes per matchup;
share of pairs against a fixed opponent in which the newer checkpoint does
better):

| Run | Newer prey harder to catch | Newer predators catch more |
|---|---:|---:|
| AW-21 | 89% | 64% |
| AW-22 | 79% | 71% |
| BE-01 | 86% | 76% |
| BE-02 | 85% | 65% |

Catch risk of each checkpoint against its own training partner fell from
6.2 and 6.9 at iteration 300 to about 3.4–3.8 from iteration 1,200 on (BE-01
and BE-02), while both species kept improving against fixed opponents: the
same Red Queen pattern as in AW-21 and AW-22.

**Wall time:** 9.1 and 8.9 hours for 3,000 iterations, against 9.9 and
10.5 hours for AW-21 and AW-22 (8–15% less; the learner takes most of the
time, and the environment itself plays about twice as fast).

**Conclusion:** trained with this environment, the milestone world reaches
the same state as with `add_walls`: 72 of 100 episodes coexisting (two
runs of 50) against 71 of 100, the same catch risk, populations and behaviour (predators
waiting near grass, about 45% of catches there), and the same arms race.
The environment can replace `add_walls` for this world.

## 2. Arms race in three runs (BE-01, BE-02, BE-03)

**Question.** BE-03's cross-play tournament showed newer prey evading fixed
predators better and newer predators catching fixed prey better (README,
"Arms-race test: BE-03"). Does that hold in independent training runs?

**Method.** In each run, the predator and prey checkpoints 300, 600, ...,
2,700 and 2,990 (every 300 iterations; 2,990 is BE-01's and BE-02's last)
play against each other: 100 matchups of 100 episodes, seeds 10,000–10,099,
sampled actions, 30,000 episodes in all. The three runs have the same
environment and PPO settings (constant learning rate, 4,800 steps per
iteration), so BE-03 up to iteration 2,990 is comparable with the other two.
They differ in the number of simulation workers (28 against 14) and the Ray
version (2.59 against 2.58). Catch risk, improvement shares and the
paired-seed bootstrap are as in BE-03's test; "late" restricts both species
and their fixed opponents to 2,100, 2,400, 2,700 and 2,990.
[`analysis/arms_race_three_runs.py`](analysis/arms_race_three_runs.py)
computes everything from the runs' `tournament_grid300_100ep.csv` and writes
[`analysis/results/arms_race_three_runs.json`](analysis/results/arms_race_three_runs.json)
and the figure.

![Arms race in three runs: catch-risk matrices and improvement shares](../../../../assets/images/readme/arms_race_three_runs.png)

**Improvement shares** (% of comparisons against a fixed opponent in which
the newer checkpoint does better; 95% intervals):

| Run | Prey, all | Predators, all | Prey, late | Predators, late |
|---|---:|---:|---:|---:|
| BE-01 | 90 (88–91) | 80 (76–82) | 67 (50–79) | 75 (54–83) |
| BE-02 | 96 (93–96) | 72 (68–75) | 92 (75–96) | 75 (58–88) |
| BE-03 | 69 (64–72) | 72 (66–74) | 58 (42–71) | 83 (62–92) |

**Mean catch-risk change** (prey: reduction by newer prey; predators:
increase by newer predators; 95% intervals):

| Run | Prey, all | Predators, all | Prey, late | Predators, late |
|---|---:|---:|---:|---:|
| BE-01 | 1.15 (1.12–1.18) | 0.56 (0.54–0.59) | 0.14 (0.07–0.21) | 0.08 (0.03–0.14) |
| BE-02 | 1.27 (1.24–1.31) | 0.50 (0.47–0.53) | 0.36 (0.27–0.46) | 0.16 (0.08–0.24) |
| BE-03 | 0.40 (0.37–0.42) | 0.27 (0.25–0.29) | 0.01 (−0.03–0.06) | 0.14 (0.07–0.20) |

**Results.**

- Over all checkpoints, both species improve against fixed opponents in all
  three runs; every interval lies well above 50%.
- Late in training (2,100–2,990), predators still improve in all three runs
  (catch-risk intervals above zero). Prey still improve in BE-01 and BE-02;
  in BE-03 the late window shows no clear evidence of prey improvement
  (mean risk reduction 0.01, interval −0.03 to 0.06).
- BE-03's prey make most of their gain between iterations 300 and 600: in
  its catch-risk matrix, values within each predator row vary little and
  without a clear trend across prey checkpoints from 600 on (against the
  2,990 predator, 3.60 for prey 600 and 3.60 for prey 2,990).
  In BE-01 and BE-02 newer prey keep getting harder to catch (against the
  300 predator, catch risk falls from 6.78 to 1.03 and from 6.24 to 0.93).
  BE-03's own 4,000-iteration tournament found its prey improving again
  between iterations 3,000 and 3,990, beyond this grid.
- Across the whole cross-play grid (all 100 matchups, not only the final
  checkpoints), 7,143 of BE-03's 10,000 episodes reach the time limit with
  both species alive, against 4,481 (BE-01) and 2,680 (BE-02).
- Episodes are reproducible: the 2,500 matchup episodes each run shares with
  an earlier five-checkpoint tournament (same seeds) are identical row for row.

**Conclusion.** The same directional pattern appears in all three
independent runs: newer predators catch fixed prey better and newer prey
evade fixed predators better, as expected under an arms race between the
two species (improvement against past opponents is consistent with
co-adaptation, but does not by itself show that each species' improvement
is driven by the other's). Predators improve up to iteration 2,990 in all
three runs; for the prey this holds in BE-01 and BE-02, while BE-03's prey
show no clear late improvement. Whether BE-03's difference comes from its
28 simulation workers or is ordinary variation between runs cannot be told
from three runs. The intervals are pointwise, without a multiplicity
correction, and resample evaluation seeds within each run: they describe
each run, not the variation between training runs.

## 3. Without Aquarium's quirks (runs BE-04 and BE-05)

**Question.** The environment keeps eight quirks of Aquarium so that it
reproduces `add_walls` exactly (SPEC.md, section 9): animals move one after
another on partly updated positions, prey and predators bump differently,
only the first contact counts, a stopped animal's view cone swings to an
arbitrary direction, edges clamp instead of wrapping, and smaller
bookkeeping differences. Do coexistence and the arms race depend on them?

**Setup.** BE-04 and BE-05 train the same world with every quirk fixed
(`environment.FIXES`), from scratch, 3,000 iterations, 14 simulation workers
each, side by side: the design of BE-01 and BE-02. Final check and
tournament as for the other runs (sections 1 and 2), each played in the
run's own environment.
[`analysis/arms_race_quirks_fixed.py`](analysis/arms_race_quirks_fixed.py)
writes [`analysis/results/arms_race_quirks_fixed.json`](analysis/results/arms_race_quirks_fixed.json)
and the figure.

**Final checks** (50 episodes each):

| Run | Environment | Coexisting | Prey extinct | Predators extinct | Catch risk | Predators / prey alive on average | Predators stopped | Catches near grass |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BE-01 | exact | 35 | 15 | 0 | 3.63 | 11.4 / 15.8 | 41% | 46% |
| BE-02 | exact | 37 | 13 | 0 | 3.74 | 11.7 / 14.9 | 47% | 46% |
| BE-03 | exact | 43 | 7 | 0 | 3.20 | 11.6 / 17.1 | 43% | 46% |
| BE-04 | fixed | 47 | 1 | 2 | 1.93 | 10.6 / 27.1 | 44% | 41% |
| BE-05 | fixed | 46 | 1 | 3 | 1.69 | 10.4 / 28.8 | 48% | 44% |

![Arms race with and without the quirks: catch-risk matrices and improvement shares of five runs](../../../../assets/images/readme/arms_race_quirks_fixed.png)

**Tournaments** (checkpoints 300–2,990, every 300; % of comparisons in
which the newer checkpoint does better against a fixed opponent, and mean
catch-risk change; 95% intervals):

| Run | Prey, all | Predators, all | Prey, late | Predators, late | Prey risk reduction, late | Predator risk increase, late |
|---|---:|---:|---:|---:|---:|---:|
| BE-04 | 84 (80–85) | 83 (78–83) | 58 (46–67) | 71 (42–75) | 0.05 (−0.03–0.14) | 0.05 (−0.03–0.13) |
| BE-05 | 97 (94–97) | 83 (79–84) | 96 (79–100) | 88 (71–92) | 0.54 (0.44–0.64) | 0.37 (0.28–0.46) |

For the exact runs see section 2.

**Results.**

- More final-check episodes ended with both species alive: 93 of 100 in
  the two runs without quirks, against 115 of 150 in the three exact runs
  (72 of 100 in BE-01 and BE-02, trained the same way). Treating episodes
  as independent, Fisher's exact test gives p = 0.0005, but all episodes of
  a run use the same trained policies: the training run is the unit for a
  claim about the environment, and with two and three runs no meaningful
  run-level test is possible. The difference describes these runs.
- Predators catch about half as often: catch risk 1.69–1.93 against
  3.20–3.74, with nearly twice as many prey alive (27–29 against 15–17) and
  slightly fewer predators. Prey extinctions became rare (2 of 100) and
  predator extinctions appeared (5 of 100, none in the exact runs).
- The predators' behaviour hardly changed: stopped 44–48% of the time, near
  grass 38–39% of the time (exact runs: 41–47% and 38–39%), 41–44% of
  catches near grass (46%).
- The arms race remains: over all checkpoints both species improve against
  fixed opponents in both runs, predators by 83% in each, at least as
  clearly as in the exact runs. Late in training, BE-05 shows the strongest
  continued improvement of all five runs in both species, while BE-04 is
  the only run of the five in which neither species improves clearly late
  (both catch-risk intervals include zero). Among the exact runs late
  predator improvement is clear in all three and only late prey
  improvement varies (clear in BE-01 and BE-02, not in BE-03).
- Training took longer: 12.7 and 14.2 hours, against 8.9 and 9.1 for BE-01
  and BE-02 (longer episodes, fewer extinctions, and slower physics; not
  separated).

**Confounds.** Besides the quirks, BE-04 and BE-05 differ from BE-01 and
BE-02 in where they were trained (this repository, Ray 2.59, against the
development repository, Ray 2.58). BE-03 shares this repository and Ray
version with them and still looks like BE-01 and BE-02 (catch risk 3.20,
17 prey on average), which argues against these differences as the
explanation, but BE-03 is a single run and differs in turn in its 28
simulation workers and 4,000 iterations. Isolating the effect of the quirks
needs exact and fixed runs trained under the same conditions, repeated.

**Conclusion.** The two runs without quirks kept the arms race and were
associated with more persistent coexistence over the final checks'
8,000 physics steps and a balance shifted towards the prey: predators catch
about half as often and prey are almost twice as numerous. Whether the
quirks cause this, and if so which, is not yet established; each quirk can
be switched on separately, under otherwise identical training, to find
out. Candidates are the sequential movement order and the prey's collision
rule, which stopped prey from steering while they touched another prey.

## 4. Faster training: minibatch 4096 instead of 1024 (pre-registered 2026-12-11)

**Why (housekeeping).** This is tooling, not a cooperation experiment.
Cheaper training means more runs and seeds per night in every module
derived from this environment, including the repeated invasions that
levels 1 and 2 of the project goal require. It started from the question
whether a JAX port (fork: [doesburg11/JaxMARL](https://github.com/doesburg11/JaxMARL))
could make training more than 25% faster.

**Profile (2026-12-11, commit of this section).** Twenty iterations with
the settings in `config/` (28 workers, the machine to itself), recorded with
[`analysis/profile_training.py`](analysis/profile_training.py); medians of
iterations 6–20, raw output in `analysis/results/profile_*.json`.

| Start | Minibatch | Seconds per iteration | Sampling (s) | Learner update (s) | Agent steps per iteration |
|---|---:|---:|---:|---:|---:|
| from scratch | 1024 | 5.67 | 1.58 | 3.55 | 104,205 |
| from scratch | 4096 | 3.12 (−45%) | 1.57 | 1.36 | 98,560 |
| BE-03's final checkpoint | 1024 | 7.36 | 2.65 | 8.83 | 131,429 |
| BE-03's final checkpoint | 4096 | 4.73 (−36%) | 2.71 | 2.97 | 133,169 |

Sampling and learner times are RLlib's moving averages (the learner's
still includes the slower first iterations); seconds per iteration is the
raw median. The environment itself takes 4–5 ms per decision, about 0.65–0.9 s
of an iteration (11–12%): even an infinitely fast environment would make
training at most ~12% faster. Most of the time goes to the learner: an
iteration of 4,800 decisions holds 100,000–135,000 agent steps, so ten
epochs in minibatches of 1,024 are 1,000–1,300 small gradient steps, each
dominated by fixed per-step overhead. A JAX port would pay only with the
learner in JAX too; minibatch 4096 is the cheap alternative tested here.

**Speed screen: passed.** Both starts are more than 25% faster per
iteration with minibatch 4096 (table above).

**Question.** Does minibatch 4096 learn as well as 1024? It makes four
times fewer gradient steps per iteration at the same learning rate, so it
may learn more slowly or settle less often.

**Design.** Arm A: minibatch 1024 (the current default, same-batch
reference at this code version). Arm B: minibatch 4096. All other settings
as in `config/` except 14 simulation workers per run. Three pairs (MB-01/02,
MB-03/04, MB-05/06; A first), each pair trained side by side from scratch
for 3,000 iterations, as BE-01 and BE-02 were; training is unseeded (new
training randomness per run, as for BE-01 to BE-05). Each final checkpoint
gets the 50-episode final check (seeds 0–49). Scripts:
[`analysis/minibatch_run.py`](analysis/minibatch_run.py),
[`analysis/minibatch_queue.sh`](analysis/minibatch_queue.sh),
[`analysis/minibatch_check.py`](analysis/minibatch_check.py) (its
*settled* computation reproduces the BE-01 to BE-05 values in the table at
the top).

**Tests** (all four must hold for minibatch 4096 to become the default):

- **T1 speed:** in every pair, B's elapsed time (process start to end,
  including start-up and checkpoints; recorded by the queue in
  `runs/time_<label>.txt`) is at most 0.75 × A's. (After B finishes, A has
  the machine to itself and speeds up; this works against B.)
- **T2 sustainable:** every B run completes 3,000 iterations and has at most
  5 episodes per iteration over its last 100 iterations. (Such a run has
  settled by the definition at the top of this file; the iteration at which
  it settled is reported, not tested.)
- **T3 coexistence:** every B run has at least 35 of 50 final-check
  episodes with both species alive (the lowest of BE-01 to BE-05), and B's
  pooled count is at least A's pooled count minus 15 (of 150).
- **T4 return:** over the last 100 iterations, averaged over its three
  runs, B's mean episode return is at least 0.8 × A's, and so are its
  predator and its prey returns separately (prey returns dominate the
  total, so the total alone could hide worse predators).

Missing or failed data (a training log, elapsed time, final check, or
returns) is an error that stops the queue, never a zero.

**Scope.** Three training runs per arm make this an adoption screen for
this environment and these settings, not a demonstration that both
minibatch sizes learn equally well: a setting in which, say, 30% of
training runs fail would still pass three per-run checks about a third of
the time. A pass changes the default here; modules derived from this
environment keep their own settings until checked.

**Kill rule.** After each pair's final checks, the queue stops if that
pair fails T1 or the B run fails T2 or its per-run T3 bar (any of these
already fails the test; verdict NOT MET). It also stops, ending a
still-running sibling, if any run or final check exits with an error.

**Budget and hard stop.** These three pairs, about 27 hours (a pair takes
about 9 hours, set by arm A, as for BE-01 and BE-02, plus the final checks).
No further pairs, learning-rate or epoch changes without approval. If the
test is not met, the default stays 1024 and the line closes.

**Predictions.** T1 holds ~85% (the screen shows −36 to −45% per
iteration); T2–T4 all hold ~55% (PPO is sensitive to minibatch size; four
times fewer gradient steps per iteration).

**Launch.**

    systemd-run --user --unit=ppg-minibatch-test \
        predpreygrass/non_evolutionary/continuous_space/base_environment_continuous/analysis/minibatch_queue.sh

Logs: `runs/train_mb0*_*.log`, the queue's own output in
`journalctl --user -u ppg-minibatch-test`; verdict in
`runs/minibatch_verdict.json`.

**Second opinion (Codex, before launch).** Found that failed or missing
evaluations of arm A counted as zero and could give a false MET; that a run
failing early did not stop its sibling; that T1 summed iteration times
instead of elapsed time; that the kill rule ignored T1; that analysis
errors could end the queue as a success; that reused labels could evaluate
a stale checkpoint; that the settled bar in T2 was implied by the
end-of-run bar; that the combined return could hide worse predators; and
that three runs per arm justify only an adoption screen. All fixed above
and in the scripts before launch; the queue's failure paths were tested
with a fake interpreter (pass, T1 miss, T3 miss, either run failing, final
check failing, earlier outputs present). A targeted re-review found that a
run failing during the 20-second start gap, or one of two final checks
failing, could still go unnoticed until the other process finished; both
now go through one polling wait that stops the other process at the first
failure (tested: a run failing in the gap, a run failing early, a final
check failing while the other runs on, and a lower predator return in arm B
giving NOT MET).

**Outcome (2026-12-11): NOT MET, stopped for futility; line closed.**
Pair 1 started 18:08 and was stopped at 21:11 by decision of the project
owner, after about 3 hours, before its registered kill check (which
would have come after pair 1's final checks, around 02:00–03:00). Pairs 2
and 3 never ran; there are no final checks. Raw output:
`runs/train_mb01_2026-12-11_18-07-58.log` and
`runs/train_mb02_2026-12-11_18-07-58.log` (run folders
`runs/base_environment_continuous_2026-12-11_18-0*`, periodic checkpoints
only). Means over the 100-iteration window ending at the given iteration
(inclusive):

| Run | Iteration | Hours of training | Episodes per iteration | Episode return | Predator return |
|---|---:|---:|---:|---:|---:|
| MB-01 (1024) | 500 | 1.14 | 15.5 | 1,343 | 117 |
| MB-01 (1024) | 1,000 | 2.53 | 6.2 | 3,097 | 237 |
| MB-01 (1024) | 1,168 (stopped) | 3.05 | 5.1 | 3,752 | 273 |
| MB-02 (4096) | 1,000 | 1.18 | 30.5 | 748 | 85 |
| MB-02 (4096) | 2,000 | 2.62 | 19.8 | 1,115 | 110 |
| MB-02 (4096) | 2,239 (stopped) | 3.04 | 17.1 | 1,276 | 117 |

Minibatch 4096 ran about 1.9 times as many iterations in the same time
(side by side), but reached much lower returns and had more extinctions,
per iteration and also per hour, over the three hours observed: after about 3 hours the 1024 run was close to settled (5.1 episodes
per iteration) with an episode return of 3,752, the 4096 run at 17.1
episodes per iteration (frequent extinctions) with 1,276. One plausible
explanation (a hypothesis) is the four times fewer gradient steps per
iteration at the same learning rate; this was not isolated.

**Against the tests.** T2 was heading for a miss: it needs at most 5
episodes per iteration over the last 100 of 3,000 iterations, and MB-02
was at 17.1 with 761 iterations left, falling by about 3 per 250
iterations. T4 was not evaluable (it needs three runs per arm and the
returns at the end), but MB-02's return was well below 0.8 times the
reference's at the same time. T1 and T3 were not reached. Stopping did not follow
the registered kill rule exactly, which would only have fired after pair
1's final checks; it follows the project's futility rule (chance of
meeting the tests well below 20%, and a miss leaves the decision
unchanged).

**Prediction vs outcome.** Predicted: T1 ~85%; all four tests ~55%.
Outcome: not met (T2 unlikely to meet its bar; returns in the one pair
well below the T4 threshold, though T4 was not evaluable; T1 not
evaluated, though MB-02 ran about 1.9 times as many iterations side by
side). The
55% was too optimistic.

**Decision.** The default stays minibatch 1024. No retry with a higher
learning rate or more epochs without new approval. For faster training
the remaining option is a full JAX pipeline (environment and learner),
which keeps the PPO settings and only runs them faster; it is not started.

## 5. How often the population cap binds (2026-12-25, a count, no test)

**Why.** Asked for by the user on 2026-12-25 ("count how often the 50-predator cap binds"). The note
`research_notes/base_rules_vs_entry_checks` found that this world allows no birth while 50 predators (100 prey) are alive
(SPEC.md section 6). That is a top-down rule `CLAUDE.md` section 2 excludes, and while it binds a birth costs nothing
(entry check 10). The question is whether it ever binds in play.

**Method.** [`analysis/cap_binding.py`](analysis/cap_binding.py) is read-only. It wraps the environment's `_reproduce` and
counts, every physics step before births:
- whether a species is at its cap;
- the parents at or above the birth threshold;
- those the cap blocks.

Final checkpoints of BE-01 to BE-05, 20 episodes each (seeds 0-19), actions sampled as in training. Command:
`python -m predpreygrass.non_evolutionary.continuous_space.base_environment_continuous.analysis.cap_binding --episodes 20 --out <json> runs/<run>`.
Output: `analysis/results/cap_binding/`. The two runs of section 4 (minibatch 4096) were left out: they have only early
periodic checkpoints (iteration 40 at most).

**Results.**

| Run | Physics steps (20 episodes) | Predators: mean / highest peak | Steps at the predator cap | Parents at threshold / blocked | Prey: mean / highest peak | Steps at the prey cap |
|---|---:|---|---:|---|---|---:|
| BE-01 | 133,077 | 11.2 / 19 | 0 | 623 / 0 | 16.6 / 57 | 0 |
| BE-02 | 132,589 | 11.2 / 18 | 0 | 559 / 0 | 17.1 / 70 | 0 |
| BE-03 | 153,761 | 11.6 / 19 | 0 | 694 / 0 | 16.8 / 60 | 0 |
| BE-04 | 160,000 | 10.2 / 19 | 0 | 602 / 0 | 28.8 / 81 | 0 |
| BE-05 | 149,300 | 11.0 / 19 | 0 | 601 / 0 | 25.5 / 84 | 0 |

Every animal that reached the threshold gave birth at once (parents at threshold = births); no birth was blocked by the
cap or by the ID pool. "Steps at the cap" counts steps at the cap before births or reaching it through births. A first
version of the script counted blocked parents from totals and checked the ID pool once per step; Codex pointed this out,
the script now follows `_reproduce`'s own order, and the rerun gave the same numbers.

**Other modules that keep the cap**, from their saved records (no new runs):
- `predpreygrass/evolutionary/continuous_space/eco_evolutionary_aging`, step 2a (2026-12-04, `DESIGN.md`): predators at
  the cap in 0% of decisions, prey in 0.3%.
- `predpreygrass/evolutionary/continuous_space/eco_evolutionary_continuous_traits`: predators alive at the end of
  69,506 island episodes, at most 32 (median 15).
- `predpreygrass/evolutionary/continuous_space/eco_evolutionary_continuous_fov`: in 8,400 episodes the mean number of
  predators was at most 17.8, and at the end at most 28.
- The three deer modules (`deer_stag_hunt`, `eco_evolutionary_deer_stag_hunt`, `deer_food_sharing`): the mean number of
  predators per episode was at most 13.3, over 35,650 episodes.
- `aging_family_provisioning` and `family_reward_continuous`: mean predators 4 to 14 in their RESULTS.md tables.

For these modules only end counts or episode means were saved, not peaks.

**Reading.**
- In the counted episodes (final trained checkpoints of BE-01 to BE-05) the cap was never reached, for predators or prey,
  and no birth was blocked. Predator numbers stayed at about a quarter of it, with peaks below 40%. This is consistent
  with food and starvation limiting numbers before the cap; it does not isolate them.
- For the other modules only end counts and episode means were looked at, so a brief touch of the cap there cannot be
  ruled out, but those values sit far below it.
- So in the play counted, the cap was not what limited births, and it is unlikely to explain the results read here. It
  was not checked for early training or untrained policies.
- It would matter in a design that makes predators much more numerous (for example, help that raises the population by
  a large factor). Such a design should remove the cap or show that it does not bind.
- Not counted: untrained (random) policies, and early training iterations.

## 6. How related a predator's neighbours are (2026-12-26, a measurement, no test)

Asked for by the user on 2026-12-26, after `research_notes/why_arising_fails` section 3e: in the indirect-reciprocity
grid (EvolvedCooperation), helping became established from none only with neighbourhoods unmixed, where neighbours were
related at about 0.46 by founder lineage, and in none of 200 runs with neighbourhoods mixed. Here a comparable quantity
is measured in this world.

**Method.** [`analysis/neighbour_relatedness.py`](analysis/neighbour_relatedness.py) is read-only. Final checkpoints of
BE-01 to BE-05, 20 episodes each (seeds 0-19), actions sampled as in training.
- Every W physics steps every living predator founds its own lineage, and each newborn takes its parent's tag.
  W = 2000 was registered in the script before the run; W = 8000 (about one window per episode) was added after a
  2-episode smoke run and is descriptive.
- After every environment step, for each predator with at least one other predator within R (torus distance):
  x = share of those neighbours in its lineage, p = share of all other living predators in its lineage. r = sum(x − p) /
  sum(1 − p), pooled over predators and steps with 2 or more lineages alive. This is relatedness by lineage relative to
  the population, and 0 when lineages are placed at random (tested).
- Control from the same steps: r with tags shuffled among the living predators. SE: bootstrap over episodes of the
  pooled r.
- The grid probe measured r as a regression slope of neighbours' marker on own marker. With about 11 predators that
  slope is biased downward (about −0.1 under random placement in a check, −0.4 in the smoke run), so it was replaced by
  this identity measure, which estimates the same quantity in a large population. The comparison with the grid is
  therefore approximate.
- Commands: `python -m predpreygrass.non_evolutionary.continuous_space.base_environment_continuous.analysis.neighbour_relatedness --episodes 20 --window <W> --out <json> runs/<run>`.
  Output: `analysis/results/neighbour_relatedness/` (with `codex_review.txt`). About 3 minutes in all.

**Results** (W = 2000; nb is the mean number of neighbours of a predator that has any; the last two columns are over
full 2,000-step windows only: mean lineages left and mean founders per window, and the mean over windows of the most
fertile lineage's share of that window's births).

| Run | r, R = 50 | r, R = 100 | r, R = 200 | nb at R = 50 / 100 / 200 | Shuffled tags (R = 50 / 200) | Lineages left after 2,000 steps / founders | Births by the most fertile lineage |
|---|---|---|---|---|---|---|---|
| BE-01 | 0.146 ± 0.008 | 0.085 ± 0.005 | 0.040 ± 0.002 | 1.12 / 1.39 / 2.47 | −0.002 / +0.000 | 5.7 / 10.1 | 41% |
| BE-02 | 0.141 ± 0.007 | 0.081 ± 0.006 | 0.034 ± 0.003 | 1.12 / 1.42 / 2.54 | −0.001 / +0.001 | 6.0 / 9.9 | 43% |
| BE-03 | 0.150 ± 0.010 | 0.090 ± 0.006 | 0.039 ± 0.003 | 1.11 / 1.40 / 2.56 | +0.001 / −0.000 | 5.8 / 10.1 | 43% |
| BE-04 | 0.156 ± 0.010 | 0.084 ± 0.006 | 0.036 ± 0.004 | 1.12 / 1.43 / 2.60 | +0.001 / −0.000 | 5.2 / 8.7 | 54% |
| BE-05 | 0.137 ± 0.009 | 0.076 ± 0.006 | 0.034 ± 0.003 | 1.13 / 1.46 / 2.82 | +0.003 / −0.000 | 5.7 / 9.3 | 50% |

- With W = 8000 (descriptive), r was 0.13-0.17 at R = 50, 0.07-0.11 at R = 100 and 0.03-0.05 at R = 200, about the
  same. Over full 8,000-step windows (11-20 per run), the mean share of the 6 founders' lineages left per window was
  40-44%, and the most fertile lineage had on average 48-62% of a window's births.
- By time since the tag (quarters of W = 2000), r showed no clear trend: at R = 50, 0.10-0.17 in the first quarter and
  0.14-0.16 in the last.
- Predictions (written in the script before the run):
  - r below 0.2 at R = 200 in every run ~60%: **met** (0.03-0.04);
  - r higher at R = 50 than at R = 200 in every run ~80%: **met**;
  - r higher in the first quarter of a window than in the last ~70%: **not met** (lower in the first quarter in 4 of
    5 runs at R = 50).
- The first version of the script (filtering the living by the acting set, windows starting on nominal boundaries, an
  unweighted SE, lineage summaries over partial windows) gave r within 0.002 of these values; its lineage summary was
  also misreported here as "about 45% lost" (it was about 45% left, over windows of mixed length). Corrected after the
  Codex review. After the re-review the script also refuses a window that is not a multiple of action_repeat, writes
  None instead of NaN when no window is full, and the replay test checks that the last step is measured; these do not
  change the output files.

**Reading.**
- Predators' neighbours are only weakly related by lineage in these replays. At R = 200 a predator with neighbours has
  about 2.5 of them, close in number to the grid's 2.6 occupied Moore neighbours, and r is 0.03-0.04, against about
  0.46 in the grid with newborns beside the parent. The two worlds' neighbourhoods differ in many ways (continuous
  space, movement, how help would reach a neighbour), so the comparison is qualitative: these values are nearer the
  grid's mixed cases (0.12 with half of the newborns placed at random, about 0 with all placed at random or with
  neighbourhoods mixed) than its unmixed one.
- Only at R = 50, where a predator with neighbours rarely has more than one, does r reach about 0.15. Newborns start 32
  from their parent and predators move up to 5 per physics step in an 800 × 800 world, so this short-range relatedness
  may come mostly from parents and recent newborns; that is not separated here.
- Births are uneven: per 2,000-step window, on average 35-40% of the founders' lineages are lost (mean share left
  60-65%), and the most fertile lineage has on average 41-54% of the window's births. With about 10 founders, drift alone would give part of this; no neutral reference was run.
- Limits: trained, fixed policies (lineage is the only thing relatives share); no design fixes the radius at which help
  would act; about 11 predators, so a design that raises numbers may change all of this.
- For the cooperation goal: if a PredPreyGrass design needed related neighbours for helping to arise (the grid's
  mixing stopped helping from becoming established, but did not separate relatedness from its other changes), this
  world as trained would give them only at very short range. Whether relatives are needed here is not shown; a
  design that wanted them would have to keep relatives together (for example slower movement, staying near the birth
  place, or groups), and entry check 8 would then ask that its control still lose cooperation.
- Prediction against outcome (estimate tracking): proposed with "the measurement works ~70%; that it leads to a design
  reaching level 3 ~3%" (level 3: cooperation rises from a rare start, above a control). It worked; the level-3 chance
  stays ~3%.
