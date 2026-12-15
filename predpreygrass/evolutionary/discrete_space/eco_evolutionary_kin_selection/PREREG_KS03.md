# KS-03 with predators: how does relatedness affect competition for prey? (registered 2026-12-15, before the runs; changed after Codex's review, still before the runs)

- **Why.** The next step of Codex's plan, with the roles swapped (the user's choice: predators inherit, prey keep a frozen trained policy).
  Codex's KS-03 asked "how does relatedness affect the competition for grass?"; with predators as the ones that evolve, it becomes competition for prey.
  KS-02 found that births next to the mother make neighbours related (0.35 against 0.00). Neighbours also eat each other's prey. If a predator's
  competition falls on its relatives as much as help to a neighbour would, the two cancel (Taylor 1992) and help to neighbours cannot spread by kin selection.
- **Goal.** Groundwork for KS-04 (level 1: helping starts rare, spreads and persists while non-helpers keep arising; level 2: once helping is common, rare
  non-helpers are selected out). No animal helps another here; nothing below can be evidence of kin selection or altruism.
- **Decision it feeds.** What is measured is the relatedness of the *local* extra competition (within 5 cells, over 100 steps, in prey eaten) that
  appears when about 1% of predators are thinned out (r_c), against the relatedness of next-door neighbours (r1). If r_c is about as high as r1,
  that is consistent with help to neighbours being cancelled by competition, and KS-04 should then not test help to neighbours without a reason why
  the gain escapes the family. It does not establish cancellation: competition farther away, and the effect on children rather than food, are not
  measured well here; KS-04 must measure the whole effect of help itself. If r_c is clearly below r1, there is room.

## World and method

As KS-01b (`PREREG_PREDATORS.md`): 200 x 200 cells, about 1,250 predators, the original discrete rules; each predator has its own network, a child gets
its mother's plus mutation (sigma 0.03), all start from the trained one; prey share one frozen trained policy.

**Departures**, beyond those already in `PREREG_PREDATORS.md`:

| departure | why |
| --- | --- |
| Codex's plan names counterfactual simulations for KS-04 and KS-05; I use them already here, as removal experiments | competition is what one animal's presence does to others; removing it measures that directly |
| `order="keyed"` in `fast_world.py`: each animal's place in the acting order, its action noise, its random birth place and its children's mutations come from its own key (a hash of its mother's key and her number of children), not one shared random stream | so that a copy of the world with a predator removed stays the same as the original wherever the removal has not reached. Without it, every animal's random draws shift and all differences are noise. The rules are unchanged; `order="random"` and `order="engine"` are untouched (KS-00 tests still pass) |
| prey energy eaten is tallied per predator | the measure of competition for prey |
| networks run on batches of exactly 512 rows (padded) | on the graphics card a row's result can depend on the batch size in the 6th digit (Codex's review found this); with fixed batches a row's result is the same whatever the size or place of the batch (tested) |

Even with the keyed mode, a removal's effect spreads about 2 cells per step (pilot, seed 7: after 20 steps animals up to 40 cells away differ), so outcomes
are noisy and many removals are needed. The pilots (seeds 5-10, not used below) also set the window and the numbers.

**One run.** Burn-in of 1,000 steps from the trained start. Then 20 forks, one every 100 steps. At each fork three copies are made; each copy loses its own
set of about 14 predators (the focals) that are more than 45 cells apart. No predator is a focal in two copies. The original and the copies run 100 steps
side by side. For every predator alive at the fork within 20 cells (Chebyshev distance) of a focal, the gain is its prey energy eaten in the copy minus
in the original (also read at 50 steps, and children born, for description). About 840 focals per run.

**Kin.** From the family tree: two predators are kin if they share their most recent ancestor born at least 500 steps before the fork (primary; also
250 and 1,000 steps and the same founder, described). P = the chance that a random pair of living predators is kin.

**Background.** Removing about 1% of predators leaves more prey for all. The gain per recipient 16-20 cells from the focal is taken as background and
subtracted from every recipient's gain. The focals of one copy are removed together, and their effects spread beyond 45 cells within 100 steps, so a
recipient's gain is a response to the joint thinning, attributed to the nearest focal; the background correction assumes the far part of that
response is even and the same for kin and non-kin. This is a limitation, not tested here.

## Runs

5 trained policies (training seeds 43-47) x 5 seeds (3000 + 100 x policy index + i) x 2 arms, 50 runs:
- **local**: as the original, newborn predators next to the mother;
- **scatter**: newborn predators on a random free cell (relatedness removed, as KS-02's control).

The arms of a pair share policy and seed. Batches: seeds 0-2 first (30 runs), then seeds 3-4 (20 runs). `ks03_runs.py`, 4 workers.

## Tests (Holm over both, alpha 0.05; met also needs the right direction in at least 4 of 5 policies; at least 20 complete pairs or invalid)

- **H3a, competition is local** (local arm): per run, extra prey energy eaten per recipient 1-5 cells from a focal, minus the background. One-sample
  sign-flip test against 0 over runs.
- **H3b, relatives bear more of a predator's competition when births are local**: per run, per focal, the extra prey energy eaten by the focal's kin 1-5
  cells away beyond their share by chance: sum of (gain to kin - P x gain to all) / (1 - P), gains minus background. Local minus scatter, paired
  sign-flip test.

A run in which predators or prey die out drops its pair from both tests.

**Stop rule** (after the first batch, same batch and code): if the mean of H3a's measure in the local arm is not above 0, stop: no local competition was
shown, and r_c cannot be estimated. Both tests then count as not met.

## Described, without a pass bar (registered so they are not chosen afterwards)

- **r_c**, competition-weighted relatedness: the kin excess divided by the gain to all, within 1-5 cells, pooled over runs, with a bootstrap
  interval over runs; also within 1-10 and 1-15 cells, at 50 steps, with children instead of prey eaten, and at the other depths. Reported only
  where the gain itself is shown (above 0 in every one of 10,000 bootstrap resamples); otherwise "not estimable".
- **r1**, the relatedness of next-door neighbours (distance 1), from counts; and **r1 - r_c** with a bootstrap interval. This is the number that feeds the decision above.
- The gain per recipient by distance (1, 2-3, 4-5, 6-10, 11-15 cells); gain per kin and per non-kin recipient at 1-5 cells; prey energy eaten and children of the focals.

## Known beforehand, and predictions

Pilots (policy 43, 1,000 steps burn-in, 330 focals per arm): neighbours at distance 1 gained about 0.8 energy in 50 steps and 2.6 in 200 per recipient,
with large noise; r1 about 0.35 at depth 500 (local) and 0.00 (scatter); a focal eats about 10.5 prey energy in 100 steps.

- H3a met: 85%. H3b met: 70%.
- r_c (1-5 cells, depth 500, local): about 0.3, near the relatedness of all recipients 1-5 cells away by count, because predators near a focal
  should compete with it whether related or not. r1 - r_c: about 0.05; chance that its interval lies wholly above 0.1 (clear room for help to neighbours): 20%.
- If KS-03 shows r_c close to r1 (cancellation), chance that KS-04 with help to neighbours reaches level 1: about 5%; if r1 - r_c is clearly above 0.1: about 15%.

Budget and hard stop: this one registered run (about 1-2 hours); no extension, no extra seeds.
