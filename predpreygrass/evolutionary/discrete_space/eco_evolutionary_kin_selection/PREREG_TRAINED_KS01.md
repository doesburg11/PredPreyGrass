# KS-01 with trained policies: does a direct advantage show above drift? (registered 2026-12-14, before the run)

- **Why.** With the fixed heuristic KS-01 covered only about 100 steps under the original rules, because the predators died
  out. With trained policies they last, but a neutral allele then takes over or disappears by chance in 87 of 98 runs
  ([RESULTS.md](RESULTS.md)). So the question is whether selection can be seen at all. Approved by the user on 2026-12-14.
- **Goal.** Groundwork for level 2 (once cooperation is common, rare defectors are selected out). The allele helps only its
  bearer. Nothing here is cooperation, altruism or kin selection, and no level can be reached.

## Design

- The world, the five trained policies and their sampled actions are those of [PREREG_TRAINED.md](PREREG_TRAINED.md).
- 5 policies x 40 seed pairs x 2 arms = 400 runs. Seeds **100-299, not used before**; every policy has its own 40, so no
  two pairs share a starting world or random numbers. Runs last at most 1,000 steps. An episode ends when a
  species is gone; it is not continued.
- Half of the 8 founder prey carry allele 1, the same animals in both arms of a pair. **Control:** the allele does nothing.
  **Treatment:** allele 1 halves the bearer's energy loss per step (0.05 to 0.025), as in KS-01.
- The policies were trained without the treatment and stay frozen. They see the energy of animals nearby, so behaviour can
  respond to the changed energies; the treatment effect includes that.

## Test

**Final frequency** of allele 1: at the end of the episode, or the last value while prey were alive. No run is dropped.
With drift this is mostly 0 or 1, so its mean is close to the share of runs in which allele 1 took over.

Treatment minus control per seed pair, 200 pairs. Two-sided sign-flip test on the mean with 200,000 random flips, which
assumes differences symmetric about 0 without an effect. **Met**: p < 0.05, mean above 0, and the mean above 0 in at least 4
of the 5 policies. Invalid if prey IDs ran out in any run. The pairs of one policy share that policy: the p-value is about
these five policies, the 4-of-5 rule is the only check across them.

If final frequencies are mostly 0 or 1 and the arms of a pair nearly independent, the standard error is about 0.05, and a
difference of about 0.14 passes the p-value part with roughly 80% chance (the interim check and the 4-of-5 rule lower
that a little). A miss does not show that there is no advantage.

**Interim check** after the first 20 seed pairs of every policy (200 runs): the remaining pairs of each policy are drawn 20,000
times from its pairs so far, and the test (normal approximation) and the 4-of-5 rule are applied to each completed set. If
fewer than 20% of the sets pass, stop: "not met (stopped halfway)". This takes the first half as typical; it is a rule for
saving time, not a proof that the test would fail. Exhausted prey IDs make the result invalid also then. No early stop for success.

Described, not tested: how often either allele was the only one left, the step at which that happened, episode ends, numbers,
births, and births and deaths per 100 prey-steps and offspring per founder by allele.

## Prediction

Met: **80%**. The proposal to the user said 35%, because over 99% of prey deaths are catches. A rough calculation made before
this registration gives more: a prey lives about 36 steps and gains very roughly 0.2 energy per step net, so 0.025 saved per
step shortens the time to a birth by about 10%. In a population of about 21 that gives allele 1 a chance of about 0.8 to take
over from one half. Expected difference: about +0.3, with wide uncertainty.

Chance that a success leads on to level 2: under 5%. One run, then stop; more needs the user's approval.
