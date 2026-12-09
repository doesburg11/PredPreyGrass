# Pair bonding, step 4: does a male that stays near the mother of his child father her next child, and does it pay him? (draft 2026-12-09)

**Status: draft for the user, not agreed. Nothing is built or run.** Revised once after a Codex review of
the draft (gpt-6.1-sol, medium): a test that giving adds to staying was added (T3 now compares with both
kinds of keeper), the bond measure was named for what it is (how often the same father recurs), the claims
from earlier steps and the verdict's wording were narrowed, and the futility check was made exact. Chosen by the user on 2026-12-09 after
step 3a: a male that stays near the mother of his dependent child. The rest is a proposal. It is a screen
without training and without heredity, about an hour of compute, with a hard stop either way. When agreed,
the text moves into [RESULTS.md](RESULTS.md) as its own section (section 17, step 3, is on the branch
`pair-bonding-3a` until the training runs of section 16 have finished; this code will be built there too).

## Why

Step 2 (section 15) tied fathering to feeding by a rule that worked at any distance, and providers gained
by it. Step 3a (section 17) required the male to be near, and the rule then hardly ever acted: at the
conceptions where she remembered a male who was alive and fertile, he was more than 100 units away in three
quarters of the cases, and when he was near he was the nearest male anyway in 446 of 515. Under these
policies the two are seldom together when she conceives.

This step adds a male that stays, and takes the special rule for the father away again. **A
male stays near the mother of his dependent child; the father of a child is simply the nearest fertile
male, as in sections 11 to 14.** If staying works, he is often the nearest male when she conceives again, and
the same father recurs because of where the two are, without any rule that names him.

Staying can be worth something to a male for two reasons that must be kept apart: he guards (he is there
when she conceives, whatever he gives), and he provides (his children are fed). The screen therefore has
males that stay and give, stay and keep, leave and give, leave and keep, in the same population.

**What the earlier data suggest (an illustration, not a prediction).** Under the nearest rule a mother's
next child had the same father as the one before in 42% of the cases (section 15.2). A new count on that
arm's stored data (2026-12-09; the 3,046 second and later conceptions of section 15's nearest arm): nine in
ten came within 1,075 steps of the mother's conception before, less than the 1,500 steps a child is
dependent. So a male that stays while his child is dependent could often still be there, provided the child
and he are alive, he is fertile, and she still carries his youngest child. When the any-distance rule
changed the father in 11% of conceptions, providers had about 10% more conceptions per male; that gives a
possible scale for conceptions and does not predict children that grow up (in section 15 the total number
that grew up was lower under that rule). What staying costs cannot be read from the old runs: a male that
stays hunts only around her, where she hunts too. The outcome is open.

## World

As in section 15: `SEXES`, carrying mothers at 85% speed, frozen BE-01 policies. The father of every child
is the nearest fertile male at conception (no memory, no returners). One addition, off by default.

**Four kinds of male**, for life, not inherited: every male gives or keeps, and stays or leaves.

| Kind | Food | Place |
|---|---|---|
| leaving keeper | never gives (section 15's keeper) | moves by his policy |
| leaving provider | brings it home (section 13's rule, section 15's provider) | moves by his policy, except while he carries food |
| staying keeper | never gives | stays |
| staying provider | brings it home | stays |

- **Stays:** while a male of a staying kind has a living dependent child, and he is farther than 100 units
  from the animal that carries his youngest dependent child, his action is overridden: he heads for her at
  top speed, as a father with a load does in section 13, still catching what he touches. Within 100 units
  he moves by his own policy. When he has no living dependent child he moves as every male does.
- **Hunting when satiated** stays as it is: a provider with a dependent child also hunts when satiated; a
  keeper does not. Staying changes nothing in that.
- **The kinds:** the four founding males are one of each kind, in an order drawn at random from the males'
  random stream; a son's kind is drawn from the four with equal chance at conception, from that stream.

## Run

One arm, 4,000 episodes, new seeds 50000-53999, in two parts with a futility check between them (below).
The comparisons are between kinds of male within the same episodes.

## What is measured

Within an episode, as in section 15. M is the number of males of a kind that count: a male counts once,
from the first step in which he could be a father (alive, mature, not post-fertile, when births are
decided). C is the number of children fathered by males of a kind that reach independence within their
episode. A child still dependent at the end is unresolved.

- **Children per male** of a kind: C / M, from sums over all episodes.
- **S, what staying is worth to a provider:** children per staying provider / children per leaving
  provider.
- **K, the lead over males that neither give nor stay:** children per staying provider / children per
  leaving keeper.
- **G, what giving is worth to a male that stays:** children per staying provider / children per staying
  keeper.
- **B, how much more often the same father recurs:** take every second or later conception of a mother
  within an episode (ordered by step) and the father of her conception before it. B = the share with the
  same father again when that earlier father was a staying provider, minus that share when he was a leaving
  provider. All such conceptions count, whatever has become of the earlier father or his child, and every
  conception counts once, so mothers with many children weigh more.

What these measures are: S, K and G are a male's output within an episode at this mix of kinds. They can
differ through conceptions with the mother he stays with, through conceptions with other females he
happens to be near, through his children's survival, through how long he lives and is fertile within the
episode, and through what his presence takes from other males (each child has one father). B is a rate of
recurrence; it is not the effect of staying on one otherwise equal pair, because staying also changes which
mothers a male has children with, when they conceive again, and who survives.

Intervals: 95% bootstrap, percentile method (the 2.5th and 97.5th percentiles as numpy computes them),
10,000 resamples, numpy's default generator with seed 0, as in section 17. The unit is the episode: a
resample draws 4,000 episodes with replacement and recomputes every sum from them. A measure that cannot be
computed in the data or in any resample (a zero in a denominator) makes its test "not answered"; nothing is
dropped or added.

## Tests, set before the run

- **T0 (enough to measure):** each of the four kinds has at least 1,000 children that reach independence,
  and at least 1,000 second or later conceptions follow a conception by a staying provider, and as many
  one by a leaving provider. A floor on events, not a guarantee of power.
- **T1 (the same father recurs more often when he stays):** B is at least 0.10 and its interval lies above 0.
- **T2 (a staying provider has more children than a leaving provider):** S is at least 1.10 and its
  interval lies above 1.
- **T3 (and more than both kinds of keeper):** K and G are each at least 1.20 and their intervals lie above
  1. G is the test that giving adds to staying: without it a pass could be guarding alone.

**Verdict: passed only if T0, T1, T2 and T3 hold; "not answered" if T0 fails or a test cannot be computed;
"not passed" otherwise.** A pass reads: at this mix of kinds, a male that both gives and stays recurs as
father more often and has more children that grow up within an episode than a male of each other kind. If
T1 holds and T2 does not, the report reads: a staying provider fathers her next child more often; a gain in
children that grow up was not established. If T2 holds and G fails: staying paid; that giving adds to it
was not established.

**Futility check, part of this registration.** The run is played in two parts: seeds 50000-50499 first. If
in those 500 episodes B is below 0.05 or cannot be computed, the run stops and the verdict is "stopped by
the futility rule" (reported as not passed); the tests are then not applied. The check looks at B only. The
final analysis refuses to give a verdict unless the check was made on exactly those 500 seeds and allowed
the run to go on, so the check can stop the run and cannot produce a pass. It is a decision about compute:
half of T1's bar, on an eighth of the sample, and it can wrongly stop a run whose B would have met the bar
(with roughly 1,000 conceptions per group in 500 episodes, B is expected to be known to about 0.04 either
way, a guess).

Reported and not tested, as explanation:

- **Guarding without giving:** children per staying keeper / per leaving keeper, with its interval, and the
  recurrence measure for keepers. This says whether staying pays a male who gives nothing. Also the ratio
  of S to that ratio (does staying pay more together with giving).
- Per kind: conceptions with the mother he was staying with or would have stayed with (the carrier of his
  youngest dependent child at that moment) and with other females.
- B again, split by whether the earlier father was alive and fertile at the later conception, whether he
  still had a living dependent child with her, and whether she carried his youngest dependent child.
- Children per leaving provider / per leaving keeper (section 15's lead under the nearest rule, on new
  seeds, with four kinds present).
- Per kind: conceptions per male; the share of children with a known fate that grew up; unresolved
  children; energy eaten per step alive; energy handed over; steps as a possible father; number that died
  and their mean age at death; the share of his steps with a dependent child in which the override moved
  him.
- Per kind of father: his distance to the mother at the conception.
- The share of second and later conceptions at which the earlier father still had a living dependent child
  with her.
- Per mother: children that grow up per conception, by the kind of the father.
- Episodes in which both species last; children that grow up per episode; S, K and B for founders and for
  later-born males separately; S, K and G per step as a possible father instead of per male.

## After the verdict: hard stop either way

- **Passed:** the next step would be to ask whether staying can be inherited and spread, or learned; a
  design is written for the user. Nothing is built before that.
- **Not passed, not answered or stopped:** the line goes back to the user. No other distance, mix of kinds,
  bar or seed set is tried.

## What to expect

Open. For a pass: the male is where she is when she conceives, and the gap between her conceptions is
mostly shorter than a child's dependency. Against it: he hunts in a small area that he shares with her, so
he may catch less, give less, and she may catch less; a child that dies ends his staying; and several
males can stay near the same mother. T2 is the harder test.

## Limits known in advance

- **Staying is a hard-coded override, not a behaviour.** A pass shows what this way of staying is worth to
  a male under these policies. It does not show that staying would be learned or would evolve, and another
  way of staying could be worth more or less.
- **A tie by place, not by choice.** No female chooses; the father is whoever is nearest. A staying keeper
  is held near her by the same override as a staying provider, which is why both are in the screen.
- **A pass is about output at this mix,** not about one pair: see "What these measures are".
- **He stays only while he has a living dependent child.** The tie can end between two children. A tie that
  lasts beyond that is a different rule and is not tested.
- **Paternity is certain,** as in all steps in this world; this is not Gavrilets' problem of offspring
  fathered by others.
- **The kinds are drawn at random with equal chance (one of each among the founding males) and not
  inherited;** the numbers that count can differ by kind and are reported. The leads are measured at that mix;
  whether a kind would spread from being rare is not shown.
- Counts are per male within one episode; children still dependent at the end are left out; a male that
  matures late counts as much as a founder.
- Policies trained without sexes, children, handicap, giving or staying. The distance (100), the handicap
  (0.85), the keep level (12) and the bars are choices. One batch. The size of 4,000 episodes is a guess from section 17.2 (the provider
  lead there was known to about 6% either way after 1,000 episodes with two kinds); with four kinds an
  interval of S of about 5% either way is hoped for, not assured.
- Steps 2 and 3a were one batch each; step 2's pass has not been repeated as such.

## Build notes

Planned, off by default: a setting for the four kinds and the staying override; the count of steps in which
the override acts; energy eaten per male (from the existing meal record); an analysis script with T0 to T3,
the futility check enforced by the final analysis, and a check that every episode's records fit together.
Unit tests (the kinds' draw, the override's distance and its end when the child is gone, the father
unchanged as nearest, the counts, the statistics and zero rules, the futility gate). A Codex review before
any run. Built on the branch `pair-bonding-3a` while section 16's training runs use the main checkout; a
smoke test only on seeds outside the registered block.
