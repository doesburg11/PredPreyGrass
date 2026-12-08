# Pair bonding, step 2: do providers father more children when mothers return to them? (pre-registered 2026-12-08)

**Status: agreed with the user on 2026-12-08 (about 20:40 CET), before any code for it existed and before any
run.** The user also decided: the code is built after the training runs of section 14 (pair 2) have finished,
and courtship feeding (giving before a female's first child) is left for a later step. Revised
once after a Codex review of the draft (gpt-6.1-sol, medium): the father rule, the counts, the statistic and
its handling of zero counts, the founders' kinds and the wording of the verdicts were made exact. The code
changes `environment.py` and `config/`, which the training runs of section 14 (pair 2) use, so it is built
only after those runs have finished. This text then moves into [RESULTS.md](RESULTS.md) as its own
section; anything the build or its review changes is listed there in an "amendments" paragraph before the
first run.

## Why

Sections 12 to 14 showed that food from fathers raises the number of children that grow up, and that under
training some of it arrives. They did not ask which males gain by it. In this world the father of a child is
the nearest fertile male when the mother conceives. A male that keeps all his food can be that male as
easily as one that brings food home, so nothing ties a male's giving to his own number of children. The
first module on this question (`predator_sexual_reproduction`) had the same gap.

Step 1 rebuilt the model of Gavrilets (2012) in the sibling repository
(`EvolvedCooperation/pair_bonding/gavrilets2012`, RESULTS.md there). Three of the paper's four published
outcomes were reproduced and the fourth was unfinished, so the replication was not met in full; the user
chose to go on. What step 1 showed in that abstract model: weak males switch to provisioning even without
female choice, and provisioning spreads to most males only when females end up with, and stay faithful to,
the males that provision them.

This screen asks the matching question here, without training: **in a population with both kinds of male,
does a provider father more children that grow up than a keeper, and is his lead larger when the male who
fed a mother fathers her next child?** The screen tests a rule that assigns the father; it does not make
mothers move or choose among males. If providers do not come out ahead under these fixed rules, step 3 is
not built. That would be the agreed stop, not proof that no other policies or rules could give providers a
lead.

## World

`SEXES` with carrying mothers at 85% speed, frozen BE-01 policies, as in sections 12 and 13. Two rules are
added, both off by default.

**Two kinds of male.** Every male is a provider or a keeper for life.

- A **provider** follows section 13's tested rule unchanged ("brings it home"): while he has a living
  dependent child he also hunts when satiated, takes from a catch only what lifts his own energy to 12,
  carries the rest (at most 24) to the carrier of his youngest dependent child at top speed, and hands it
  over within 100 units.
- A **keeper** never gives: he behaves as every male does in section 13's reference.
- The kind is not inherited. Two of the four founding males, drawn at random from a random stream of its
  own, are providers; the draw depends on the seed only, so it is the same in both arms. A son's kind is a
  fair draw at conception from that stream. The kinds are balanced among founders and half and half in
  expectation among sons; the numbers that count (below) are reported.

**Who the father is.** One rule per arm:

- **Nearest** (as in sections 11 to 14): the nearest fertile male when she conceives.
- **Returns:** the male who most recently handed her food that she received (more than 0), if he is alive
  and fertile at that moment, at any distance. Otherwise the nearest fertile male, as above.

Details of the returns rule:

- Each female remembers one male: the last one from whom she received more than 0. A hand-over of which she
  could hold nothing does not count. The memory does not expire and is not used up by a conception. If that
  male is dead or no longer fertile when she conceives, the nearest fertile male is the father; earlier
  givers are not looked up.
- Fostering is off in this world, so the carrier of a child is its mother, and only a male with a dependent
  child of his own with her can hand her food. A female's first child therefore has the nearest male as
  father in both arms.
- A provider keeps feeding only the mother of his youngest dependent child, whatever the memories say. He
  can thus stay remembered by a mother he no longer feeds.
- A hand-over earlier in the same step counts at a conception later in that step. If two males hand over to
  her in one step, the later in the environment's order is remembered.

Nothing else differs between the arms.

## Arms

300 episodes each, one batch, new seeds (20000-20299; confirmed unused at build time, otherwise the next
free block of 300 and stated in the amendments).

| Arm | Males | Father of a child | Role |
|---|---|---|---|
| nearest | providers and keepers | nearest fertile male | comparison |
| returns | providers and keepers | the male who last fed her, else nearest | tested |

## What is measured

The outcome is what is observed within an episode, not lifetime success: a child that is still dependent
when the episode ends is counted as unresolved, apart from the children that died, and not as grown up.

- A male **counts** once, from the first step in which he could be a father under the environment's rule
  (alive, mature, not post-fertile). Founders count; a male that never fathers a child counts; a son that
  dies before maturity does not.
- For each arm and kind, summed over all episodes of the arm: C, the children fathered by males of that
  kind that reach independence within their episode (also when the father has died by then), and M, the
  males of that kind that count.
- The **provider lead** of an arm: R = (C of providers / M of providers) / (C of keepers / M of keepers),
  from the summed counts, not an average of ratios per episode.
- The **gain from returning**: Q = R of the returns arm / R of the nearest arm.

Intervals: 95% bootstrap, percentile method, 10,000 resamples, random seed 0. One resample draws 300 seeds
with replacement, uses the same seeds in both arms, and recomputes every sum and ratio. If R or Q cannot be
computed (a zero count) in the data or in any resample, the test it belongs to is "not answered"; no
resample is dropped and nothing is added to the counts.

## Tests, set before the runs

- **P0 (enough to measure):** in each arm, each kind of male fathers at least 100 children that reach
  independence, summed over the 300 episodes. This is a floor on the number of events, not a guarantee of
  power. If P0 fails the verdict is "not answered" and the numbers are a description.
- **P1 (providers lead under the returns rule):** R of the returns arm is at least 1.20 and its interval
  lies above 1.
- **P2 (the returns rule adds to the lead):** the interval of Q lies above 1.

**Verdict: passed only if P0, P1 and P2 hold; "not answered" if P0 fails or a test cannot be computed; "not
passed" otherwise.** If P1 holds and P2 does not, the report reads: providers lead under the returns rule;
an added lead over the nearest rule was not established. That is not evidence that returning has no effect,
and it does not show why providers lead (the provider kind also hunts and moves differently). It does not
support building choice into step 3.

Reported and not tested:

- R of the nearest arm with its interval;
- the same measures for founders and for later-born males separately, and per step in which a male could be
  a father instead of per male;
- how many episodes contribute children of each kind, and the largest share of C that comes from one
  episode and from one father;
- children unresolved at the end of the episode, by the father's kind;
- episodes in which both species last; children reaching independence per episode; energy handed over and
  received;
- the share of conceptions decided by the memory; the share of second and later children with the same
  father as the child before;
- mean lifespan and mean number of conceptions per male, by kind.

## After the verdict: hard stop either way

- **Passed:** a design for step 3 (the kind of male and the mother's rule become heritable, learning only
  for movement) is written for the user to approve. Nothing is built or run before that.
- **Not passed or not answered:** the line goes back to the user. No other range, keep level, handicap,
  bar, seed set or rule for the father is tried to change the verdict. A failure is the agreed stop for
  this world and these policies; it does not show that providers could not lead under other policies or
  under evolution.

## What to expect

Uncertain, and P2 is the harder test.

- For providers: their children are fed more, and in section 13 feeding cut the share of children that died
  from 67% to 40%.
- Against providers: they give away what a keeper eats, and they walk instead of hunting by their policy.
  With about 5 to 8 predators alive, a count of children per male is noisy.
- Against P2: the nearest rule may already favour providers. A provider hands his food over within 100
  units, and that food can lift her to the energy at which she conceives while he is still the nearest
  male. If so, the lead is there in both arms and returning adds little.

## Limits known in advance

- **This is a rule that makes the male who fed her the father of her next child, not courtship and not a
  behaviour.** The rule works at any distance; nobody has to find anybody. P2 measures the whole effect of
  that rule, including what it changes in births, in whom providers feed, and in the numbers of predators
  and prey. Food received earlier plays no part before a female's first child. Whether giving before any
  child (courtship feeding) can work as a sign of later provisioning is left for a later step.
- **Paternity is certain here.** Each child has one father and no other male can father part of a litter.
  In Gavrilets' model the male's problem is that others father the offspring he feeds; here the cost of
  providing is food and time. A pass or a failure says nothing about that model.
- **Males differ only in kind.** Gavrilets' result needs males of unequal strength; here all males hunt
  with the same policy and ability.
- The kind is drawn at random and not inherited, so the screen measures the lead at about equal numbers of
  both kinds, not whether providers would spread from being rare.
- The count is per male that reaches the age at which he can be a father, within one episode: sons that die
  young are left out, a male that matures late in an episode counts as much as a founder, and children
  conceived late cannot grow up in time. The two arms can differ in how long episodes last, so they can
  differ in this as well.
- Fixed rules under policies trained without sexes, children, handicap or giving: a ceiling, not evidence
  that giving or returning would be learned. The walk to the mother is a hard-coded override.
- A provider with a dependent child hunts when satiated and a keeper does not, so the provider kind
  combines more hunting with the transfer.
- The range 100, the keep level 12, the handicap 0.85, the bar 1.20 and the 100 children of P0 are choices.
  One batch, no replication.

## Build notes (for the amendments paragraph later)

Planned additions, all off by default: a setting for mixed kinds of male and one for the father rule; the
kind stored per male and written with each child's record; the last male whose food a female received;
an analysis script with the three tests; unit tests for the kind draw (founders two and two, the same in
both arms), the father rule (alive, fertile, received more than 0, no lookup of earlier givers, fallback to
nearest, order within a step), the counting of males and children, and the statistic with its zero-count
rule. A Codex review of code and tests
before any run, as for sections 11 to 14.
