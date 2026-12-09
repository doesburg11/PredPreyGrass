# Pair bonding, step 3: does a mother's rule of returning to a nearby provider pay her, and do both traits spread when inherited? (draft 2026-12-09)

**Status: draft for the user, not agreed. Nothing is built or run.** Revised once after a Codex review of
the draft (gpt-6.1-sol, medium): the theory screen is now marked as an illustration, the measures and the
rules of part 3b were made exact, and the wording of the verdicts was narrowed. Decided by the user on 2026-12-09: in
step 3 the mother has to be near the male who fed her. The rest of this text is a proposal. It has two
parts with a hard stop between them: 3a, a screen without heredity (about half an hour of compute), and 3b,
the heritable traits, built only if 3a passes. When agreed, the text moves into [RESULTS.md](RESULTS.md) as
section 16.

## Why two parts

Step 2 (section 15) passed: with providers and keepers mixed, providers fathered more children that grew up,
and more so when the male who last fed a mother fathered her next child. Two things in it were imposed and
are changed here.

1. **The rule worked at any distance.** Now the remembered male must be near her when she conceives. That is
   a new ingredient, and it is tested on its own first.
2. **The rule held for every female of an arm.** For a rule to spread by inheritance, a female that follows
   it must do better than a female in the same population that does not. Step 2 could not measure that.

A calculation from step 2's data says the second point is in doubt, and the draft is built around it.

**An illustrative calculation from step 2's numbers (2026-12-09, no new run).** It is not an estimate of
the mothers' advantage: it compares two arms and uses differences between kinds of father that were
observed, not tested.

- *The male trait.* Providers led under the nearest rule as well (1.68 times the children per male), and at
  equal numbers of both kinds they had no fewer conceptions per male than keepers (2.23 against 1.97). Each
  child has one certain father, so a provider feeds his own children. This suggests, and does not show, that
  a heritable provider trait spreads without any rule of the mothers: step 2 measured the lead at an equal
  mix only, not when providers are rare or nearly all. If it does spread in every arm, that is the evolution
  of paternal care, and it does not show that pair bonding is needed for it.
- *The female trait.* What a mother can gain by returning is a larger share of provider fathers for her
  later children, whose children are fed. Under the any-distance rule the share of conceptions with a
  provider father was 60.4% against 53.5% under the nearest rule (among second and later children: 66.3%
  against 55.9%), and 54% of providers' children with a known fate grew up against 38% of keepers'. Holding
  the number of conceptions and those two rates fixed, that is about 0.069 x 0.16 = 0.011 more children that
  grow up per conception, on about 0.46: **an advantage of 2 to 3%**. Against it: per conception, children
  with unresolved fates included, 43.6% grew up in the returns arm and 43.8% in the nearest arm, so across
  the arms no gain was seen. The nearness requirement can only reduce how often the rule changes the father.
  The advantage needs both kinds of male to be present.

So the working expectation, which may be wrong, is: providers spread in every arm, and the mothers' rule
stays close to neutral. Part 3a measures the mothers' advantage directly and cheaply before any heredity is
built. A failure of 3a would mean that no advantage of the rule to a mother was found in this world, and the
line goes back to the user (see "If 3a fails" for what could be changed).

## Part 3a: a screen without heredity

### World

As in section 15: `SEXES`, carrying mothers at 85% speed, frozen BE-01 policies, providers and keepers among
the males exactly as there (not inherited; two of four founding males, sons a fair draw). Two additions,
both off by default.

**Two kinds of female**, for life, not inherited: a **returner** or a **non-returner**. Two of the four
founding females, drawn at random from a random stream of its own, are returners; a daughter's kind is a
fair draw at conception from that stream.

**Who the father is.**

- For a non-returner: the nearest fertile male when she conceives, as in sections 11 to 14.
- For a returner: the male who most recently handed her food that she received (more than 0), if he is
  alive, fertile and **within 100 units of her** at that moment (the hand-over range; distance as the
  environment measures it). Otherwise the nearest fertile male. All other details as in section 15: one
  remembered male, no expiry, not used up, no lookup of earlier givers, a hand-over earlier in the same
  step counts, the later giver in the environment's order is remembered.

Nobody moves differently: the override that sends a loaded provider to the mother is section 13's, and
mothers move by their frozen policy. "Near" is therefore decided by where the policies and that override
happen to put them.

### Run

One arm, 6,000 episodes, new seeds 30000-35999, one batch. There is no second arm: the comparison is between
the two kinds of female, and of male, within the same episodes.

### What is measured

Within an episode, as in section 15: a child still dependent when the episode ends is unresolved, not grown
up.

- A female **counts** once, from the first step in which she could conceive by age (alive, mature, not
  post-fertile); a male as in section 15.
- **The mothers' lead:** F = (children of returners that reach independence / returners that count) /
  (the same for non-returners), from sums over all episodes.
- **The provider lead:** R as in section 15, over all mothers.
- **The mechanism:** D = the share of provider fathers among second and later conceptions of returners,
  minus the same share for non-returners. A conception is second or later when the same mother conceived
  before in that episode. Each share is provider-fathered conceptions over all such conceptions of that kind
  of female, summed over episodes, whatever the child's fate. D is weighted by conception, so it can also
  move with which mothers have many children.

Intervals: 95% bootstrap, percentile method, 10,000 resamples, random seed 0. The unit is the episode: one
resample draws 6,000 episodes with replacement and recomputes every sum for both kinds from them. A
measure that cannot be computed in the data or in any resample makes its test "not answered"; nothing is
dropped or added.

### Tests, set before the run

- **A0 (enough to measure):** each kind of female and each kind of male has at least 1,000 children that
  reach independence, and each kind of female at least 1,000 second and later conceptions. A floor on the
  number of events, not a guarantee of power.
- **A1 (returners conceive more often with providers):** the interval of D lies above 0.
- **A2 (returning pays the mother):** F is at least 1.02 and its interval lies above 1.
- **A3 (providers still lead):** R is at least 1.20 and its interval lies above 1.

**Verdict of 3a: passed only if A0, A1, A2 and A3 hold; "not answered" if A0 fails or a test cannot be
computed; "not passed" otherwise.** If A1 holds and A2 does not, the report reads: returners conceive more
often with providers; a gain in children was not established. The bar of 1.02 is low on purpose: it is
about the size of the illustrative calculation. With about 20,000 children that grow up per kind of female,
a rough count-based guess puts the interval of F near 0.02 on each side (not verified; episodes vary), so
an advantage of 2% may well go undetected. That is accepted as the agreed stop; it would not show that so
small an advantage could not move a trait over many generations.

F is the output of a female within an episode. It can differ between the kinds through the number of
conceptions, through the share of children that grow up, and through how long a female is fertile within
the episode, not only through the fathers she ends up with. The kinds are assigned at random, so the
comparison is fair, but A2 alone does not say by which of these routes.

Reported and not tested, as explanation and not as further gates: per kind of female, and for founders and
later-born females separately, the conceptions per counted female, the children that grow up per
conception, the steps in which she could conceive, and the unresolved children. Also: the share of returners' conceptions in which the remembered male was alive and
fertile but farther than 100 units; the share in which the father was not the nearest male; children per
episode; episodes in which both species last; everything
reported in section 15.2.

### After the verdict of 3a: hard stop either way

- **Passed:** part 3b is built as written below, after the user confirms.
- **Not passed or not answered:** part 3b is not built. No other range, share of kinds, bar or seed set is
  tried.

### If 3a fails: what could be changed (the user's choice, nothing here is planned)

The theory screen points at the reason: providing costs a male no matings here, so providers win without
any help from mothers, and mothers have little to choose. Ways to make the choice matter, each a new step
with its own registration:

- a male's dilemma as in Gavrilets (2012): children of one litter can have other fathers than the provider;
- a cost of providing in matings: a male that walks food home is not available as nearest male elsewhere
  (this is already in the world, and step 2 showed it does not outweigh the gain);
- courtship feeding: giving before a first child, so that a mother can choose before she has conceived.

## Part 3b: heritable traits (only after 3a passes and the user confirms)

### Genes

Every predator carries three genes, each with two forms: **male kind** (provider or keeper, expressed in
males), **mother's rule** (returner or non-returner, expressed in females) and a **marker** (expressed in
nobody). A child takes each gene from its mother or its father with probability 1/2, each gene on its own,
and each gene then changes to its other form with probability 0.01 (at conception only; a founder takes
genes over unchanged). Behaviour is as in 3a; policies stay
frozen, so nothing is learned.

### Rounds

An episode holds only a few generations, so the population is carried over rounds.

- A round is 60 episodes of 8 founders (4 females, 4 males), as in 3a.
- Round 1: each founder's genes are drawn independently: provider with probability 0.10, returner with
  probability 0.10, the marker's first form with probability 0.50.
- Round n + 1: each of the 480 founders takes the genes of one child, of its own sex, drawn at random with
  replacement from all children that reached independence in the episodes of round n, whether or not they
  were still alive at the end of their episode and whether or not they had children themselves. Ages and
  places of founders are drawn as the environment does it.
- 30 rounds. A run stops early, as failed, if a round yields no independent child of one sex.
- Seeds: run k (0 to 4) plays episode e (0 to 59) of round n (1 to 30) with seed 40000 + 10000 k + 100 (n - 1)
  + e, the same in both arms. The draws of founders' genes use a random stream of their own, seeded with
  (k, n), also the same in both arms.
- **Frequency of a gene at round n:** its share among the 480 founders of round n, females and males
  together (every founder carries every gene).

This is one particular way of joining episodes into generations, and it is itself a form of selection: a
child counts as soon as it is independent, so early births count for more, and a mother and her grown
daughter can both be drawn from. Drawing founders adds drift; it does not shift a frequency on average.

### Arms

Five runs per arm, the same seeds in both arms.

| Arm | Mother's rule gene | Role |
|---|---|---|
| tie | expressed: returners use the near-return rule | tested |
| no tie | carried and inherited, not expressed: every female takes the nearest male | unexpressed control |

### Tests, set before the runs

Frequencies are those of round 31 (founders drawn after round 30; they are drawn and not played). A run
that failed (no child of one sex) does not meet B1, and its seed pair counts against B2 and B3; with any
failed run B2 is not met.

- **B1 (providers spread from rare):** the provider frequency is at least 0.80 in at least 4 of 5 runs of
  the tie arm.
- **B2 (the mothers' rule spreads):** the returner frequency in the tie arm is higher than in the no-tie
  arm in 5 of 5 seed pairs, and by at least 0.15 on average. In the no-tie arm the gene is not expressed;
  it still drifts, is pushed toward 0.5 by mutation, and can rise or fall along with families that do well
  for other reasons. The comparison removes what the two arms share of that, not all of it.
- **B3 (the tie helps providers):** the round in which the provider frequency first reaches 0.50 is earlier
  in the tie arm than in the no-tie arm in at least 4 of 5 seed pairs. A run that never reaches 0.50 counts
  as later than any run that does; equal rounds, or two runs that never reach it, count as not earlier.

**Verdict of 3b: "met: both inherited traits rose under these rules" only if B1 and B2 hold.** That would
support, and not prove, selection on the mothers' rule; it would not show a lasting tie between one male
and one female, which is not measured here. B1 alone reads: the provider trait spread; the mothers' rule
did not. B3 is reported with the verdict and does not decide it. The marker's
frequency is reported per run as a check on drift.

**Check at round 10, with a kill rule.** All runs stop, and the verdict is "stopped by the futility rule",
if in the frequencies of round 11 (founders drawn after round 10) either
(a) the provider frequency is below 0.10 in all five runs of the tie arm, or (b) it is above 0.95 in all ten
runs and the mean returner frequency of the tie arm is less than 0.05 above that of the no-tie arm. Under
(b) few keepers are left for mothers to avoid. The rule is a decision about compute made in advance, not a
claim that the traits could not have moved later.

Compute: about 3.5 hours for the ten runs, if they are run one after another on this machine.

### After the verdict of 3b: hard stop either way

No other starting frequencies, mutation rate, round size or number of rounds is tried to change a verdict.

## Limits known in advance

- **Still a rule, not a behaviour.** Nearness is required, but nobody steers toward anybody except the
  loaded provider by section 13's override. Whether mothers and males would learn to stay together is not
  asked.
- **Paternity is certain,** so this is not Gavrilets' problem (see the theory screen). A pass would be
  about a mother choosing providers, not about a male securing paternity.
- **In 3a the kinds are random and equally common;** F is measured at that mix only.
- **In 3b selection is on children that grow up within one episode,** carried over rounds by drawing
  founders from them. That is one way of joining episodes into generations; it leaves out children still
  dependent at the end, and it mixes the whole population each round, so no local structure survives.
- **The marker and the no-tie arm show drift only for this round size.** Five runs per arm is few.
- Fixed policies trained without sexes, children, handicap or giving. The ranges (100), the handicap
  (0.85), the bars and the starting frequencies are choices. 3a is one batch.
- Step 1 (the Gavrilets rebuild) was not met in full, and step 2 was one batch that has not been repeated;
  3a repeats its provider lead on new seeds in a changed world (A3), which is not an exact replication.

## Build notes

Planned, all off by default: a setting for the two kinds of female and one for the range of the return
rule; the female's kind per animal and in the child's record; the count of females that could conceive; the
distance to the remembered male at each conception; an analysis script for A0 to A3. For 3b, later: genes
per animal and per child, founders with given genes, a script that plays rounds. Unit tests and a Codex
review before any run, as for section 15.
