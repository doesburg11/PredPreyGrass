# Pre-registration: does skill at getting food build up when newborn predators copy experienced ones? (2027-01-02)

Approved by the user on 2027-01-02 (the pre-registration and, once it is pushed, the run). One attempt. Predators have no genetic evolution
here (survival does select what is copied) and there is no cooperation, so **no level can be reached**. The bars were set after four pilots, described below; the run uses new worlds.

**Goal it serves.** Gene-culture coevolution, a means to cooperation among predators (who stand for humans). Culture can only
matter if there is something worth handing on. Earlier attempts copied a signal without meaning (Trials 8 and 9) or a place that
was already emptied (`social_learning_foraging`). A skill is not used up when others have it.

**Question.** Predators learn a little during life, and it dies with them. If every newborn copies the behaviour of an older
predator that survived, do predators get more food after ten generations than when what was learned is lost?

**World.** `eco_evolutionary_erl_coevolution`, preset `step1`, unchanged: 150 x 150 cells, prey that evolve and learn. 28 worlds
(seeds 2001-2028) are grown for 22,000 steps and saved.

**Predators.** The resident predators are replaced by the same number of test predators in the same places.
- In this world predators are normally **born as good hunters**, which leaves little to learn. Here they are born
  without skill: small random weights, like the first prey.
- They learn with the module's own rule: a move followed by more energy becomes more likely. The goal "more energy is good" is
  inborn and the same for all.
- *Fast* learning is ten times the world's own speed (rates 0.5 and 0.2); *own* is the world's own speed (0.05 and 0.02).
- A predator with enough energy pays for a birth and the birth is counted, but no young is placed.

**Chain.** Ten cohorts after each other, each living 200 steps in the same saved world. Every newborn of the next cohort copies
one randomly chosen predator that was still alive at step 200. If nobody is, the next cohort starts without skill.

| Arm | What the newborn copies | What it controls for |
| --- | --- | --- |
| Learned | the elder's behaviour as it is now | |
| Birth | the behaviour the same kind of survivor was *born* with | survivors may simply have been born better |
| Swapped | the elder's behaviour now, but everybody learned from the reward of a random recent step of another predator | learning also adds random change, from which survival can pick |
| Newborn | nothing | where it starts |

**Measure.** After the tenth cohort, predators with the copied behaviour are put in the saved world and live 150 steps with learning
off. Score: food eaten per predator (as energy gained), the dead included; a world mean below 0.01 counts as 0.01. Food comes from
prey killed by anybody and from carcasses, so this is skill at getting food. It is called *hunting* only if Learned also makes more kills
than Birth and than Swapped with fast learning (same test at 0.01). All arms of a world share the first newborns (per speed) and
the test's random seed.

**Tests** (world = unit; geometric mean of the ratio between arms, and a one-sided Wilcoxon signed-rank test on the log ratios at 0.01).
Learned must beat each of Birth, Swapped and Newborn, by a ratio of at least 1.25 with fast learning and 1.10 at the own speed.

**Verdict.**
- INVALID with fewer than 20 usable worlds (a world is usable if prey and predators both survive the 22,000 steps and at least 20 predators
  are left). An unfinished world, a crash or the time limit (3 hours, set when the job is started) also gives INVALID.
- GO, ALSO AT THE WORLD'S OWN LEARNING SPEED: all six comparisons are met.
- GO, ONLY WITH FASTER LEARNING: the three with fast learning are met. The speed is then set by hand, and a next
  step has to say why it would be that high.
- STOP otherwise, also if only the own speed passes. The line then ends.

GO means: propose a test in which willingness to copy is inherited and can spread or vanish. The user decides.

**Outside the verdict:** the effect after one cohort; births and survival; how strongly the networks chase prey and avoid obstacles;
the share of survivors; predators with the built-in rule as a ceiling.

**What the pilots showed** (12 worlds, seeds 901-912, all the same ones). Food per predator in 150 steps:

| | Learned | Birth | Swapped |
| --- | --- | --- | --- |
| Fast, after 1 cohort | 5.5 | 4.6 | 4.0 |
| Fast, after 10 | 12.0 | 6.5 | 5.8 |
| Own speed, after 10 | 8.2 | 6.7 | 6.3 |

This is the fourth pilot, made with the registered code; it met all six comparisons (ratios 1.86, 2.13, 2.91 and 1.26, 1.35, 2.01), and Learned
also made more kills. Newborns without copying 4.2, built-in hunters 20.2. Two changes were made because of the pilots:
- **The question.** It was first "does one life of learning help a newborn?". At the own speed that did next to nothing in the first pilot (4.73
  against 4.65), and in the later pilots one life gave a ratio of 1.09. It is now about ten generations.
- **The learning speed.** 0.5 was chosen from 0.05, 0.5, 1 and 2. At 2, copying after one life did harm.

The run therefore mostly tests whether the pilot result returns in new worlds.

**Forecast.** INVALID 3%. Fast learning passes 95%. Own speed passes too 82%. If GO: willingness to copy then spreads from rare ~55%;
level 1 for cooperation (helping that starts rare spreads, and lasts while cheaters keep arising) much later ~3%.

**Not shown either way.**
- That predators *would* copy: here copying is free, perfect, always possible, and laid down by us. Only survivors are copied.
- That culture helps predators that are born skilled, as they are in this world.
- That it beats evolution: with inherited behaviour selection could find the same skill.
- That the skill works in other worlds: a chain is taught and tested in the same saved world, from the same starting places (which copier gets which place is random).
- Anything about cooperation.

**Run.** `worlds.py`, then `run.py`; about 30 minutes in total on 30 cores. **Check halfway:** fast learning runs first. If one of its three
comparisons is not met, the verdict is STOP and the own speed is not run.

**Review before the run** (Codex, gpt-6.3-astra, 2027-01-02). Taken: a predator in Swapped could get its own reward, now only another's; food
is no longer called hunting without more kills; Newborn is now the same first newborns; unfinished worlds stop the run; rules for zero scores
and a check halfway; wording.

