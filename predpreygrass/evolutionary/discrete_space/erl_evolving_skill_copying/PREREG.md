# Pre-registration: does an inherited willingness to copy spread among predators? (2027-01-02)

Approved by the user on 2027-01-02 (the pre-registration and, once it is pushed, the run). One attempt. There is no cooperation here,
so **no level can be reached**. The bars were set after two pilots, described below.

**Goal it serves.** Gene-culture coevolution, a means to cooperation among predators (who stand for humans). In `erl_skill_copying`
hunting skill built up when newborns copied survivors, but the copying was laid down by us. Here it has to spread by selection, from a tenth of the predators.

**Question.** Some predators carry a gene that makes their young copy what the parent does now, learning included. The others' young are
born with the behaviour in their genes. Starting at 10%, does the gene spread?

**World.** The 25 saved worlds of `erl_skill_copying` (grown there with seeds 2001-2028; three died out), with their evolving and learning
prey. All have at least 20 predators. They were used there for another question; nothing has been run on them with young predators. The pilots used other worlds (901-912).

**Predators.** The resident predators are replaced by the same number of founders in the same places.
- Genes: the network a predator is born with (small random weights plus **a tenth** of the built-in hunting rule), and willing or not.
- Young are real: same energy needed, same cost and same place as in the world itself. One parent. The network genes mutate as in the world's own
  rule (each number with chance 5%, size 0.2); the willingness gene is passed on unchanged.
- A willing young copies its parent's present behaviour, with errors of the same chance and size as the mutations. So what
  the parent *learned* is handed on only by the willing. What is learned never enters the network genes.
- Everybody learns during life, with the world's own rule: *own* speed (0.05 and 0.02) or *fast*, ten times higher (0.5 and 0.2).
- Evolution can therefore find the skill too, in both kinds.

| Arm | What the willingness gene does | What it controls for |
| --- | --- | --- |
| Learned | the young copy the parent's present behaviour | |
| Neutral | nothing | how often chance, or being carried along by good genes, makes the gene common |
| Swapped | as Learned, but everybody learns from the reward of a random recent step of another predator | handing on changes that are not tied to one's own moves. All predators in it learn badly, so the ecology differs too; Neutral is the cleaner control |

**Run.** 5,000 steps (about 20 generations) per population; one per world and arm with fast learning, three at the own speed, where
chance matters more. The arms share founders, places, who is willing, and seeds.

**Measure.** Share of willing predators at step 5,000. If the predators died out, the share at the last look (every 250 steps) at which any lived;
so a dead population does not count as zero. A run also stops when the prey die out, and the share at that moment counts.
A population is called *collapsed* if its predators or its prey died out. Repeats are averaged within a world.

**Tests** (world = unit; mean difference in share, and a one-sided Wilcoxon signed-rank test at 0.01, scipy's defaults: worlds without a difference are dropped). Learned must exceed Neutral, and
Swapped, by at least 0.50 with fast learning and 0.15 at the own speed (smallest observed means, not bounds shown by the test). A speed passes if both are met and at most a
fifth of its Learned populations collapsed: a gene that spreads while its carriers die out does not count.

**Verdict.**
- INVALID with fewer than 20 worlds, if more than a fifth of the Neutral populations of a speed collapse, or if the job crashes or reaches
  its time limit (4 hours, set when it is started), whatever the result file then says.
- PASSED AT BOTH LEARNING SPEEDS.
- PASSED WITH FAST LEARNING ONLY. That speed is set by hand. It does not show that faster learning is *needed*.
- NOT MET WITH FAST LEARNING, OWN SPEED NOT TESTED, otherwise. That is no proof that the gene cannot spread. The line then ends.

**Check after a quarter of the runs:** fast learning runs first; if it does not pass, the own speed is not run. (Earlier than the
project's "halfway or later", because it is no look at partial data: the whole test with fast learning is finished then.)

**Outside the verdict:** the change from the share at the start; collapses in Swapped; predator numbers; how strongly genes and behaviour chase prey, for both kinds.

**What the pilots showed.**
- *Survival* (3 worlds, 5,000 steps). Predators born with no skill at all died out in 10 of 12 runs; the other two were with fast learning and everybody
  copying. With a tenth of the hunting rule all 12 survived. So a tenth was chosen.
- *Spreading* (12 worlds, one run each, this design). Mean final share, from 10%:

| | Learned | Neutral | Swapped |
| --- | --- | --- | --- |
| Fast | 0.90 | 0.07 | 0.00 |
| Own speed | 0.42 | 0.08 | 0.09 |

With Swapped and fast learning the predators died out in 3 of 12 worlds. The run therefore mostly tests whether the pilot result returns in other worlds.

**Forecast.** INVALID 3%. Fast passes 96%. Own speed passes too 88%. Level 1 for cooperation (helping that starts rare spreads, and lasts while
cheaters keep arising) much later ~3%.

**Changed from the proposal.** A young copies its parent, not a random elder: the parent is next to it at birth, so nobody needs to sense anything
far away. One parent instead of two, so that Learned and Neutral differ in one thing only.

**Not shown either way.**
- That copying *others than the parent* spreads. Copying the parent comes close to inheriting what was learned.
- That willingness spreads from a single mutant (it starts at 10%), or that it stays when unwilling ones keep arising.
- That it would spread if copying cost something: here it is free, though with errors.
- That it would spread among predators born skilled, as they normally are in this world.
- Anything about cooperation.

**Review before the run** (Codex, gpt-6.3-astra, 2027-01-02). Taken: Learned populations that collapse now count against passing; prey dying out is
registered; the real share at the start is recorded; verdict names claim no more than the tests; time limit and wording. It saw no advantage for the gene built into the code.
