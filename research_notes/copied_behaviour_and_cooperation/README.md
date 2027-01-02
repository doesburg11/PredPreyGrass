# Could copied behaviour carry cooperation in PredPreyGrass? A paper check (2027-01-02)

**Paper note with a small sum (`check.py`) on results already stored; no animals were simulated.** Asked for by the user on 2027-01-02, as an
exception to the stop on new cooperation lines, for this note only.

## Conclusion: no design ready to test

- **Copying is a channel, not a reason to help.** In [`erl_evolving_skill_copying`](../../predpreygrass/evolutionary/discrete_space/erl_evolving_skill_copying/RESULTS.md) a gene for copying the parent spread, because what
  was copied fed the copier. Help feeds somebody else. Copying the parent passes it on much as genes do, and learning during life works against it: a move that costs energy
  becomes less likely.
- **The gifts we measured stay too small.** They were worth 1 to 5 times their cost. The one model in which copying your partner protected help needed far more: it passed at 43 times, just missed at 26 and mostly failed at 13.
- **One idea is made possible by culture itself: teaching.** A skill is not used up when it is shared, so a short lesson could be worth much more than it costs. But nothing shows that
  the group would gain: better hunters were not followed by more predators. At the world's own learning speed there was no clear difference, with fast learning there were 23% fewer. So part of what a pupil
  gains may come at the cost of others; that was not measured. Teaching itself was never tested.

## What the culture runs add

| Found on 2027-01-02 | What it means for help |
| --- | --- |
| Learned skill builds up over generations when it is copied | copied behaviour can hold something valuable |
| A gene for copying the parent spreads from 10% | the channel can evolve, for behaviour that pays the copier |
| One life of learning adds little: at the world's own speed, copying a survivor gave 21% more food than copying nothing, but only 5% more (not shown to differ from 0) than copying what it was born with | the first teachers have little to teach |
| More skill was not followed by more predators (looked at afterwards, not registered) | no sign that skill alone helps the group |

## Five ways in which copied behaviour could carry help

| Young or adults copy... | Needed | In PredPreyGrass | Verdict |
| --- | --- | --- | --- |
| **their parent** | as with genes: relatives must meet, and help must be worth about 3 times its cost, or about 9 times when relatives also compete for the same prey ([sums](../kin_help_that_saves_energy/README.md)) | kin gifts worth 1.0-2.9 times; learning also works against giving | no |
| **the one they interact with** | help worth far more than its cost: in EvolvedCooperation `evolving_willingness_to_copy` 43 times passed, 26 just missed, 13 was mostly lost | gifts worth 1.0-5.1 times ([table](../benefit_needed_vs_found/README.md)) | no |
| **whoever does best** | groups that differ and compete; inside a mixed group the cheater does best | no such groups; the one route tried in a grid model mostly rewarded paying the cost itself ([closed](../why_arising_fails/README.md)) | no |
| **the majority** | cooperation already common, or punishment and groups that replace each other | neither ([note](../conformity_and_cooperation/README.md)) | no |
| **one leader or teacher per group** | Lehmann & Feldman (2008): help can then evolve in groups of any size | no groups and no leaders; both would be our rule | no |

In the second row the numbers come from a lattice in which costs and benefits are set by hand, so the comparison is rough.

## The new idea: teaching as the help

The teacher gives up hunting time, the pupil keeps the skill for life. An [earlier note](../targeted_produced_help/README.md) dropped teaching because there were no numbers: now there are some.

**The sum.** In `erl_skill_copying` we know the food of newborns who copied nothing and of those who copied. What a pupil gains in its first 150 steps, against the food a teacher misses per step,
gives the longest lesson that is still worth it. Two simplifications pull in opposite
directions: gains after step 150 are left out (too strict), and every lesson works completely (too generous). Food stands in for births, and the two bars belong to neighbours within 3 cells; the
bar for other pairs, such as parent and young, differs.

| Teacher knows | Learning speed | Pupil gains | Longest lesson, help worth 3.3 times its cost | 8.8 times (relatives compete) |
| --- | --- | --- | --- | --- |
| one life of learning | own | 0.8 | 7.9 steps | 3.0 steps |
| ten lives handed on | own | 4.2 | 24.4 steps | 9.1 steps |
| one life | fast | 0.9 | 8.7 steps | 3.3 steps |
| ten lives | fast | 7.9 | 30.7 steps | 11.5 steps |

So with a short lesson, teaching could be worth more than any gift we measured. Four things stand in the way:

1. **No gain to the group is shown** (entry checks 2 and 3). The runs compared populations in which copying *could* spread with populations in which the gene did nothing, not teaching
   itself. And fewer predators at one moment is not the same as fewer births or less food. So this is an open question with a discouraging first sign, not a negative result.
2. **We would set the cost.** How long a lesson takes does not follow from this world. The kin line may only be reopened with values that come from the ecology.
3. **Why teach, if the young can watch for free?** Fogarty, Strimling & Laland (2011) find that teaching is not favoured where a skill is easily copied or learned alone, nor where it is so hard that teachers
   seldom have it. In our runs copying is free. Knowledge that builds up over generations makes teaching easier to evolve in their model. Theirs is an
   endless, well-mixed population in which pupils do not compete with the teacher's relatives.
4. **No protection.** A pupil is taught once or a few times, so a cheater, who learns but does not teach, cannot be refused often. Teaching only one's own young avoids that, but is parental care.

**Two variants that would change the sum** (named by the Codex review)**.** *One lesson for several pupils* adds their gains together, but pupils further away are less related, and a cheater can simply
listen in. *A skill that lowers upkeep* instead of raising the catch could let the same prey feed more predators; no such skill exists in this world, so its size would be set by us. Neither is shown to
pay, or to withstand cheaters.

**Where the group could gain.** Predators born with *no* skill at all died out. When all copied their parent, two of three populations survived with fast learning, and none of three at the world's
own speed. There, handing on skill may decide whether a population exists. But that is three worlds, a learning speed set by hand, and copying that costs nothing.

## Entry checks for teaching

| Check | | Why |
| --- | --- | --- |
| 1. Cheating pays | likely | the cheater learns and saves the lesson; not measured |
| 2. Benefit from the ecology, rare and common | **not shown** | little to teach at the start; the lesson would be our rule |
| 3. More food, not moved food | **not shown** | the skilled catch more each, but were not more in number |
| 4. Protection acts many times per life | **no** | few lessons |
| 5. Strict at least as good as lenient | unknown | |
| 6. Evolving traits in the first screen | not done | |
| 7. Protection recovers | unknown | |
| 8. Control loses cooperation | unknown | |
| 9. Refusing pays the refuser | likely | it saves the lesson |
| 10. Cost counted in births | unknown | the lesson's length would be set by us |
| 11. Spreads while rare | unknown | relatedness was not measured in this world; in another discrete world 0.24-0.28 among direct neighbours and 0.16-0.19 within 4 cells, where a grid model needed about 0.3 |

## What it means

- **No design is ready**, and new cooperation lines stay stopped. This is not proof that teaching, or copied behaviour in general, cannot carry cooperation.
- **Follow-up (2027-01-02):** [teaching when knowledge opens up new food](../teaching_opens_food/README.md). More food alone does not protect the teacher; choosing pupils might, with many small lessons.
- **What would change this:** a world in which more skill means *more predators*, for example because skilled predators reach food that is otherwise lost, or need less. That is a question about the food, not about copying.
  Earlier searches for such food (joint harvest, rotting meat) did not pass.
- **Forecast against outcome.** "The note finds a design worth testing" was given about 10%. Outcome: no.
- **Review** (Codex, gpt-6.2-sol): the sums are right, and it supports keeping the hunting-skill line closed. Taken over: several "no"s are now "not shown" or "unknown", the two variants above, and the limits of the sum.

## Sources

| Source | Read |
| --- | --- |
| Fogarty, Strimling & Laland 2011, The evolution of teaching, *Evolution* 65:2760-2770 ([PDF](https://lalandlab.wp.st-andrews.ac.uk/files/2015/08/Publication169.pdf)) | model and main results; not the supplement |
| Lehmann & Feldman 2008, *Theor. Popul. Biol.* 73:506-516 ([record](https://ideas.repec.org/a/eee/thpobi/v73y2008i4p506-516.html)) | **abstract only** |
| Lehmann, Feldman & Foster 2008, Cultural transmission can inhibit the evolution of altruistic helping, *Am. Nat.* 172 ([record](https://www.journals.uchicago.edu/doi/10.1086/587851)) | **search summary of the abstract only.** It reports that culture can strengthen selection for helping when it acts through births, and weaken it when people copy whoever earns more |

The other numbers come from the modules and notes that are linked.

```bash
python research_notes/copied_behaviour_and_cooperation/check.py   # needs numpy; a few seconds
```
