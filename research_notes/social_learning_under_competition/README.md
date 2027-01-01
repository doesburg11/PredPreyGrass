# When does copying others pay if food is contested? Smolla et al. 2015 against our foraging measurement (2027-01-01)

**Paper note: nothing was simulated.** Asked for by the user on 2027-01-01, after the first measurement of copying *where to hunt* in
PredPreyGrass ended in STOP.

**Conclusion: no new design.** The user decided the same day to stop reading on copying *where to hunt*.

- The paper offers a plausible reason for half of our result. Copying leads you to places where others already are, so you have to share. That is
  consistent with our kill sites, where there were 1.6 times as many predators as elsewhere.
- It does not explain the other half. Our kill sites were **poorer** in food (0.82 of an average place). In the paper hunting
  never empties a place, so it cannot produce that.
- Both point the same way for this kind of copying in PredPreyGrass: it should not pay.

## The paper

Smolla, Gilman, Galla & Shultz 2015, "Competition for resources can explain patterns of social and individual learning in nature",
*Proc. R. Soc. B* 282:20151405.

**Model.** 100 foragers and 100 patches. A patch has a value, which changes now and then to a new random one. Each round a forager
either learns about a patch (chance 0.2) or visits the best patch it knows.
- An *individual learner* looks at a random patch.
- A *social learner* looks at the patch of a random forager that is feeding. So it does not pick the most successful one.
- Foragers on one patch share it. At the standard strength of competition each gets the value divided by their number.
- Both kinds learn equally accurate values. The only drawback of copying is that somebody is already there.
- The kind of learning is inherited, and foragers that collect more have more offspring.

**Results.**

| Situation | Outcome |
| --- | --- |
| No competition | social learners replace individual learners |
| Competition, patches about equally rich | mostly individual learning |
| Competition, a few very rich patches, slow change | social learning common |
| Competition, fast change | mostly individual learning |

With competition each kind does better when it is rare, so they stay side by side. Social learning always evolved beyond the level that
is best for the population. With full sharing, the average forager did best with no social learners at all.

Two later papers of the group keep this basis. In Smolla et al. 2019, with patches of very unequal value, social learning evolved where many foragers reproduce
and individual learning where only the most successful do; in the 2020 paper (*Proc. R. Soc. B*
287:20192770) foragers can divide into more and less social learners.

## Against our measurement

Our measurement: [`social_learning_foraging`](../../predpreygrass/evolutionary/discrete_space/social_learning_foraging/RESULTS.md), 22 worlds. No predator
copied; we measured the place where another predator had just caught prey, at the moment a searching predator could arrive.

| | Smolla's model | PredPreyGrass, as measured | For copying |
| --- | --- | --- | --- |
| Others at the copied place | always at least one | 1.6 times as many predators as at places equally far away | against |
| Sharing | value divided by the number present | what one predator eats is gone for the others: a carcass holds three bites, open to anyone. Taken as full sharing below (not measured) | against |
| Does feeding empty the place? | **no**; values are refilled every round | food around kill sites 0.71 after 5 steps, 0.62 after 100, 0.82 after 800 | against |
| Differences between places | small to very large, set by hand | moderate: 0.89 kills per 50 steps with much food around, 0.58 with little | unclear; not measured as in the paper |
| Speed of change | set by hand | slow: the shortage outlasts a predator's average life (291 steps) | see below |
| Distance and travel | none | typically 10 steps | against |
| What the copier sees | what a random feeding forager collects | that a kill was made there | different question |

**What the paper offers a reason for: crowding.** With full sharing, even a place with average food would have been a poor tip at 1.6 times the rivals. As a
rough figure, food per predator at our kill sites was about **half** that at an average place (0.82 / 1.57 = 0.52; about 0.65 if the
newcomer counts itself, assuming about 0.85 predators around an average place). This is a sum made after the fact from averages, not a measurement.

**What it does not explain: the shortage itself.** In the paper slow change helps copying, because good places stay good. In our world the
slow thing is the *recovery of a place that has been hunted*. Slow change then works against copying. Our pattern is consistent with predators
thinning out the prey where they hunt; the measurement did not isolate that.

## What this means for our earlier work

- **Our bar was too easy on copying.** The registered bar asked for 1.25 times the food of an average place and ignored rivals. With 1.3 to 1.6
  times the predators, and if they share fully, a tip would need roughly 1.3 to 1.6 times the food to break even. The verdict (0.82, STOP) does not change.
  **For any later test: measure food per predator, not food.**
- **Our small screen had another kind of competition.** In EvolvedCooperation
  [`social_learning_screen`](https://github.com/doesburg11/EvolvedCooperation/blob/main/ecological_models/social_learning_screen/RESULTS.md), copying *what* to eat paid in 16 of 18 settings. Everybody there
  lives on one fixed flow of food, split equally, so there is competition. But it is the same for all: eating what another eats does not put you in
  a more crowded spot. In this paper copying does exactly that. So the screen's result stands for knowledge about *what*, not about *where*.
- **The difference that matters is what is copied.** A tip about a place loses value when more use it; a skill, or knowing which food is good, loses less, as long as that
  food does not run short. In PredPreyGrass what each food yields is fixed
  ([registration of our measurement](../../predpreygrass/evolutionary/discrete_space/social_learning_foraging/PREREG.md)), so at present there is nothing of that second kind to keep track of.

## Is there a design in it?

| Idea | Judgement |
| --- | --- |
| Copy where others hunt, in a world with a few rich, lasting patches | No. The world would be built so that copying pays. That repeats the paper and changes the ecology by hand. |
| Avoid others' recent kill sites | The paper has nothing on it: its foragers never avoid anyone. The user closed this line; the earlier estimate of ~15% stands. |
| Copy *how* to hunt | Fits the paper's favourable case, but the paper does not test it, and it needs predators that learn a skill within life. Not proposed. |

**For cooperation:** none of this is a route to a level. The authors leave out foraging in which others make a patch *better*. That is the
case that matters for this project (hunts that need two), and there joining others is mutual benefit, without a dilemma, as in `deer_stag_hunt`.

## Prediction and outcome

| | Predicted | Outcome |
| --- | --- | --- |
| The paper explains our result | ~50% | half: a plausible reason for the crowding side, none for the shortage |
| If so, it leads to a design worth testing | ~15% | no |

## Second opinion

Codex (gpt-reserve) checked the note. Taken over: softer wording on causes, the result of the 2019 paper, and that the sums per predator are not measurements. Not
taken over: that equal accuracy of both kinds of learning is unsupported; the 2015 paper says so ("equally accurate information").

## Limits


- The 2015 paper was read through an automated reader that returned its text; the figures, the collection formula and the supplement were not
  seen. The division by the number present was checked in the 2019 paper, which builds on the same model and states that pay-offs
  refill every round. In the 2015 text no sentence says that feeding lowers a patch's value.
- "Mostly" and "common" in the results table are the authors' words; their text gives no shares.
- Nothing here tests the explanation in our world. Crowding and shortage were measured side by side, not separated.

## Sources

- Smolla et al. 2015: <https://pmc.ncbi.nlm.nih.gov/articles/PMC4614750/>, doi 10.1098/rspb.2015.1405
- "Reproductive skew affects social information use" (2019, *R. Soc. Open Sci.*, doi 10.1098/rsos.182084): <https://pmc.ncbi.nlm.nih.gov/articles/PMC6689588/>
- "Competition for resources can promote the divergence of social learning phenotypes" (2020): <https://pmc.ncbi.nlm.nih.gov/articles/PMC7062025/>, doi 10.1098/rspb.2019.2770
