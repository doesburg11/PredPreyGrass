# Can copying a hunting partner make cooperation arise, and last? Borofsky, Feldman & Ram against PredPreyGrass (2027-01-01)

**Paper note with a small sum on paper (`check.py`); no animals were simulated.** Asked for by the user on 2027-01-01.

**Conclusion**

- **Arises: yes, in the paper's model.** Rare group hunters cannot spread if behaviour comes from parents only and hunters meet at random. They can if siblings hunt together, or if hunters copy each other *just before they
  hunt together*, because copying turns a lone cooperator and a stranger into a pair.
- **Lasts against cheaters: the paper does not ask.** Nobody in it can eat from a kill without helping. Next to a cooperator,
  cooperating pays best, so it is a problem of finding a partner, not of free riding.
- **With a free rider added (our sum):** copying can then protect cooperation, if hunters copy their own hunting group often. The protection is much weaker, and often gone,
  against **cheaters who never copy**, and among them a rare cooperator cannot spread at all.
- **PredPreyGrass: no-go for now.** Predators there do not copy each other. The rule would have to be added by hand, and it would itself make the
  hunters in a group alike.

## Sources

| Source | Read |
| --- | --- |
| Borofsky, Feldman & Ram, preprint 2022 ([v2](https://www.biorxiv.org/content/10.1101/2022.12.14.520505v2)) | main text with equations; appendices not |
| Chapter 3 of Borofsky's dissertation (Stanford 2023, [open](https://purl.stanford.edu/gw246cg7615)), which has the later model with siblings | model, main results and discussion; appendices not |
| The published version, *Theor. Popul. Biol.* 156:12-21 (2024) | **abstract only** (paywall). It describes the same model as the dissertation; details may differ |
| Cohen, Lewin-Epstein, Feldman & Ram 2021, *Proc. R. Soc. B* 288:20203162 ([open](https://pmc.ncbi.nlm.nih.gov/articles/PMC8150029)) | main text; most equations did not load, those used here are also written out in its text |

## The model

- A predator hunts small prey alone, or big prey together. It takes its behaviour from its parent.
- Then it meets one other predator. With chance α the two are alike beyond chance: because they are siblings (chance ρ), or because one copies the other (chance H). Who copies whom is
  a coin flip, **not** who eats better. So α = ρ + H(1 − ρ), and copying alone does not change the number of cooperators.
- Then they hunt. Two cooperators share big prey, B/2 each. A cooperator with a solitary hunter gets nothing. A solitary hunter gets b.
- Both prey grow back and can be depleted. The population is infinite, without chance; the number of predators is fixed.

## Results of the paper

| Question | Answer |
| --- | --- |
| Can rare group hunters spread without copying or siblings? | never, however good big prey is |
| And with them? | yes, if α·B/2 > b(1 − d), where d is how far solitary hunters deplete small prey |
| Is group hunting safe once everybody does it? | yes, if (B/2)(1 − D) > b, where D is how far big prey is depleted. Copying plays no part in this |
| Does more copying evolve? | yes, a rare tendency to copy more spreads where both behaviours live side by side in a stable balance |

(The preprint's text explains the first condition with the wrong depletion rate; the formula and the dissertation have the right one.)

Siblings alone are not enough at the very start, the authors note: the first inventor has no sibling that does the same, unless others learn from it.

## With a dilemma: Cohen et al. 2021

Here helping costs the helper c and gives the partner b. With chance α you copy the one you play with, otherwise a random individual; copying succeeds with chance T. When
both behaviours are copied equally easily, cooperation spreads from any start if

c < b · αT / (1 − T)

So copying your own partner works like relatedness. (Rebuilt 2027-01-02 in EvolvedCooperation `ecological_models/copying_your_partner`: replicated, all five checks passed. With inherited willingness to copy, `ecological_models/evolving_willingness_to_copy`, helping also held against cheaters who never copy: level 1 in one setting (line closed by the user 2027-01-02), where help costs 2.3% of what it gives; births must be local.) Two warnings in the same paper:

- **Without that link (α = 0) the benefit of cooperation does not help it at all.** Copying random others is therefore the natural control.
- **The link is selected away.** When cooperators and defectors live side by side, individuals who copy their partner less do better, and cooperation declines. In the hunting model
  the opposite happened: more copying evolved. One plausible reason is that nobody there gains from a partner's help without helping.

## Our sum: the hunt with a free rider

`check.py` widens the paper's hunt to groups of 2, 3, 4 or 6. One member is the demonstrator, and each other member copies it with chance H. Two cooperators are enough for a kill. A
cheater hunts small prey (worth w, when a full share of big prey is 1) **and** gets φ times a hunter's portion of a kill it is near. No prey is depleted: that
helps cooperation once it is common and hinders it while it is rare. For pairs the sum gives the paper's two conditions, and for all sizes the direction for rare cooperators and rare ordinary
cheaters agrees with a full step-by-step calculation (5,992 comparisons).

The lowest copying chance H that is needed, in groups of 4:

| Small prey w | Cheater's portion φ | Does a lone cheater gain by cheating, without copying? | To spread from rare among ordinary cheaters | To keep cheaters out | To keep out cheaters who never copy |
| --- | --- | --- | --- | --- | --- |
| 0.2 | up to 0.7 | no | 0.07-0.12 | 0 | 0 |
| 0.2 | 1.0 | **yes** | 0.14 | 0.33 | 0.71 |
| 0.5 | up to 0.3 | no | 0.21-0.27 | 0 | 0 |
| 0.5 | 0.5 | **yes** | 0.31 | 0.29 | 0.54 |
| 0.5 | 0.7 | **yes** | 0.35 | 0.46 | **not possible** |
| 0.5 | 1.0 | **yes** | 0.40 | 0.57 | **not possible** |

- **Where cheaters get little, cheating does not pay**, and only the start is a problem.
- **Gaining by cheating is not yet the project's full dilemma.** That also asks that the cheater eats more than its partners in the same group. With one cheater at a kill this needs φ above
  0.56 (w = 0.5) or 0.81 (w = 0.2). So the row with φ = 0.5 falls short of it; the rows with φ = 0.7 and 1.0 meet it.
- **Where cheating pays, copying your own hunting group can do both**: let cooperation spread from rare and keep ordinary cheaters out. On paper that is the shape of level 1 (cooperation arises
  from rare, and lasts while cheaters keep arising) with a dilemma. It is an invasion sum for one rare type in an infinite population, not a test.
- **The weak spot is the cheater who never copies.** It keeps cheating among cooperators, where an ordinary cheater would often be converted. And
  among such cheaters a rare cooperator wins nobody over, so it cannot spread at any H. Larger groups are
  harder to protect: with 6 hunters and φ = 1 no amount of copying keeps it out, also at w = 0.2.
- **If hunters copied whoever eats best**, this would get worse: inside a mixed group with a dilemma the cheater eats best. That was not calculated.

## Against PredPreyGrass

| | On paper | PredPreyGrass |
| --- | --- | --- |
| Do predators copy behaviour? | yes, by rule | no |
| The problem of the lone first cooperator | central | did not show in [`deer_stag_hunt`](../../predpreygrass/non_evolutionary/continuous_space/deer_stag_hunt/README.md): pairs learned to hunt deer without copying. One plausible reason is that all hunters there share one trained policy, so they all change together |
| When does cheating pay? | a lone cheater gains from φ of about 0.4 (w = 0.5) or 0.75 (w = 0.2) | in [`stag_hunt_bystander_share`](../../predpreygrass/evolutionary/discrete_space/stag_hunt_bystander_share/README.md) refusing began to pay when refusers got 30% of the prey, and cheaters spread from 50%. That share is split among all refusers, so it is not φ |
| How alike are hunters that meet? | where cheating pays: 0.20-0.45 needed for both halves in groups of 4, with ordinary cheaters (0.42-0.61, or impossible, to keep out cheaters who never copy) | relatedness measured in the base world: 0.03-0.04 within 200 (continuous), 0.24-0.28 among direct neighbours and 0.16-0.19 within 4 cells (discrete) |

The last row compares like with like only roughly: the sum is about hunters who hunt together, the measurement about predators who live near each other. Near neighbours in the discrete
world come close to the lower needs. The earlier kin line there closed because gifts were worth too little, which this does not change.

**Entry checks.** Met on paper: 1 (cheating pays, at high φ), 3 (more food, not moved food), 4 (before every hunt), 11 (spreads from rare, among ordinary cheaters). Missing or unknown: 2 (the
benefit of big prey and φ are set by hand), 5, 6 (no evolving willingness to copy, which is the weak spot), 7, 8 (not run), 9 (nobody refuses a
cheater), 10.

## What it means for this project

- **No design follows for PredPreyGrass**, and new cooperation lines stay stopped (2026-12-14). Followed by [a wider check](../copied_behaviour_and_cooperation/README.md) (2027-01-02), after copying the parent had been shown to spread there: again no design ready to test.
- **If the user ever reopens this**, a first screen should be a simple model outside PredPreyGrass, with: willingness to copy as an evolving trait from the start; a control that copies somebody
  *outside* the own hunting group; full and half cheaters; and copying by success as a variant. Rough chances: cooperation arises above that control ~60%; it lasts against cheaters with
  evolving copying ~10%; a step toward level 1 in PredPreyGrass ~2%.
- **Prediction against outcome.** Before reading, "cooperation still looks protected once free riders are added" was given ~10%. Outcome: yes against ordinary cheaters at enough copying, no or only
  at much more copying against cheaters who never copy.
- **Review:** Codex (gpt-6.2-sol) checked the arithmetic and the text. Taken over: the difference between gaining by cheating and the full dilemma, the rare cooperator among cheaters who never
  copy, the two-sided effect of depletion, and several wordings.

```bash
python research_notes/copying_and_cooperative_hunting/check.py   # needs numpy; about 1 second
```
