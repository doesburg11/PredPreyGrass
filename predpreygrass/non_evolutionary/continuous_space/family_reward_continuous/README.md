# A family reward in the continuous Predator-Prey-Grass environment

**Status: CLOSED 2026-12-11, not met ([RESULTS.md](RESULTS.md) section 5: no registered criterion met, and the design tested no costly cooperative act and had no defectors or within-group dilemma, so even a pass would not have reached a target level). Built 2026-12-08, with a give action added the same day. A training
run without giving (share 0 against share 1, [RESULTS.md](RESULTS.md) section 4)
was stopped at its halfway check on 2026-12-10: not met. A second pair, run at the user's request outside the registration, finished on 2026-12-11 without reaching the registered threshold either (difference in kin effect +0.004, interval -0.003 to +0.012, bar 0.03; world held in both arms; section 4.5). Before it, a registered screen with frozen policies was not passed
([RESULTS.md](RESULTS.md), section 1): three fixed rules of giving food to family
all lowered predator births (by 10 to 27%) instead of raising them by the 10%
asked. As registered, the training experiment (section 2) is not run. A second
screen (section 3), in which one family gave and two did not, was not passed
either: the giving family's share of the predators did not change (-1 to -2%,
intervals about 10% either way). Giving food among adult relatives is closed in
this world, for these frozen policies and fixed rules.**

A copy of [base_environment_continuous](../base_environment_continuous/) in which
predators belong to families and the reward for a birth can be shared within the
family. The predators stand for humans.

## The question

In the base environment an animal is rewarded only for its own births. All
predators play one policy, so in a sense they are copies of each other, but each
copy is trained on its own births alone: what an action does to the births of
others never counts. This module makes it count, for family members, by a share
that can be set anywhere from 0 to 1, and asks what predators then learn to do
differently.

This is not kin selection. Nothing evolves here: the share is set by hand, not
selected, and there is no cost that has to be overcome from rare. It is a reward
that counts the births of family members, the end state that kin selection is
said to produce. Whether a weight like this could spread by selection is a
question for the evolutionary modules. A related line,
[aging_family_provisioning](../aging_family_provisioning/), kept the individual reward and changed
the ecology instead (old predators giving food to descendants).

## What is added

Everything is off by default, and the environment then replays the base
environment bit for bit (the copied regression test passes). The exact rules are
in [SPEC.md](SPEC.md), section 11.

| Addition | How it works | Settings |
|---|---|---|
| Families | The founders form a number of families of equal size. Members start beside their family's first founder. A newborn belongs to its parent's family. | `family_<species>_count` |
| Family share | A share of each birth's reward is split equally over the living members of the parent's family, the parent included. The rest goes to the parent. | `family_<species>_share` (0 to 1) |
| Kin inputs | One more input per observation slot: whether the animal seen there is of the observer's family. | `family_observe_kin` |
| Give action | With every move a predator also chooses whether to give. If it does, it passes energy to the nearest family member in reach that is not full. | `give_predator`, `give_predator_rate`, `_range`, `_keep` |

With birth reward 10, share `a` and `n` living family members, the parent gets
`(1 - a) * 10 + a * 10 / n` and every other member `a * 10 / n`. A birth always
pays 10 in total, so the arms of an experiment differ in who is paid, not in how
much. Share 0 is the base's reward; share 1 pays every member the same.

Named worlds in [config/config_env.py](config/config_env.py):

- `FAMILIES`: 9 founding predators in 3 families of 3, kin inputs on, share 0.
  The control arm.
- `FAMILIES_SHARE_HALF`, `FAMILIES_SHARE_ALL`: the same with share 0.5 and 1.
- `GIVE`, `GIVE_SHARE_HALF`, `GIVE_SHARE_ALL`: the three worlds above with the
  give action. These are the arms of the experiment.

## The give action

Without it a predator can affect its family's births only through where it
hunts, and a shared reward would have little to work on. With `give_predator` a
predator chooses, with every move, whether to give. While it does, it passes 0.25
energy per physics step (2 per decision) to the nearest member of its family
within 50 units that is not full. It never gives below energy 5, what a newborn
starts with. Nothing is lost on the way, and with nobody in reach nothing
happens.

Giving costs the giver: energy is what brings its own next birth (at 12). A
predator paid only for its own births gains nothing from it, so in the control
arm giving should be learned away, apart from what kin inputs and chance leave.
With a family share, a gift can pay when the receiver makes more of the energy
than the giver would, for example when it is close to a birth or to starving.
How much energy is given at which share is the experiment's main measure.

Choices made here, all settings: the amount, the range, the keep level, and that
only family members can receive. Giving to any predator, to see whether
predators learn to tell family from others, is not built.

## Files

| File | What it is |
|---|---|
| [environment.py](environment.py) | The environment (base plus section 11 of the spec). |
| [config/](config/) | Settings; the named worlds are in `config_env.py`. |
| [train.py](train.py), [train_family.py](train_family.py) | Training; `train_family.py control|half|all` starts one arm. |
| [measure_families.py](measure_families.py) | Plays a checkpoint (or random actions) and writes the measures per episode. |
| [analysis/give_screen.py](analysis/give_screen.py) | The screen of RESULTS.md, section 1. |
| [analysis/give_mixed.py](analysis/give_mixed.py) | The mixed-family screen of RESULTS.md, section 3. |
| [eval.py](eval.py), [render.py](render.py), [tournament.py](tournament.py), [checkpoints.py](checkpoints.py) | As in the base module. |
| [tests/](tests/) | The base's tests, and `test_family.py` for what is added. |

## Limits

- A family is a founding group and all its descendants, however distant. Degrees
  of relatedness (child, sibling, grandchild) are not computed; only each
  animal's parent is recorded.
- The eval window and videos do not show families.
- The kin inputs change the observation's size (37 instead of 33), so checkpoints
  of the base module do not play in a world with kin inputs.
