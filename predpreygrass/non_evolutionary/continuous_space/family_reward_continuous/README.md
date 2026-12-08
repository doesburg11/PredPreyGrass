# A family reward in the continuous Predator-Prey-Grass environment

**Status: built 2026-12-08. Nothing has been trained or measured. The first
experiment is a draft in [RESULTS.md](RESULTS.md) and is not registered: its
measures and thresholds are proposals, and one design question is open (below).**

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
[aging_continuous](../aging_continuous/), kept the individual reward and changed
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

With birth reward 10, share `a` and `n` living family members, the parent gets
`(1 - a) * 10 + a * 10 / n` and every other member `a * 10 / n`. A birth always
pays 10 in total, so the arms of an experiment differ in who is paid, not in how
much. Share 0 is the base's reward; share 1 pays every member the same.

Named worlds in [config/config_env.py](config/config_env.py):

- `FAMILIES`: 9 founding predators in 3 families of 3, kin inputs on, share 0.
  The control arm.
- `FAMILIES_SHARE_HALF`, `FAMILIES_SHARE_ALL`: the same with share 0.5 and 1.

## Open design question: predators cannot help each other here

The base rules are unchanged, so a predator has no way to give food. It can
affect the births of its family only through where it hunts: leaving prey to a
relative, staying with or away from relatives, or not hunting an area bare. A
shared reward may therefore find little to work on, and a result of "no
difference" would not tell whether the shared reward fails or the world offers
nothing to share.

The alternative is to add a give action: a predator may pass energy to a family
member in reach, at its own cost. Giving would then be a costly act that only a
family share can pay for, and "how much is given at which share" becomes a clear
measure. That is a change of the world's rules and of the action space, and it is
not built. It should be decided before the first run.

## Files

| File | What it is |
|---|---|
| [environment.py](environment.py) | The environment (base plus section 11 of the spec). |
| [config/](config/) | Settings; the named worlds are in `config_env.py`. |
| [train.py](train.py), [train_family.py](train_family.py) | Training; `train_family.py control|half|all` starts one arm. |
| [measure_families.py](measure_families.py) | Plays a checkpoint (or random actions) and writes the measures per episode. |
| [eval.py](eval.py), [render.py](render.py), [tournament.py](tournament.py), [checkpoints.py](checkpoints.py) | As in the base module. |
| [tests/](tests/) | The base's tests, and `test_family.py` for what is added. |

## Limits

- A family is a founding group and all its descendants, however distant. Degrees
  of relatedness (child, sibling, grandchild) are not computed; only each
  animal's parent is recorded.
- The eval window and videos do not show families.
- The kin inputs change the observation's size (37 instead of 33), so checkpoints
  of the base module do not play in a world with kin inputs.
