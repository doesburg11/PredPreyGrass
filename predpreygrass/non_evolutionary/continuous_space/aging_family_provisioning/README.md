# Aging in the continuous Predator-Prey-Grass environment

**Renamed on 2026-12-09:** this module was `aging_continuous` until then. Run
folders made before the rename keep their old names
(`runs/aging_continuous_<date>`); new ones are named
`aging_family_provisioning_<date>`. Old checkpoints replay unchanged.

**Status: built 2026-12-04; measured with frozen base policies only. No policy has
been trained in the aging world. A screen on 2026-12-05 for food passed on by
post-fertile predators failed ([RESULTS.md](RESULTS.md), section 3): it found almost
no surplus to pass on under the frozen policies, so, as registered, there is no
training on giving in this world.**

**Rung 1 of a new ladder (2026-12-05, [RESULTS.md](RESULTS.md), section 4):
predators' children now can depend on their parent for 15 years, at a cost per
step, and a catch can yield more. With frozen policies both species lasted to the
end in 167 of 200 episodes, 55% of the children with a known fate died, and an arm
with free extra energy for parents had 69% more children reach independence; but
the registered check for food to spare failed (3.6%
against a bar of 10%), so the rung is not met. That check turned out to be a poor
measure.**

**Rung 2, first step (2026-12-05, section 5): a best-case screen for giving by
post-fertile predators to their grown descendants failed its registered bar (6.1%
more children reached independence; bar 10%). About 39 energy per episode was
offered, but 39% of it found no living grown descendant. As registered, no
training on giving in this world until a new decision.**

**Fostering screen (2026-12-05, section 6): grandparents taking in hungry or
orphaned grandchildren, as a fixed rule, also failed the bar (6.9% more children
reached independence; bar 10%). In both screens the arm without the kin
restriction showed a much larger difference (+20.5%, +37.6%), and the arm with a
range of 100 units almost none.**

**Founding families (2026-12-05, section 7): with episodes that start from 3
families instead of 6 unrelated adults, the screen passed: under the fixed giving
rule 11.5% more children reached independence (bar 10%; interval above 0), the
first pass in this module. Fostering stayed below the bar (+6.7%), and within 100
units neither rule showed a gain.**

**Replication (2026-12-05, section 8): on 200 new seeds the giving rule gave 5.6%
more children (interval includes 0), so section 7's pass is not replicated. Both
sets together: +8.5%, below the 10% bar. As registered, no training plan; the
line stops until a new decision. Nothing was learned or trained in this module.**

**Fathers (2026-12-06 to 12-09, sections 11 to 14): two sexes, mothers slowed to
85% while they carry children, and fathers who pass on what they catch beyond
their own need. As fixed rules this made the slowed-mother world viable (section
12: 185 of 200 lasting episodes against 112; section 13, carrying it home: 171
against 109). Then with trained policies and no steering rule (section 14): in
two pairs of runs food from fathers reached mothers and more children were
raised than in a control where the food is lost; met under an amended rule (the
second pair was judged at iteration 1,000). The hand-over is automatic and the
mother's position is given; loaded fathers moved toward her only weakly, so this
is food arriving in a pre-arranged setting, not learned giving.**

**A reward at the hand-over (2026-12-09, section 16): the father is paid 1 for
each unit of energy the mother receives from him, against a reference without
that reward trained beside it. Not met: mothers received about three quarters
more food (212 against 122 energy per episode) and fathers stayed nearer to
her, but no more children came of age (23.7 in both arms). One run per arm, so
no second pair as registered; hard stop.**

**The same reward where children cost twice as much (2026-12-10, section 21),
chosen after a delivery screen (section 19) in which more food from fathers went
with more children in that world. Not met: mothers received 1.66 times as much
food, but fewer children came of age (12.1 against 13.6 per episode, interval
below 0). One run per arm; hard stop.**

**Pair bonding, step 5 (2026-12-10, section 22): does a male who stays near the
mother of his child do better when the way back costs him less? Not met: at
half speed a staying provider still had about half the children that grew up
of a leaving one (0.54); with the way back free of movement cost (a diagnostic)
0.67. By the registered stopping rule, the fathers line in this module closes.**

A copy of [base_environment_continuous](../base_environment_continuous/) in which
animals have an age and grow old. The predators stand for humans. Four imposed
(not evolved) rules are added:

1. **Deaths of old age:** the chance of dying rises with age.
2. **A fertile window:** no births when young, fewer with age, none after a last age.
3. **Slowing down:** top speed falls with age.
4. **Satiation:** a predator that is nearly full does not catch prey.

Every rule is off by default, and the environment then replays the base
environment bit for bit (the copied regression test passes). `AGING` in
[config/config_env.py](config/config_env.py) turns all four on. Results are in
[RESULTS.md](RESULTS.md); the base world itself is described in [SPEC.md](SPEC.md)
and in the base module's README.

## The rules

Ages count physics steps since birth (8 physics steps make one decision). Animals
at the start of an episode get an age drawn uniformly from 0 to
`aging_<species>_initial_age_max`, so that old animals are present from the start:
an episode (8,000 physics steps) is not much longer than a long predator life.

| Rule | How it works | Settings (per species) |
|---|---|---|
| Deaths of old age | Each physics step an animal dies with chance `mortality_base * 2 ** (age / mortality_doubling)` (Gompertz). Starvation and being caught stay as they were. | `aging_<species>_mortality_base`, `_mortality_doubling` |
| Fertile window | Fertility is the chance that a birth attempt at the energy threshold succeeds: 0 before `maturity_age`, 1 until `fertility_decline_start`, then falling linearly to 0 at `fertility_end`. After a failed attempt the animal waits `fertility_retry_delay` physics steps; it loses no energy. | `aging_<species>_maturity_age`, `_fertility_decline_start`, `_fertility_end`, `_fertility_retry_delay` |
| Slowing down | Top speed is full until `speed_decline_start`, then falls linearly to `speed_old_fraction` of it at `speed_decline_end`. Moving slower also costs less energy, as in the base. | `aging_<species>_speed_decline_start`, `_speed_decline_end`, `_speed_old_fraction` |
| Satiation | A predator with at least this share of its maximum energy does not catch the prey it touches. | `energy_predator_satiation` |

Two things follow from the base rules and are worth knowing:

- **Who gets satiated.** A fertile predator gives birth at energy 12 and drops to
  7, so it never comes near satiation (18 of 24 with `AGING`). Only predators that
  cannot give birth (too young, too old, or the population is at its cap) fill up.
  Satiation is therefore the cap on what the post-fertile eat: once full, they take
  in no more than they burn.
- **Age is not observed.** The observation is the base's 33 inputs, so the base
  module's checkpoints play here unchanged. Velocities in the observation are scaled
  by the species' top speed, not the animal's own, so an old animal looks slow to
  others. Birth is still the only reward, so a post-fertile animal earns nothing more.

## Provisioning (for screening only)

`aging_predator_provisioning` adds a hard-coded rule, not a learned one: a
post-fertile predator catches even when satiated and passes what it cannot use to
its nearest descendants (`"descendant"`) or to any predator that is not post-fertile
(`"any"`), optionally within `aging_predator_provisioning_range`. It needs
satiation. Every animal knows its ancestors for this.

## The `AGING` settings

Scaled to lifespans measured with the trained base policies and no aging
([RESULTS.md](RESULTS.md), section 1): predators live a median of about 2,100
physics steps and 10% reach 7,200; prey live a median of about 150 and 10% reach 720.

**Predators, as humans, with 100 physics steps as one year:**

| | Physics steps | Human years | Source |
|---|---:|---:|---|
| Maturity | 1,500 | 15 | first births in the late teens |
| Fertility starts to fall | 3,500 | 35 | |
| Fertility ends | 5,000 | 50 | menopause |
| Top speed starts to fall | 4,000 | 40 | forager hunting returns peak at 35-45 (Kaplan et al. 2000; Walker et al. 2002) |
| Top speed at 60% | 7,000 | 70 | |
| Most deaths of old age | 7,200 | 72 | modal adult age at death in foragers (Gurven & Kaplan 2007) |
| Death rate doubles every | 800 | 8 | 7-9 years in foragers (Gurven & Kaplan 2007) |

Satiation is at 0.75 of the maximum energy, and initial ages run up to 4,000.

**Prey**, as most mammals: fertility and survival fade together, with hardly any
life after the last birth. Fertility falls from 1,000 to none at 2,000; most deaths
of old age around 1,600 with the rate doubling every 200; top speed falls from 800
to 70% at 1,600; no maturity age; initial ages up to 300.

The speed and satiation numbers are choices, not measurements.

## Files

| File | What it is |
|---|---|
| [environment.py](environment.py) | The environment; the aging rules are `_age`, `_fertility`, `_set_speed`, `_die` and the satiation check in `_contacts` |
| [config/config_env.py](config/config_env.py) | Base settings and `AGING` |
| [measure_lifespans.py](measure_lifespans.py) | Life tables from frozen policies: deaths by age and cause, births by age, eating per life stage |
| [analysis/provisioning_screen.py](analysis/provisioning_screen.py) | The verdict of the provisioning screen (RESULTS.md, section 3) |
| [tests/test_aging.py](tests/test_aging.py) | Tests of the aging rules |
| [tests/test_regression.py](tests/test_regression.py) | With aging off: bit-for-bit the base environment |
| train.py, eval.py, render.py, tournament.py, checkpoints.py | Copied from the base module; they use this module's environment |

## Usage

From the repository root:

```bash
# Life tables with the base module's trained policies (run BE-01), aging on:
python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.measure_lifespans \
    --settings AGING --episodes 100 --workers 12 \
    --out predpreygrass/non_evolutionary/continuous_space/aging_family_provisioning/analysis/results/lifespans_aging.json

# Tests:
python -m pytest predpreygrass/non_evolutionary/continuous_space/aging_family_provisioning/tests -q
```

To watch an aging world, set `"env_overrides": AGING` in
[config/config_eval.py](config/config_eval.py) and run `eval.py`. To train in it,
add `config_env.update(AGING)` at the end of
[config/config_env.py](config/config_env.py) and run `train.py`.

## Not in this version

- Age in the observation, so that policies can act their age.
- Transfers of food from old to young (the human answer to what the post-fertile do).
- Infant mortality beyond what starvation and predation already give.
- Anything evolving: the schedules are imposed. The evolutionary line is
  [eco_evolutionary_aging](../../../evolutionary/continuous_space/eco_evolutionary_aging/).

## References

- Gurven, M. & Kaplan, H. (2007). Longevity among hunter-gatherers: a cross-cultural examination. *Population and Development Review* 33, 321-365.
- Kaplan, H., Hill, K., Lancaster, J. & Hurtado, A. M. (2000). A theory of human life history evolution: diet, intelligence, and longevity. *Evolutionary Anthropology* 9, 156-185.
- Walker, R., Hill, K., Kaplan, H. & McMillan, G. (2002). Age-dependency in hunting ability among the Ache of Eastern Paraguay. *Journal of Human Evolution* 42, 639-657.
- Pontzer, H. et al. (2021). Daily energy expenditure through the human life course. *Science* 373, 808-812.
