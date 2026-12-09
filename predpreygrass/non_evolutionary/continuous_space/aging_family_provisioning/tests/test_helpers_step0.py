"""Step 0 of the helpers screen (analysis/helpers_step0.py): who counts as a
father, as a helper, and through which relation."""

from types import SimpleNamespace

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.helpers_step0 import (
    Counter,
    verdict,
)

MATURE = 1500


def animal(id_, sex, age=2000, ancestors=(), dependents=()):
    return SimpleNamespace(id=id_, sex=sex, age=age, alive=True, ancestors=frozenset(ancestors), dependents=list(dependents))


def child(father):
    # [age, unfed, born_at, ancestors, father, sex]
    return [10, 0, 5, None, father, "female"]


def world(predators, dependent_log=(), conception_log=()):
    env = SimpleNamespace(
        predators=predators,
        dependent_log=list(dependent_log),
        conception_log=list(conception_log),
        aging={"predator": {"maturity_age": MATURE}},
        _physics_step=lambda actions: None,
    )
    return env, Counter(env)


def test_father_and_three_relations():
    grandma = animal("predator_1", "female")
    # A daughter of grandma (predator_20) who came of age with father predator_2.
    grandpa = animal("predator_2", "male")
    daughter = animal("predator_20", "female", ancestors={"predator_1"}, dependents=[child("predator_9")])
    son = animal("predator_21", "male", ancestors={"predator_1"})  # her brother: sister's child
    mother_of_sib = animal("predator_3", "female", dependents=[child("predator_9")])
    sibling = animal("predator_22", "male", ancestors={"predator_3"})  # his mother carries: sibling
    father = animal("predator_9", "male")
    stranger = animal("predator_8", "male")
    young = animal("predator_23", "male", age=100, ancestors={"predator_3"})  # not mature
    env, counter = world(
        [grandma, grandpa, daughter, son, mother_of_sib, sibling, father, stranger, young],
        dependent_log=[("predator_1", 50, 1600, "independent", "predator_20")],
        conception_log=[("predator_1", 50, "predator_2")],
    )
    counter.count()
    assert counter.father == {"predator_20": "predator_2"}
    assert counter.father_steps == 1  # predator_9
    # grandpa (daughter's child), son (sister's child), sibling (sibling).
    assert counter.helper_steps == 3
    assert counter.by_relation == {"sibling": 1, "sister_child": 1, "daughter_child": 1}


def test_a_father_is_not_a_helper_and_counts_once():
    mother = animal("predator_3", "female", dependents=[child("predator_22"), child("predator_22")])
    son = animal("predator_22", "male", ancestors={"predator_3"})  # fathered his mother's child
    env, counter = world([mother, son])
    counter.count()
    assert counter.father_steps == 1 and counter.helper_steps == 0


def test_verdict():
    rows = [{"helper_steps": 25, "father_steps": 100, "coexist": True, "by_relation": {"sibling": 25}}]
    assert verdict(rows)["passed"] and verdict(rows)["ratio"] == 0.25
    rows[0]["helper_steps"] = 24
    assert not verdict(rows)["passed"]
    rows[0]["father_steps"] = 0
    assert verdict(rows)["ratio"] is None and not verdict(rows)["passed"]
