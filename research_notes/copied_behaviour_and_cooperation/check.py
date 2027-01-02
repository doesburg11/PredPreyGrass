"""The sums behind README.md, from the stored results of erl_skill_copying and erl_evolving_skill_copying. No animals are simulated."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "predpreygrass" / "evolutionary" / "discrete_space"
TEST = 150  # steps in which food was measured
NEEDED = {"competition ignored": 3.3, "competition counted": 8.8}  # benefit over cost, from kin_help_that_saves_energy


def teaching(gain, teacher_food):
    """Food a pupil gains in TEST steps, over the food a teacher misses per step of teaching: ratio for a lesson of 1 step."""
    return gain / (teacher_food / TEST)


if __name__ == "__main__":
    d = json.loads((ROOT / "erl_skill_copying/data/result.json").read_text())
    for speed in ("own", "fast"):
        food = {k: np.mean([d["raw"][f"{w}|{speed}|{a}"][t]["food"] for w in d["worlds"]])
                for k, a, t in (("none", "learned", "after_0"), ("one life", "learned", "after_1"), ("ten lives", "learned", "after_10"))}
        print(speed, {k: round(float(v), 2) for k, v in food.items()})
        for k in ("one life", "ten lives"):
            x = teaching(food[k] - food["none"], food[k])
            print(f"  teacher has {k}: pupil gains {food[k] - food['none']:.2f}, teacher misses {food[k] / TEST:.3f} per step; longest lesson (steps):",
                  {n: round(float(x / b), 1) for n, b in NEEDED.items()})
    e = json.loads((ROOT / "erl_evolving_skill_copying/data/result.json").read_text())
    for speed, reps in (("own", 3), ("fast", 1)):
        def size(w, arm):
            return np.mean([np.mean([x["predators"] for x in e["raw"][f"{w}|{speed}|{r}|{arm}"] if x["step"] >= 3000]) for r in range(reps)])
        ratio = np.exp(np.mean([np.log(size(w, "learned") / size(w, "neutral")) for w in e["worlds"]]))
        print(f"{speed}: predators where copying could spread, over those where the gene does nothing: {ratio:.2f}")
