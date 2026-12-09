"""Replication of the founding-families giving result on new seeds
(RESULTS.md, section 8): the verdict.

    python -m predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.families_replication
"""

import json

import numpy as np

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.dependency_screen import (
    RESULTS,
    counts,
    load,
    more_children,
    viable,
)
from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis.giving_screen import transfers

SEEDS = list(range(2000, 2200))
MAX_COEXISTENCE_LOSS = 20  # episodes of 200


def main():
    from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.config import config_env

    reference = load("famrep_reference", "FAMILIES", config_env.FAMILIES, SEEDS)
    give = load("famrep_give", "FAMILIES_GIVE", config_env.FAMILIES_GIVE, SEEDS)
    children = more_children(reference, give, np.random.default_rng(0))  # 95% interval: one tested arm
    report = {"reference": counts(reference), "give": counts(give) | transfers(give) | {"children": children}}
    h0 = viable(report["reference"])
    h1 = children["met"]
    h2 = report["reference"]["coexist"] - report["give"]["coexist"] <= MAX_COEXISTENCE_LOSS
    report["verdict"] = {
        "H0_reference_viable": bool(h0),
        "H1_children": bool(h1),
        "H2_coexistence": bool(h2),
        "replicated": bool(h0 and h1 and h2),
    }
    (RESULTS / "families_replication.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
