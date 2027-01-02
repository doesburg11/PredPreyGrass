# Copying a hunting skill

**Status (2027-01-02): registered, running.** Registration: [PREREG.md](PREREG.md).

Does hunting skill build up over generations when newborn predators copy the learned behaviour of a surviving elder? A first check
for culture in PredPreyGrass, without evolution and without cooperation. Built on
[`eco_evolutionary_erl_coevolution`](../eco_evolutionary_erl_coevolution/README.md), whose animals learn individually during life
and lose what they learned when they die.

Files: `worlds.py` (grow and save the worlds), `assay.py` (one cohort of test predators in a saved world), `run.py` (chains of cohorts,
tests and verdict), `tests/`.
