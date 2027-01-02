# Copying a hunting skill

**Status (2027-01-02): done, GO, also at the world's own learning speed.** After ten generations of copying what a surviving elder had learned,
predators ate 1.28 times as much as when only inborn behaviour was copied (23 of 25 worlds), and 1.99 times with ten times faster learning (25 of 25).
With rewards mixed up between predators the gain disappeared. One generation gave little. Copying was free, perfect and laid down by us, and the predators were made unskilled at birth.
No cooperation, so no level. Details: [RESULTS.md](RESULTS.md), registration: [PREREG.md](PREREG.md).

Does hunting skill build up over generations when newborn predators copy the learned behaviour of a surviving elder? A first check
for culture in PredPreyGrass, without evolution and without cooperation. Built on
[`eco_evolutionary_erl_coevolution`](../eco_evolutionary_erl_coevolution/README.md), whose animals learn individually during life
and lose what they learned when they die.

Files: `worlds.py` (grow and save the worlds), `assay.py` (one cohort of test predators in a saved world), `run.py` (chains of cohorts,
tests and verdict), `tests/`.

**Follow-up:** [erl_evolving_skill_copying](../erl_evolving_skill_copying), where willingness to copy the parent is inherited, and spread (2027-01-02). Line closed by the user that day.
