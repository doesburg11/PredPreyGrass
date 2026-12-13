# Stag hunt with inherited cheaters

**Status: closed 2026-12-13. No temptation found:** refusing would have paid joiners more in 0.09% of encounters. Rare
inherited cheaters were selected out (offspring 0.01 and 0.71 times those of the same predators when not cheating).
Consistent with mutual benefit, not with cooperation that withstands a temptation to cheat. See [RESULTS.md](RESULTS.md).

The front-page GIF comes from
[stag_hunt_defection](../../../non_evolutionary/discrete_space/project_cooperation/stag_hunt_defection/README.md), where
predators may refuse to join a hunt and still get a small share. All predators share one learned policy there, so no
cheater type exists that could spread or disappear. This module takes the same world and the same trained model, makes a
random 10% of the predators cheat by birth, lets their offspring inherit it, and asks two things: does cheating pay, and
what happens to the cheaters?

- [PREREG.md](PREREG.md): question, arms, readings and predictions, fixed before the run
- `world.py`: the unchanged world plus inherited marks and a record of what joining and refusing would have paid
- `run.py`: the registered run and its verdict; output in `data/`
- `tests/`: payoffs against the environment, inheritance, pairing of arms, and the readings

```bash
python -m predpreygrass.evolutionary.discrete_space.stag_hunt_inherited_defectors.run
```

The trained model (checkpoint 49) is a local file that is not in git; see the README of `stag_hunt_defection`.
