# Stag hunt with a larger share for those who do not help

**Status: closed 2026-12-14 after its one registered screen. From a share of 0.30 refusing would have gained a joiner
energy at once, and cheaters are not kept out:** from a share of 0.50 predators that step back whenever they are not
needed had 1.4 to 1.75 times the offspring of the same predators when only labelled, and spread. At 0.30 they were
neither selected out nor shown to spread; at the trained share of 0.10 the earlier result recurred (always-refusers and
opportunists selected out, refusing gains nothing). No share was found at which refusing gains energy and all cheaters
are selected out, so this is not level 2 with a dilemma (once cooperation is common, rare cheaters are selected out
although cheating pays). One trained model whose joiners did not adapt to the new share, so the screen could not show
level 2 either way. More needs the user's approval. See [RESULTS.md](RESULTS.md).

In the hunt of the front-page GIF
([stag_hunt_defection](../../../non_evolutionary/discrete_space/project_cooperation/stag_hunt_defection/README.md))
predators may refuse to join a hunt, and all refusers beside a caught prey together get 10% of it. With that rule
refusing almost never paid, so the earlier check with inherited cheaters
([stag_hunt_inherited_defectors](../stag_hunt_inherited_defectors/README.md)) could not test cheating. This module
turns one dial, the share for refusers (0.10, 0.30, 0.50, 0.70, 0.90), and asks two things: at which share does
refusing start to pay, and are predators that cheat by birth then selected out, or do they spread?

Same world and same trained model as the earlier check; nothing is retrained. Each world runs to step 300 under the
10% rule, a random 10% of the predators is marked, and the world is copied once per share and arm. Marked predators
always refuse, step back whenever they are not needed, step back only where that pays at once, or only carry the mark
(the neutral reference).

- [PREREG.md](PREREG.md): question, set-up, measures, readings, predictions and limits, fixed before the run
- [RESULTS.md](RESULTS.md): the verdict against each registered reading, prediction against outcome
- `world.py`: the copied worlds, the share dial and the third cheater; world and payoffs are imported from
  `stag_hunt_inherited_defectors`, which is not changed
- `run.py`: the registered run, its interim check and its verdict; output in `data/`
- `tests/`: payoffs against the environment at every share, the cheaters' rules, copies against uncopied runs,
  inheritance, and the readings

```bash
python -m predpreygrass.evolutionary.discrete_space.stag_hunt_bystander_share.run --workers 10
```

The trained model (checkpoint 49) is a local file that is not in git; see the README of `stag_hunt_defection`.
