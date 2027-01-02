# Does an inherited willingness to copy spread among predators?

Follow-up of [erl_skill_copying](../erl_skill_copying), where skill at getting food built up when newborn predators copied surviving elders, but the
copying was laid down by us. Here predators have real young, and a gene decides whether the young copy what their parent does now, learning
included, or are born with the behaviour in their genes. The gene starts at 10%. No cooperation is involved.

**Status:** 2027-01-02, passed at both learning speeds; line closed by the user that day. From 10%, the gene reached on average 39% in about 20 generations at the world's own learning speed
and 82% with ten times faster learning. A gene that does nothing stayed at 10-11%, and with mixed-up rewards it ended at 9% and 0%. No cooperation was tested, so this is no
level. Details and limits: [RESULTS.md](RESULTS.md); registration: [PREREG.md](PREREG.md).

- `evolve.py`: predators with young, genes and copying in a saved world
- `run.py`: the registered run and its verdict
- `pilot1.py`, `pilot2.py`: the pilots described in PREREG.md
- `tests/`

Needs the saved worlds of `erl_skill_copying` (`python -m predpreygrass.evolutionary.discrete_space.erl_skill_copying.worlds`).
