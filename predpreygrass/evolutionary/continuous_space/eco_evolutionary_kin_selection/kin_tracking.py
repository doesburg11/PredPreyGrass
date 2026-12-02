"""Rung 0 of the kin selection ladder (DESIGN.md): eco_evolutionary_deer_stag_hunt's
world with the hunters' family links recorded, and nothing else changed.

KinTrackingDeerStagHunt is EvolvingDeerStagHunt plus bookkeeping. It draws no
random numbers and changes no state the world reads, so for the same seed and
the same actions an episode is the parent world's, step for step
(tests/test_kin_tracking.py). It records, per environment:

- a uid for every predator, unique over the environment's lifetime (agent ids
  are reused between episodes, uids are not);
- each predator's parent: for a newborn, the predator that gave birth (a link
  of one birth); for an episode's founder, the predator of the previous
  episode whose genome it copies (a link of zero births), or none when the
  founder pool came from outside (set_founder_pool, as in evaluation) or from
  random genomes;
- each predator's genome (fixed for life) and birth physics step;
- every kin_sample_every physics steps, the position of every living predator;
- at every catch, for each catching predator still alive, the nearest other
  living predator within kin_help_radius (the recipient a rung-2 helping act
  would pick), whether that one was a co-catcher, the deer's kind, and the
  energies rung 1 needs: the catcher's energy before the catch, its share of
  the deer, its gain after the energy cap, and the recipient's energy.

kin_record() returns one episode's record (JSON-safe); relatedness.py
analyses records. A founder copies a pool genome exactly, so its parent is
found by matching the genome to the pool's rows (the first match; rows are
only equal when they share an ancestor, or in degenerate settings such as a
zero mutation rate, see DESIGN.md).
"""

from collections import deque

import numpy as np

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.environment import EvolvingDeerStagHunt

KIN_DEFAULTS = {
    # Physics steps between position snapshots (a multiple of action_repeat
    # keeps them at decision boundaries, but any positive integer works).
    "kin_sample_every": 80,
    # Recipient search radius at a catch (deer_food_sharing's sharing radius).
    "kin_help_radius": 128.0,
}


class KinTrackingDeerStagHunt(EvolvingDeerStagHunt):
    """EvolvingDeerStagHunt that records family links (module docstring)."""

    def __init__(self, config=None):
        config = dict(config or {})
        kin = {key: config.pop(key, value) for key, value in KIN_DEFAULTS.items()}
        every, radius = kin["kin_sample_every"], kin["kin_help_radius"]
        if isinstance(every, bool) or not isinstance(every, int) or every < 1:
            raise ValueError("kin_sample_every must be a positive integer")
        if isinstance(radius, bool) or not isinstance(radius, (int, float)) or not radius > 0:
            raise ValueError("kin_help_radius must be positive")
        self.kin_config = kin
        self.sample_every = every
        self.help_radius = float(radius)
        # Set before the parent's __init__, which may call set_founder_pool.
        self.next_uid = 0
        self.pool_uids = None
        self.uid = {}
        self._reset_record()
        super().__init__(config)
        self.archive_uids = deque(maxlen=self.archive.maxlen)

    # --- Records ---------------------------------------------------------

    def _reset_record(self):
        self.parent = {}  # uid -> [parent uid or None, births on the link]
        self.genome_of = {}  # uid -> genome (list)
        self.born_at = {}  # uid -> physics step
        self.samples = []  # [physics step, [[uid, x, y], ...]]
        # [physics step, kind, catcher, recipient or None, distance, co-catcher,
        #  catcher energy, catcher's share, catcher's gain, recipient energy or None]
        self.catch_events = []

    def _new_uid(self, predator, parent, births):
        uid = self.next_uid
        self.next_uid += 1
        self.uid[predator.id] = uid
        self.parent[uid] = [parent, births]
        self.genome_of[uid] = [float(g) for g in predator.genome]
        self.born_at[uid] = self.time_step
        return uid

    def kin_record(self):
        """The episode so far: family links, genomes, snapshots and catches."""
        return {
            "width": self.width,
            "height": self.height,
            "physics_steps": self.time_step,
            "sample_every": self.sample_every,
            "help_radius": self.help_radius,
            "energy_max": float(self.max_energy["predator"]),
            "parent": {str(u): p for u, p in self.parent.items()},
            "genome": {str(u): g for u, g in self.genome_of.items()},
            "born_at": {str(u): t for u, t in self.born_at.items()},
            "samples": self.samples,
            "catches": self.catch_events,
        }

    def _snapshot(self):
        self.samples.append([self.time_step, [[self.uid[p.id], float(p.position.x), float(p.position.y)] for p in self.predators]])

    # --- Hooks on the parent world (no random draws) ---------------------

    def set_founder_pool(self, genomes, generations=None):
        super().set_founder_pool(genomes, generations)
        self.pool_uids = None  # an outside pool: founders start new lineages

    def _founders(self, count):
        founders = super()._founders(count)
        self._founder_parents = []
        for genome, _ in founders:
            parent = None
            if self.gene_pool is not None and self.pool_uids is not None:
                rows = np.flatnonzero((self.gene_pool[0] == genome).all(axis=1))
                if len(rows):
                    parent = self.pool_uids[int(rows[0])]
            self._founder_parents.append(parent)
        return founders

    def reset(self, *, seed=None, options=None):
        self._founder_parents = []
        result = super().reset(seed=seed, options=options)
        self.uid = {}
        self._reset_record()
        for i, predator in enumerate(self.predators):
            parent = self._founder_parents[i] if i < len(self._founder_parents) else None
            self._new_uid(predator, parent, 0)
        self._snapshot()
        return result

    def _reproduce(self, rewards, infos):
        born = super()._reproduce(rewards, infos)
        animals = {a.id: a for a in self.predators}
        for child, parent in born:
            if child in animals:
                uid = self._new_uid(animals[child], self.uid[parent], 1)
                self.archive_uids.append(uid)
        return born

    def _energy(self, catches, eaten, terminateds, truncateds, infos):
        # Catches are recorded with the positions after this step's moves,
        # before the catch's energy (and any starvation) is applied.
        for hunters, deer_energy, kind in catches:
            catchers = [h for h in hunters if h.alive]
            ids = {h.id for h in catchers}
            # As the parent's _energy: the share divides by every hunter of
            # the catch, and the gain stops at the energy cap.
            share = self.catch_efficiency * deer_energy / len(hunters)
            for catcher in catchers:
                gain = min(self.max_energy["predator"], catcher.energy + share) - catcher.energy
                best = None
                for other in self.predators:
                    if other is catcher:
                        continue
                    distance = self.torus.distance(catcher.position, other.position)
                    if distance <= self.help_radius and (best is None or (distance, other.id) < best[:2]):
                        best = (distance, other.id, other)
                energies = [float(catcher.energy), float(share), float(gain)]
                if best is None:
                    self.catch_events.append([self.time_step, kind, self.uid[catcher.id], None, None, False, *energies, None])
                else:
                    self.catch_events.append(
                        [
                            self.time_step,
                            kind,
                            self.uid[catcher.id],
                            self.uid[best[1]],
                            float(best[0]),
                            best[1] in ids,
                            *energies,
                            float(best[2].energy),
                        ]
                    )
        super()._energy(catches, eaten, terminateds, truncateds, infos)

    def _physics_step(self, moves):
        result = super()._physics_step(moves)
        if self.time_step % self.sample_every == 0 and self.predators:
            self._snapshot()
        return result

    def _update_gene_pool(self):
        if self.predators:
            uids = [self.uid[p.id] for p in self.predators]
        elif self.archive:
            uids = list(self.archive_uids)
        else:
            uids = self.pool_uids
        super()._update_gene_pool()
        self.pool_uids = uids
