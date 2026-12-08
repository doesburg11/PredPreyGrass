"""Direct-reciprocity goal rung, encounter probe (2026-12-08; screen only, no strategies, no selection).

`DrProbeWorld` subclasses `IrWorld` with `ir_sharing` off (which equals `ErlWorld` exactly) and reuses only its bite
test and neighbourhood. With `dr_on` False it adds no draws and changes nothing.

With `dr_on`:
- donor turn: after each corpse bite the biting carnivore, if alive, considers the living carnivores within
  Chebyshev distance `ir_radius` (none: no turn). `dr_rule` "partner": the one with the most recent exchanged turn
  with the donor in either direction (ties: lowest id); if none of them has exchanged with the donor, a uniformly
  random one. "random": always a uniformly random one.
- `dr_gift` "all": donor -dr_c, recipient +B_OVER_C * dr_c (capped at max energy), unless the donor has less than
  dr_c; "none": no energy moves.
- `dr_birth` "local": ErlWorld's rule (nearest empty adjacent cell); "global": a uniformly random empty cell drawn
  with the probe's own generator (no birth if there is none).
- every turn is logged as (step, donor id, recipient id, kin, informed): kin 1 = parent and offspring, 2 = siblings
  (same known parent), 0 = other; informed = the recipient has had an earlier donor turn towards this donor.
All probe draws use a separate generator, so the world's own stream is touched only through the changed energies and
birth cells.
"""
from __future__ import annotations

import numpy as np

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.world import Carnivore, ErlWorld
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_ir_sharing.world import B_OVER_C, IrWorld

DR_SEED_NAMESPACE = 0xD12EC7
DR_DEFAULTS = {"dr_on": False, "dr_rule": "partner", "dr_gift": "all", "dr_birth": "local", "dr_c": 0.5}


class DrProbeWorld(IrWorld):
    def __init__(self, config: dict, rng: np.random.Generator):
        cfg = {**DR_DEFAULTS, **config, "ir_sharing": False}
        self.dr_on = bool(cfg["dr_on"])
        if self.dr_on:
            assert cfg.get("carnivore_mode", "fsa") == "fsa", "the probe is defined for FSA carnivores only"
            assert cfg["dr_rule"] in ("partner", "random")
            assert cfg["dr_gift"] in ("all", "none")
            assert cfg["dr_birth"] in ("local", "global")
        self.dr_rng = np.random.default_rng(np.random.SeedSequence([int(cfg["seed"]), DR_SEED_NAMESPACE]))
        self.dr_turns: list[tuple[int, int, int, int, bool]] = []
        self.dr_stats = {"bites": 0, "turns": 0, "gifts": 0, "unable": 0, "births_blocked": 0}
        super().__init__(cfg, rng)

    @staticmethod
    def _dr_init(c: Carnivore, parent: int | None):
        c.dr_parent = parent      # id of the parent, None for founders and immigrants
        c.dr_seen = {}            # partner id -> step of the most recent exchanged turn (either direction)
        c.dr_from = set()         # ids of carnivores that have had a donor turn towards this one

    def _spawn_carnivore(self) -> bool:
        ok = ErlWorld._spawn_carnivore(self)
        if ok and self.dr_on:
            self._dr_init(self.carnivores[-1], None)
        return ok

    def _dr_birth_cell(self, parent: Carnivore, taken: set):
        if self.cfg["dr_birth"] == "local":
            return self._nearest_empty_adjacent(parent.row, parent.col)
        cells = [(r, c) for (r, c) in self._empty_cells()
                 if (r, c) not in self.occupant and not self.plant[r, c] and (r, c) not in self.corpses
                 and (r, c) not in taken]
        return cells[int(self.dr_rng.integers(0, len(cells)))] if cells else None

    def _handle_carnivore_reproduction(self):
        if not self.dr_on:
            return ErlWorld._handle_carnivore_reproduction(self)
        # ErlWorld's FSA branch, copied, plus the birth-cell rule and the parent id
        newborns, taken = [], set()
        for carnivore in self.carnivores:
            if not carnivore.alive or carnivore.energy < self.cfg["carnivore_reproduction_energy_threshold"]:
                continue
            if len(self.carnivores) + len(newborns) >= self.cfg["max_population_cap"]:
                continue
            cell = self._dr_birth_cell(carnivore, taken)
            if cell is None:
                self.dr_stats["births_blocked"] += 1
                continue
            cost = self.cfg["carnivore_reproduction_energy_cost"]
            carnivore.energy -= cost
            child_energy = cost if self.cfg.get("carnivore_energy_conserving_birth") else self.cfg["initial_energy_carnivore"]
            row, col = cell
            child = Carnivore(carnivore_id=self._next_carnivore_id, row=row, col=col, energy=child_energy,
                              health=self.cfg["initial_health_carnivore"], generation=carnivore.generation + 1,
                              born_step=self.current_step, ctype=carnivore.ctype)
            self._dr_init(child, carnivore.carnivore_id)
            self.type_births[carnivore.ctype] += 1
            self._next_carnivore_id += 1
            self.carnivore_births += 1
            newborns.append(child)
            taken.add(cell)
            self.occupant[(row, col)] = child
        self.carnivores.extend(newborns)

    def _resolve_carnivore_action(self, carnivore: Carnivore, action: int):
        bite = self.dr_on and self._ir_is_bite(carnivore, action)
        ErlWorld._resolve_carnivore_action(self, carnivore, action)
        if bite and carnivore.alive:
            self.dr_stats["bites"] += 1
            self._dr_turn(carnivore)

    def _dr_turn(self, donor: Carnivore):
        near = self._ir_near(donor)
        if not near:
            return
        rec = None
        if self.cfg["dr_rule"] == "partner":
            known = [c for c in near if c.carnivore_id in donor.dr_seen]
            if known:
                rec = max(known, key=lambda c: (donor.dr_seen[c.carnivore_id], -c.carnivore_id))
        if rec is None:
            rec = near[int(self.dr_rng.integers(0, len(near)))]
        d, r = donor.carnivore_id, rec.carnivore_id
        dp, rp = donor.dr_parent, rec.dr_parent
        kin = 1 if (dp == r or rp == d) else 2 if (dp is not None and dp == rp) else 0
        self.dr_turns.append((self.current_step, d, r, kin, r in donor.dr_from))
        self.dr_stats["turns"] += 1
        if self.cfg["dr_gift"] == "all":
            if donor.energy < self.cfg["dr_c"]:
                self.dr_stats["unable"] += 1
            else:
                donor.energy -= self.cfg["dr_c"]
                rec.energy = min(rec.energy + B_OVER_C * self.cfg["dr_c"], self.cfg["max_energy_carnivore"])
                self.dr_stats["gifts"] += 1
        donor.dr_seen[r] = self.current_step
        rec.dr_seen[d] = self.current_step
        rec.dr_from.add(d)
