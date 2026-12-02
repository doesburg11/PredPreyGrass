"""Indirect-reciprocity sharing on the erl_coevolution step-1 world (screen module, 2026-12-02).

Port of the EvolvedCooperation indirect-reciprocity ladder's stack (rung 17a2: heritable help probabilities g and b,
standing norm, private views, local observation) to the PredPreyGrass erl_coevolution world, step 1 (hand-coded FSA
carnivores regulated by prey supply after a 20k-step immigration warm-up; ERL prey). The erl_coevolution module is
not modified: IrWorld subclasses ErlWorld.

Sharing (only addition; `ir_sharing` False = ErlWorld exactly, no extra draws):
- every carnivore carries g (help to a carnivore it sees as good) and b (to one it sees as bad), founders and
  immigrants drawn from the start mix (ALLC (1, 1), DISC (1, 0), ALLD (0, 0)); offspring copy the parent's genes, each
  gene mutated with probability ir_mu by N(0, ir_sigma), clipped to [0, 1].
- after each corpse bite, the biting carnivore (donor) meets one uniformly random living carnivore within Chebyshev
  radius ir_radius (none: no encounter). With probability q the donor consults its view of the recipient (test arm)
  or of a uniformly random living carnivore other than donor and recipient (shuffled arm, as the ladder's
  third party z; the recipient itself if there is no third); then help probability is g if that view is good,
  b if bad; if not consulted, g. An intended help fails with probability e (execution error) or if the donor has
  less than c energy. Help: donor -c, recipient +B_OVER_C * c (capped at max energy). The multiplier 3 is ASSUMED
  (agreed 2026-12-02), not ecological.
- standing norm, private views: every other carnivore within ir_radius of the donor observes with probability o and
  sets its view of the donor to good if the donor helped or if the observer sees the recipient as bad, else bad;
  the recorded view is flipped with probability a (assessment error). Views default to good (newborns, strangers).
With `ir_neutral` the genes are inherited and mutated but not expressed (every donor acts as (1, 0)): a drift
control for the gene classes. All sharing draws use a separate generator (seed namespace), so the switch adds no draws to the world's own stream.
"""
from __future__ import annotations

import numpy as np

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.world import (
    _DIRS, TERRAIN_TREE, TERRAIN_WALL, Agent, Carnivore, ErlWorld)

IR_SEED_NAMESPACE = 0x1A5EED
B_OVER_C = 3.0
IR_DEFAULTS = {
    "ir_sharing": False, "ir_arm": "test", "ir_c": 0.5, "ir_q": 0.8, "ir_o": 0.5, "ir_e": 0.1, "ir_a": 0.02,
    "ir_radius": 2, "ir_neutral": False, "ir_global": False, "ir_log": None, "ir_invade_step": None, "ir_invade_frac": 0.3, "ir_mu": 0.05, "ir_sigma": 0.05, "ir_start": (0.1, 0.8, 0.1),
}


def gene_class(g: float, b: float) -> int:
    """0 discriminator (g - b >= 0.5), 1 unconditional (g, b >= 0.5), 2 defector (g < 0.5), 3 other (ladder 17a)."""
    if g - b >= 0.5:
        return 0
    if g >= 0.5 and b >= 0.5:
        return 1
    if g < 0.5:
        return 2
    return 3


class IrWorld(ErlWorld):
    def __init__(self, config: dict, rng: np.random.Generator):
        cfg = {**IR_DEFAULTS, **config}
        self.ir_on = bool(cfg["ir_sharing"])
        if self.ir_on:
            assert cfg.get("carnivore_mode", "fsa") == "fsa", "IR sharing is defined for FSA carnivores only"
            assert cfg["ir_arm"] in ("test", "shuffled")
            assert abs(sum(cfg["ir_start"]) - 1.0) < 1e-9
        self.ir_rng = np.random.default_rng(np.random.SeedSequence([int(cfg["seed"]), IR_SEED_NAMESPACE]))
        self.ir_stats = {"bites": 0, "encounters": 0, "intended": 0, "helped": 0, "unable": 0, "observations": 0, "obs_nonrec": 0}
        self.ir_pairs = []
        super().__init__(cfg, rng)

    def step(self):
        super().step()
        if self.ir_on and self.cfg["ir_invade_step"] is not None and self.current_step == self.cfg["ir_invade_step"]:
            self._ir_invade()

    def _ir_invade(self):
        """Invasion test: each living carnivore becomes a defector (g = b = 0) with probability ir_invade_frac
        (one ir_rng draw per living carnivore, in list order); views are unchanged."""
        self.ir_invaded = 0
        for c in self.carnivores:
            if c.alive and self.ir_rng.random() < self.cfg["ir_invade_frac"]:
                c.g, c.b = 0.0, 0.0
                self.ir_invaded += 1

    # ---- genes ----
    def _ir_founder_genes(self, c: Carnivore):
        allc, disc, _ = self.cfg["ir_start"]
        u = self.ir_rng.random()
        c.g, c.b = (1.0, 1.0) if u < allc else (1.0, 0.0) if u < allc + disc else (0.0, 0.0)
        c.views = {}

    def _ir_child_genes(self, child: Carnivore, parent: Carnivore):
        g, b = parent.g, parent.b
        if self.ir_rng.random() < self.cfg["ir_mu"]:
            g = min(1.0, max(0.0, g + self.ir_rng.normal(0.0, self.cfg["ir_sigma"])))
        if self.ir_rng.random() < self.cfg["ir_mu"]:
            b = min(1.0, max(0.0, b + self.ir_rng.normal(0.0, self.cfg["ir_sigma"])))
        child.g, child.b, child.views = g, b, {}
        child.ir_parent = parent.carnivore_id     # logging only (no draws)

    def _spawn_carnivore(self) -> bool:
        ok = super()._spawn_carnivore()
        if ok and self.ir_on:
            self._ir_founder_genes(self.carnivores[-1])
        return ok

    def _handle_carnivore_reproduction(self):
        if not self.ir_on:
            return super()._handle_carnivore_reproduction()
        # ErlWorld's FSA branch, copied, plus gene inheritance (parent is known here only)
        newborns = []
        for carnivore in self.carnivores:
            if not carnivore.alive or carnivore.energy < self.cfg["carnivore_reproduction_energy_threshold"]:
                continue
            if len(self.carnivores) + len(newborns) >= self.cfg["max_population_cap"]:
                continue
            cell = self._nearest_empty_adjacent(carnivore.row, carnivore.col)
            if cell is None:
                continue
            cost = self.cfg["carnivore_reproduction_energy_cost"]
            carnivore.energy -= cost
            child_energy = cost if self.cfg.get("carnivore_energy_conserving_birth") else self.cfg["initial_energy_carnivore"]
            row, col = cell
            child = Carnivore(carnivore_id=self._next_carnivore_id, row=row, col=col, energy=child_energy,
                              health=self.cfg["initial_health_carnivore"], generation=carnivore.generation + 1,
                              born_step=self.current_step, ctype=carnivore.ctype)
            self._ir_child_genes(child, carnivore)
            self.type_births[carnivore.ctype] += 1
            self._next_carnivore_id += 1
            self.carnivore_births += 1
            newborns.append(child)
            self.occupant[(row, col)] = child
        self.carnivores.extend(newborns)

    # ---- sharing ----
    def _resolve_carnivore_action(self, carnivore: Carnivore, action: int):
        bite = self.ir_on and self._ir_is_bite(carnivore, action)
        super()._resolve_carnivore_action(carnivore, action)
        if bite and carnivore.alive:
            self.ir_stats["bites"] += 1
            self._ir_share(carnivore)

    def _ir_is_bite(self, carnivore: Carnivore, action: int) -> bool:
        """True iff ErlWorld's resolver will take a corpse bite (same branch order: bounds, wall/tree, agent,
        carnivore, corpse), including bites at max energy."""
        dr, dc = _DIRS[action]
        tr, tc = carnivore.row + dr, carnivore.col + dc
        if not (0 <= tr < self.grid_size and 0 <= tc < self.grid_size):
            return False
        if self.terrain[tr, tc] in (TERRAIN_WALL, TERRAIN_TREE):
            return False
        if isinstance(self.occupant.get((tr, tc)), (Agent, Carnivore)):
            return False
        return (tr, tc) in self.corpses

    def _ir_near(self, c: Carnivore) -> list[Carnivore]:
        R = self.cfg["ir_radius"]
        out = []
        for dr in range(-R, R + 1):
            for dc in range(-R, R + 1):
                if dr == 0 and dc == 0:
                    continue
                occ = self.occupant.get((c.row + dr, c.col + dc))
                if isinstance(occ, Carnivore) and occ.alive:
                    out.append(occ)
        return out

    def _ir_share(self, donor: Carnivore):
        near = self._ir_near(donor)
        if not near:                        # encounter gate stays local (same encounter frequency in both designs)
            return
        cfg, rng = self.cfg, self.ir_rng
        if cfg["ir_global"]:                # kin check: recipient uniform among all other living carnivores
            pool = [c for c in self.carnivores if c.alive and c is not donor]
            rec = pool[int(rng.integers(0, len(pool)))]
            if rec not in near:
                near = near + [rec]         # the recipient still observes (as in the local design)
        else:
            rec = near[int(rng.integers(0, len(near)))]
        self.ir_stats["encounters"] += 1
        g_, b_ = (1.0, 0.0) if cfg["ir_neutral"] else (donor.g, donor.b)   # neutral control: genes not expressed
        pr = g_
        if rng.random() < cfg["ir_q"]:
            if cfg["ir_arm"] == "test":
                target = rec
            else:
                others = [c for c in self.carnivores if c.alive and c is not donor and c is not rec]
                target = others[int(rng.integers(0, len(others)))] if others else rec
            if donor.views.get(target.carnivore_id, 1) == 0:
                pr = b_
        intends = rng.random() < pr
        log = cfg["ir_log"]
        if log is not None and log[0] <= self.current_step < log[1]:   # relatedness logging only (no draws)
            dp, rp = getattr(donor, "ir_parent", None), getattr(rec, "ir_parent", None)
            kin = 1 if (dp == rec.carnivore_id or rp == donor.carnivore_id) else 2 if (dp is not None and dp == rp) else 0
            self.ir_pairs.append((self.current_step, donor.g, rec.g, kin, rec.carnivore_id in donor.views,
                                  self.current_step - rec.born_step, rp == donor.carnivore_id, rp is None))
        helped = False
        if intends:
            self.ir_stats["intended"] += 1
            fail = rng.random() < cfg["ir_e"]
            if donor.energy < cfg["ir_c"]:
                self.ir_stats["unable"] += 1
            elif not fail:
                helped = True
                donor.energy -= cfg["ir_c"]
                rec.energy = min(rec.energy + B_OVER_C * cfg["ir_c"], cfg["max_energy_carnivore"])
                self.ir_stats["helped"] += 1
        for w in near:                      # includes the recipient (its own view of itself: good)
            if rng.random() >= cfg["ir_o"]:
                continue
            self.ir_stats["observations"] += 1
            if w is not rec:
                self.ir_stats["obs_nonrec"] += 1   # counter only (no draws)
            good = helped or w.views.get(rec.carnivore_id, 1) == 0
            if rng.random() < cfg["ir_a"]:
                good = not good
            w.views[donor.carnivore_id] = 1 if good else 0

    def ir_gene_stats(self) -> dict:
        living = [c for c in self.carnivores if c.alive]
        if not self.ir_on or not living:
            return {"n": len(living)}
        g = np.array([c.g for c in living])
        b = np.array([c.b for c in living])
        cls = np.bincount([gene_class(x, y) for x, y in zip(g, b)], minlength=4) / len(living)
        return {"n": len(living), "mean_g": float(g.mean()), "mean_b": float(b.mean()), "disc": float(cls[0]),
                "uncond": float(cls[1]), "defect": float(cls[2]), "other": float(cls[3])}
