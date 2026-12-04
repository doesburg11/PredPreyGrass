"""Rung 4 on the grid: kin tag vs falsebeard (DESIGN.md, pre-registered 2026-12-03).

KinTagWorld is IrWorld (eco_evolutionary_ir_sharing) with reputations off and, from the switch step on, one of five
recipient rules. IrWorld is not edited.

- Every carnivore carries a family label and a beard bit, in every arm, drawn from a separate generator (seed
  namespace KT_SEED_NAMESPACE), so the world's and IrWorld's own random streams are the same in every arm:
  - label: founders and immigrants get a new unique label; a newborn copies its parent's label, or with probability
    kt_split gets a new unique one (a new branch);
  - beard (inherited): founders and immigrants have it iff g >= 0.5; a newborn copies its parent's beard. Converted
    defectors keep theirs (the falsebeard arm's beard);
  - the green beard arm uses g >= 0.5 itself, read at the moment of help (only helpers wear it).
- Before the switch every arm calls IrWorld's sharing unchanged (local recipient within ir_radius), so the arms are
  identical step for step until then.
- The switch happens at the end of step kt_switch_step, right after IrWorld's conversion of defectors
  (ir_invade_step, the same step). From the next step on, after a carcass bite with someone within ir_radius
  (encounter gate unchanged), the recipient is drawn uniformly from the arm's pool:
    local        other living carnivores within ir_radius
    global       all other living carnivores
    kin_tag      all other living carnivores with the donor's label
    falsebeard   all other living carnivores with the donor's inherited beard
    green_beard  all other living carnivores whose g >= 0.5 equals the donor's
  An empty pool: no help, no cost (counted). Otherwise the donor intends to help with probability g; the help fails
  with probability ir_e or if the donor has less than ir_c energy; a help moves ir_c from donor to recipient times
  B_OVER_C (capped), as in IrWorld. No views, no observers.
- Logging only (no draws): in the window kt_log, each decision's donor g, recipient g and pedigree link.
"""

from __future__ import annotations

import numpy as np

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.world import Carnivore
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_ir_sharing.world import B_OVER_C, IrWorld

KT_SEED_NAMESPACE = 0x4B1D7A6
ARMS = ("local", "global", "kin_tag", "falsebeard", "green_beard")
KT_DEFAULTS = {"kt_arm": "local", "kt_switch_step": 20_000, "kt_split": 0.05, "kt_log": None}


class KinTagWorld(IrWorld):
    def __init__(self, config: dict, rng: np.random.Generator):
        cfg = {**KT_DEFAULTS, **config}
        assert cfg["kt_arm"] in ARMS, cfg["kt_arm"]
        assert cfg.get("ir_sharing"), "KinTagWorld needs ir_sharing on"
        self.kt_rng = np.random.default_rng(np.random.SeedSequence([int(cfg["seed"]), KT_SEED_NAMESPACE]))
        self.kt_next_label = 0
        self.kt_switched = False
        self.kt_stats = {"encounters": 0, "no_match": 0, "intended": 0, "helped": 0, "carnivore_steps": 0}
        self.kt_pairs = []
        super().__init__(cfg, rng)

    # ---- tags ----
    def _new_label(self) -> int:
        self.kt_next_label += 1
        return self.kt_next_label - 1

    def _ir_founder_genes(self, c: Carnivore):
        super()._ir_founder_genes(c)
        c.label = self._new_label()
        c.beard = c.g >= 0.5

    def _ir_child_genes(self, child: Carnivore, parent: Carnivore):
        super()._ir_child_genes(child, parent)
        child.label = self._new_label() if self.kt_rng.random() < self.cfg["kt_split"] else parent.label
        child.beard = parent.beard

    # ---- switch ----
    def step(self):
        super().step()  # IrWorld converts defectors at the end of ir_invade_step
        if not self.kt_switched and self.current_step == self.cfg["kt_switch_step"]:
            self.kt_switched = True
        if self.kt_switched:
            self.kt_stats["carnivore_steps"] += sum(c.alive for c in self.carnivores)

    def _pool(self, donor: Carnivore, near: list[Carnivore]) -> list[Carnivore]:
        arm = self.cfg["kt_arm"]
        if arm == "local":
            return near
        others = [c for c in self.carnivores if c.alive and c is not donor]
        if arm == "global":
            return others
        if arm == "kin_tag":
            return [c for c in others if c.label == donor.label]
        if arm == "falsebeard":
            return [c for c in others if c.beard == donor.beard]
        return [c for c in others if (c.g >= 0.5) == (donor.g >= 0.5)]

    def _ir_share(self, donor: Carnivore):
        if not self.kt_switched:
            return super()._ir_share(donor)
        near = self._ir_near(donor)
        if not near:
            return
        cfg, rng = self.cfg, self.ir_rng
        self.kt_stats["encounters"] += 1
        pool = self._pool(donor, near)
        if not pool:
            self.kt_stats["no_match"] += 1
            return
        rec = pool[int(rng.integers(0, len(pool)))]
        log = cfg["kt_log"]
        if log is not None and log[0] <= self.current_step < log[1]:
            dp, rp = getattr(donor, "ir_parent", None), getattr(rec, "ir_parent", None)
            kin = 1 if (dp == rec.carnivore_id or rp == donor.carnivore_id) else 2 if (dp is not None and dp == rp) else 0
            self.kt_pairs.append((self.current_step, donor.g, rec.g, kin))
        if rng.random() < donor.g:
            self.kt_stats["intended"] += 1
            fail = rng.random() < cfg["ir_e"]
            if donor.energy >= cfg["ir_c"] and not fail:
                donor.energy -= cfg["ir_c"]
                rec.energy = min(rec.energy + B_OVER_C * cfg["ir_c"], cfg["max_energy_carnivore"])
                self.kt_stats["helped"] += 1

    def defector_share(self) -> tuple[int, float]:
        living = [c for c in self.carnivores if c.alive]
        return len(living), (sum(c.g < 0.5 for c in living) / len(living) if living else float("nan"))
