# Pilot: standing that can be regained

**Status: fixed 2026-12-13, before any run of the repaired rule.** Approved by the user on 2026-12-13 ("go ahead with 1"), after the second check was closed. A pilot decides only whether a
full test is worth registering; it cannot show a goal level.

- **Goal:** level 2 (once giving is common, rare non-givers are selected out), including while non-givers keep arising.
- **Why:** in the second check ([RESULTS.md](RESULTS.md) section 2) inherited standing kept out single non-givers, but with mutation giving lasted in 0 of 40 runs. Good standing could only be earned by
  helping somebody in good standing, so once nobody had it, it was gone for good.
- **The repair, the only change:** a gift to anybody earns good standing. Refusing somebody seen in good standing still costs it; refusing somebody in bad standing still changes nothing.
  Conditional givers still refuse those in bad standing, so when nobody is in good standing only always-givers (kept arising by mutation) can restart it.
- **Chance:** pilot goes on ~25%; then level 2 in this world ~50%; then ~10% in full PredPreyGrass. The main doubt: non-givers were already in the majority before standing ran out.
- **Runs:** family standing, starting with all givers, as `from_giving` in [PREREG_COMPETE.md](PREREG_COMPETE.md) (mutation 0.01, 10,000,000 steps): 28 with true and 28 with shuffled
  standing, seeds of their own.
- **Go on** if giving lasts (criterion 4 there: non-givers plus half-givers at most 0.25 in at least 9 of the 10 judged stretches and in the last one) in at least **14 of 28** true runs. A full
  registered test then follows, with new seeds. **Otherwise stop for good:** no further repair of this rule.
- **Reported:** the shuffled runs, mean shares of types, gifts made.

```
.conda/bin/python -m predpreygrass.evolutionary.continuous_space.rescue_gift_simulation.pilot_repair
```
