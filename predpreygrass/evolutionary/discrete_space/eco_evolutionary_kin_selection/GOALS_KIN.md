# Goals of the kin selection line in PPG (restart, 2026-12-15)

**Closed by the user on 2026-12-16, goal not reached** (closing decision at the end).

The user asked to start over and fix the goals in one place. Every later step is checked against this page. Earlier work in this module
(KS-00 to KS-04, the ageing screens, the kin-only paper screen and forks) stays as background; it is summarised below, not continued.

## The user's choices (2026-12-15)

| Choice | Decision |
|---|---|
| Kind of help | **costly help by fertile adults**: the helper loses offspring by helping (a real dilemma) |
| How helpers find kin | **by place only**: help goes to neighbours; relatives are neighbours because newborns stay near their mother. No recognition |
| World | **a smaller PPG world**, so that the tests can finish |
| Which result counts | not chosen; by default (CLAUDE.md): a measured milestone first, then level 2 as fallback and level 1 as the target |
| How levels 1 and 2 are tested | **growth of a rare lineage over a fixed time** (about 5 generations) against neutral markers, instead of full takeover (rho_C > 1/N): the user's decision, 2026-12-15, because full takeovers take too long |

## Goal

In a PPG ecology (predators eating prey, energy, starvation, births from energy), a heritable help behaviour of fertile predators that:

1. **costs the helper** (fewer own offspring than a non-helper in the same place);
2. **benefits neighbours** through the ecology (energy, survival, births), not by a rule we set;
3. **level 1 (target)**: starting rare, spreads beyond chance while non-helpers keep arising by mutation (a rare helper fixes more often
   than a neutral marker, rho_C > 1/N, and more often than a rare non-helper among helpers, rho_C > rho_D); **level 2 (fallback)**:
   once common, rare non-helpers are selected out;
4. **fails without relatedness**: in the control (newborns placed on a random cell, everything else the same) the same help is lost.

Invaders named in advance: unconditional non-helpers (by mutation); partial helpers (helping less), since help is a number that evolves.

## Why this is hard (known before starting)

- **Kin competition can cancel help by place** (Taylor 1992): where relatives stay together, they also compete with each other, and in the
  simplest case the two effects cancel exactly. Escape routes known from theory and our own models: empty sites to fill, a population
  size that can grow where help is given (elastic density), overlapping generations, and competition that spreads farther than help.
  PPG has an elastic population (predator numbers follow prey), which is a possible escape, not yet measured.
- **In simple models it works**: Alizon & Taylor (empty-site islands, met 20/20, control 0/20), Kanwal & Gardner (met 10/10, shuffle 0/10),
  the kin ladder rungs (viscosity, overlapping generations, energy) in EvolvedCooperation. **In ecological ports it mostly failed**:
  Mitteldorf & Wilson (costly help from rare 0/50), the continuous PPG kin line (help was not rare and nearly free).
- **Energy gifts between fertile adults are worth little in PPG**: with births at an energy threshold, a unit of energy is worth about
  as much to the receiver as to the giver (b/c about 1 in three earlier screens). With relatedness to a neighbour of about 0.35, Hamilton's
  rule needs b/c above about 3. A gift to a predator close to starving was worth 2.3-5.1 times its cost (rescue-gift screens): a
  candidate, but it was rare.
- **Tests that cannot finish**: with about 475 predators and generations of about 73 steps, one neutral fixation trial takes about an
  hour; thousands are needed. Hence the smaller world.

## Milestones, in order (each needs the user's approval to start; one new ingredient at a time)

| | Milestone | Passes when | Rough chance |
|---|---|---|---|
| M0 (passed 2026-12-16) | **Small world**: a reduced PPG world (smaller grid, fewer predators, prey kept simple) | predators persist in most runs, and a neutral marker's fixation trials resolve fast enough for at least 2,000 trials per arm overnight (entry check 8) | ~70% |
| M1 | **Theory screen, measured**: a costly help of fertile adults by place, with b, c and r measured in M0's world as regressions on a help gene, after competition | r x b clearly above c (bar fixed in its pre-registration), and the control (random birth place) gives r about 0 | ~25% |
| M2 | **Level 2**: invasion trials of rare non-helpers in a helping population, with the control | non-helpers fix less often than neutral; not so in the control | ~35% if M1 passes |
| M3 | **Level 1**: rare helpers in a non-helping population, non-helpers arising by mutation, with the control | rho_C > 1/N and rho_C > rho_D; not in the control | ~25% if M1 passes |

Overall chance of level 1: about 5%; of level 2: about 8%. Based on the record above (simple models pass, ecological ports mostly fail,
energy gifts worth little).

**Candidate helps for M1** (to choose in its pre-registration): a gift to a neighbour close to starving (worth more than its cost
earlier); help in catching prey (raises the food brought in, not only moved; entry check 3); feeding a neighbour's young.

## Budget and hard stop

Agreed by the user (2026-12-15): M0 and M1 at most 3 attempts each; if M1 fails, the line stops (no tuning downward). M2 and M3 one registered
attempt each. Compute: about one night per milestone.

## Eight entry checks (CLAUDE.md section 3), status now

1 cheating pays at the level reached: by design (costly help), to be shown in M1. 2 benefit above cost when rare and common: M1. 3 more
food instead of moving it: missing for gifts, possible with help in hunting. 4 protection acts often: by place, every step. 5 strict vs
lenient: not applicable (no conditional strategy). 6 evolving traits from the start: yes (help amount evolves, partial helpers included).
7 recovery: not applicable. 8 control loses cooperation and tests finish: M0 and the random-birth-place control.

## Closing decision (2026-12-16): line closed by the user, goal not reached

The user closed the kin line on 2026-12-16, at its agreed hard stop: M1 (Hamilton's rule shown for one costly help) was not reached, so M2 and M3
(levels 2 and 1) were never built. No help gene was tested.

| Step | Result |
|---|---|
| M0, small world | passed: predators persist, the growth test fits in one night, neighbours related by place (r 0.30, random birth places 0.005) |
| Paper comparison of four helps | none shown to clear the corrected bar (b/c ≥ 8.8, with competition between relatives counted) |
| Energy to newborn neighbours | stopped at halfway: b/c 2.9 (interval up to 34), inconclusive |
| Helpless infants (new life history), gift to any dependent infant | stopped at halfway: b/c 1.7 (interval 0.6 to 9.3), inconclusive |
| Gift only to hungry infants | stopped at halfway: b/c 1.0 (interval 0.6 to 2.9), this candidate falls short |
| Value of a weaned infant (measured) | about 2.3 descendants per extra infant weaned (interval 1.1 to 3.6); about 15 needed at the lowest cost measured |

**What was learned:**
- In the two screens with infants, the halfway interval of the cost of losing energy to fertile adults lay above 0, so a dilemma appears possible.
- But the point estimates of an energy gift's benefit over cost were about one to three (two of three screens inconclusive). Rescuing hungry
  infants gained about 2.3 descendants per extra infant weaned (a measured gain, not the value of survival alone), against about 15 needed.
- One tentative interpretation, not demonstrated: in PPG's energy rules a saved life is worth roughly as much as the energy it costs. Local
  competition takes a part of the gain.
- This closes the tested approach: energy gifts chosen by place (and hunger). It does not establish that no form of help could work.

Reopening needs the user's approval. Details: [kin_selection_small_world/RESULTS.md](../kin_selection_small_world/RESULTS.md) and
[kin_selection_helpless_young/RESULTS.md](../kin_selection_helpless_young/RESULTS.md). The branch `research/kin-selection-ks00-02` stays unmerged
(the user's standing instruction).
