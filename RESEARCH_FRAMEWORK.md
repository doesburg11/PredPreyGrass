# Research framework: questions, worlds and levels

Adopted 2026-12-19 (user's decision). Applies to PredPreyGrass, EvolvedCooperation, LearnedCooperation and
human-cooperation-site. The rules in [CLAUDE.md](CLAUDE.md) section 1 summarise it; where they differ, this file
defines the levels and CLAUDE.md the goal and working rules.

## 1. Three dimensions

1. **Question** (rows of the research map, Display 1 on the front page)
   - **1. When does cooperation arise, and when does it last?** Asked twice: through evolution alone, and through learning alone.
   - **2. How do nature and nurture combine?** Evolution and learning in one model. Mostly survival and bodies, not cooperation.
   - **Goal row: questions 1 and 2 together.** Cooperation studied with evolution and learning acting together. This is a place on the map, not the target: the **target** is level 1 for cooperation among predators, reached by any process (PredPreyGrass/CLAUDE.md section 1, where evolution plus learning is a means).
2. **World** (columns): simple worlds (Moran processes, matrix games), ecological worlds (space, resources), PredPreyGrass (the main world; predators stand for humans).
3. **Level** (the outcome), for question 1 and the goal only. Question 2 has its own measures (survival, trait evolution against a control).

## 2. Two parts, three levels

Question 1 has two parts. Each experiment reports both parts separately, as **passed, failed, inconclusive or not tested**:

- **Arises:** cooperation rises from a rare or low start, clearly above a control.
- **Lasts:** once cooperation is common, the tested defectors do not pay and do not spread.

An experiment is labelled by the **highest level** it reached; the parts it passed are always reported next to the label.

| Level | Requires |
|---|---|
| Initiation | the cooperative act occurs or is found at all (a precondition, not a level) |
| **Level 3** | arises |
| **Level 2** | lasts |
| **Level 1** (the target) | arises **and** lasts, in the same setting against the same invaders, **and** cooperation starting rare keeps holding while defectors keep arising |

So an experiment that passes both parts but not the level-1 run is labelled level 2, with "arises: passed" beside it.

**Order.** Level 1 includes levels 2 and 3 by definition. Levels 2 and 3 are separate halves: neither includes the other. In some models cooperation resists invasion but cannot start from rare (some direct-reciprocity models); in others it starts but defectors stay alongside it. Level 2 ranks above level 3 by value to the goal, not by difficulty: the project asks whether cooperation lasts when cheating is tempting.

**Partial tests** (added 2026-12-19, user's decision). A part that passed only a weaker comparison than its definition asks for is a **partial test**. It is reported as "partial tests point to level 3" (or 2, or 1) next to the label, never as the level itself, and the entry names what was missing. Examples for arises: a rise above place-free chance (learning; for example the share of all time with a partner near), or a rise against a mechanism-off control or neutral markers but not both, or from a low start of the whole population rather than rare lineages (evolution). For lasts: invaders losing against a control without the full protocol (for example no neutral markers, or no repeated introductions). The level itself needs the full test of section 4.

**Failed** (added 2026-12-19, user's decision). A part has failed when its test ran and missed its registered criterion, or, in an exploratory test without one, showed no detectable effect against its control or null baseline. That does not always mean cooperation was gone; the entry says what was measured. **Inconclusive**: the test ran but could not tell (for example neutral trials did not finish). **Not tested**: the line stopped before the test.

**Not a level.**
- *Spread from a foothold:* cooperation grows only from a seeded group or cluster. Reported by that name; weaker than "arises".
- *Persistence without defectors:* cooperation lasts only because no defectors appear. Retired as a target on 2026-12-11; reported descriptively.

**Dates of the labels.** Records before 2026-12-19 keep their wording and verdicts. They were judged with the older criteria (rho against 1/N, maintenance described as an ESS, levels not defined as nested), so they are not re-graded automatically; a re-grade is a separate, dated step. The first re-grade (2026-12-19, the Experiment Map's cooperation entries, records read without new runs) is in [REGRADE_2026-12-19.md](REGRADE_2026-12-19.md). "Level 3" before 2026-12-11 meant persistence without defectors; from 2026-12-19 it means "arises".

## 3. The dilemma

Every cooperation experiment gets **two labels**: whether there was a temptation to cheat (the dilemma: yes or no), and how far cooperation got (the level). Mutual benefit is the answer "no" to the first question; it is not a level.

| | Level 3: arises | Level 2: lasts | Level 1: both |
|---|---|---|---|
| **Dilemma: yes** (the hard case) | cooperators rise, defectors stay alongside | defectors lose once cooperation is common | **the target** |
| **Dilemma: no** (mutual benefit, the easy case) | rare: without a temptation, defectors have no reason to stay | for example the stag hunt with inherited defectors | possible without any mechanism |

An experiment is reported with both labels, for example "level 2, no dilemma". The target is "level 1, dilemma".

The dilemma is measured **with the protecting mechanism switched off**: inside a mixed group a defector does better than a cooperator, while a group of cooperators does better than a group of defectors. With the mechanism on, the defector's advantage is meant to disappear; that is what "lasts" tests.

- Where cooperating pays the cooperator directly even with no mechanism (mutual benefit), a level is reported with the mark **"no dilemma"**. It counts, but it is the easy case: without a temptation, defectors earn less, so "lasts" can pass without any mechanism. Mutual benefit is a mark next to a level, not a level of its own; it often comes with level 2 or 1, not with level 3, because level 3 (defectors stay alongside) needs a temptation to defect.
- A new line starts only if its design has a dilemma.
- For every level claimed in PredPreyGrass, the core test also applies (PredPreyGrass/CLAUDE.md section 6): predators reproduce more with cooperation than without it, and cooperators are not out-reproduced by defectors living among them.

## 4. Definitions per process

### Evolution (inherited strategies; births, deaths, mutation)

- **Initiation:** free where strategies are fixed types; a real question where genes shape a policy and the cooperative act must be reachable by mutation.
- **Rare:** a number **and placement** of cooperators fixed in advance (single mutants, or a few scattered ones). A seeded cluster is a foothold, not rare.
- **Arises (initial invasion):** rare cooperators' lineages grow faster than neutral marker lineages introduced the same way (same number, placement and ages), and with the mechanism removed or its information shuffled they do not.
- **Lasts (resistance to the tested invaders):** in a resident cooperative population, each invader of the named set, introduced rare and repeatedly, (a) does not grow faster than neutral markers introduced the same way and (b) fixes less often than they do (rho_D below the neutral rate); with the mechanism removed or shuffled, the same invaders grow and take over. This is resistance to the invaders tested, not a general ESS claim.
- **Level 1:** arises and lasts both pass; and in a run where defectors keep arising by mutation or immigration, cooperation starting rare rises and stays above a pre-registered floor to the end. Where fixation is measured: rho_C above the neutral rate and above rho_D.
- **Neutral rate:** 1/N only in a fixed-size population where individuals are interchangeable; otherwise measured with neutral markers under the same introduction protocol. Fixation is measured with later mutation switched off; continuing mutation is the separate level-1 run.

The current wording in PredPreyGrass/CLAUDE.md (rho_C > 1/N and rho_C > rho_D) does not by itself imply "lasts": with N = 100, rho_C = 0.03 and rho_D = 0.02 meet it while defectors fix twice as often as neutral. Defining level 1 as "both parts pass" closes that gap.

### Learning (policies change within a lifetime; no selection)

- **Initiation:** a real question: from a low start, do the learners find the cooperative act at all?
- **Low start:** cooperation per opportunity below a pre-registered ceiling at the start, checked in every arm: untrained policies, or policies first trained to defect where untrained ones already cooperate by accident.
- **Arises:** from a low start, cooperation per opportunity rises above a same-batch **benefit-removal control** (identical, except that cooperating gives no extra benefit) by a pre-registered margin, on saved policies evaluated on held-out seeds. Chance (for example random placement) is not the test: it ignores that agents gather where the food is. A rise above it counts as a partial test (section 2).
- **Lasts:** once cooperation is established, the named invader set is introduced repeatedly over many seeds: at least a fixed defector, an exploiter trained against the cooperating agents, and where relevant cheaters of the mechanism itself. A deviating policy, in the same role and starting state as a cooperative one, earns no more than the cooperative policy on the payoff that matters (food, survival or births, not shaped reward); and cooperation stays above a floor or recovers within a pre-registered time. Where a mechanism is named, a **mechanism-off control** shows the same invaders gaining.
- **Level 1:** arises and lasts both pass, with invaders introduced during training, while cooperation is still rising, and cooperation holds at the end.

In learning, defectors are not "selected out": "lasts" means that deviating does not pay and cooperation is kept or restored.

### Both processes (the goal row)

Each pre-registration states what is inherited and what is learned. Both kinds of invader count: defectors that arise by mutation, and exploiters trained against the cooperators. "Arises" and "lasts" are tested under the combined dynamics. Level 1 there means: starting rare, cooperation rises and holds to the end while defectors keep arising by mutation **and** trained exploiters keep being introduced, on the same schedule as registered. A claim that evolution and learning work better together also needs the evolution-only and learning-only arms of question 2.

## 5. What every pre-registration specifies

- **Controls:** the benefit-removal control (for "arises" in learning) and the mechanism-off or shuffled control (for "lasts"), from the same batch and code version.
- **Named invader set:** at least unconditional defectors; where relevant, cheaters of the mechanism itself (free riders on punishment, fake tags or signals, unconditional cooperators that let defectors back in, partial cheaters).
- **Introduction protocol:** number, placement, timing and frequency of introductions; the mutation distribution; whether residents keep learning during an attack.
- **Neutral baseline:** how it is measured under that protocol.
- **Measures and bars:** the payoff and its horizon; cooperation per opportunity; ceiling, margin, floor and recovery time.
- **Trained exploiters:** what they observe and can do, their objective, training budget, restarts, and validation on separate seeds.
- **Inconclusive results:** how runs that do not resolve, or end in extinction, are counted; they never count as passes or as failed invasions.
- **Repeated invasions over many seeds** for "lasts" and level 1; one surviving run is not stability.
- **Scope:** every verdict names the invaders and the regime tested.

## 6. Where it shows

- **Display 1:** the label of question 1 (and of the goal row) names its parts: *arises (level 3) · lasts (level 2) · both (level 1)*. Rows and columns stay as they are.
- **Experiment Map** (Evidence So Far): each cooperation entry shows its level, dilemma mark, "arises" and "lasts" separately, next to its pass/fail colour (since 2026-12-19).
- **Question wording** everywhere: "When does cooperation arise, and when does it last?"
