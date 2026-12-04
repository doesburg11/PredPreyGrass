# eco_evolutionary_kin_selection: design

A ladder from the continuous PredPreyGrass world towards kin selection: one new
mechanism per rung, and a gate at each rung that decides whether the next one is
built. Written 2026-12-02. Rung 0 is built. Rungs 1-5 are planned, not
pre-registered: each one gets its own pre-registration (settings, runs, tests,
stop rule) here before its code is written.

**Result (2026-12-03):** the rung 0 gate and the rung 1 screen both said stop,
so the ladder ends at rung 0. See [RESULTS.md](RESULTS.md). The text below is
the design as written before the run, not changed afterwards.

## Why

- **Kin selection** (Hamilton 1964): a helping act that costs the helper c and
  gives the recipient b can spread when r b > c, where r is the genetic
  relatedness of recipient to helper, measured against the population.
- **The open question from the discrete world.** `eco_evolutionary_ir_sharing`
  (closed 2026-12-02) found helping kept up by help to nearby relatives (r 0.88
  among local pairs vs 0.08 global), with no evidence that reputations were
  needed. It could not tell shared descent apart from like types just
  clustering in space. This ladder is built so that rung 4 can.
- **Why continuous space is a real test, not a copy.** In the grid, offspring
  stay near parents for a long time. Here hunters move up to 5 units per
  physics step on an 800 × 800 torus, and founders are scattered at random at
  every reset. Families may mix too fast for local relatedness to build up. If
  so, the ladder stops at rung 0, and that is a result in itself.

## Base world

[eco_evolutionary_deer_stag_hunt](../eco_evolutionary_deer_stag_hunt/)'s touch world,
not changed:

- hunters carry four heritable genes (`a_hunter`, `a_young`, `a_adult`,
  `neutral`); a newborn copies its parent's genes plus N(0, 0.05) per gene
  (asexual);
- a newborn appears 2 body radii (32 units) from its parent;
- each episode's founders are the previous episode's survivors (or recent
  births after an extinction), placed at random positions;
- at most 50 hunters; episodes of 8000 physics steps;
- section 3's runs (`main3_L1-6`, `main3_B1-6`) give learned hunters and deer
  that coexist, trained together.

This module never edits that module (its `run_main_3.sh` refuses to run if its
code changed), and reuses its environment by subclassing.

## The ladder

| Rung | Adds | Gate to go on |
| --- | --- | --- |
| 0 | measurement only: family links, positions, catches | relatives cluster: near-pair excess r ≥ 0.1 (below) |
| 1 | theory screen: Hamilton's rule with rung 0's catch-recipient r | the b / c needed, with margin, is one the world can carry (four checks, below) |
| 2 | an unconditional helping gene, evolution only | helping rises above a neutral-gene control and fails with a global recipient |
| 3 | birth placement: next to the parent vs at random | helping collapses when births are random (r ≈ 0) |
| 4 | a visible tag and a conditional gene; tag decoupled from genes in some runs | kin recognition vs green beard told apart |
| 5 | nature, nurture and both: helping gene (E), learned share action (L), both (B) | the evolved pull to share with kin survives a selfish learner, with an inclusive-reward positive control |

### Rung 1: theory screen (pre-registered 2026-12-02)

Pre-registered in full at the end of this file ("Rung 1"), before rung 0 has run. As in the stag
hunt's section 4 and deer_food_sharing, a failed screen stops the ladder before
any training.

### Rung 2: unconditional helping gene (planned)

- After each catch, a hunter gives energy to the nearest other hunter within
  `kin_help_radius` (the recipient rung 0 already logs), with probability set
  by a heritable gene h. Cost c to the giver, benefit b to the recipient.
- c = 0.5 energy and b = k c, with k swept around rung 1's k* (the grid is
  set in rung 2's pre-registration).
- Movement: rung 0's L-arm policy and its deer, frozen. Only h evolves, so the
  world the gene meets is the one rung 0 measured.
- Controls, from ir_sharing: a neutral gene (drift); a recipient drawn from
  the whole population (the kin check: helping should not spread); an invasion
  test with non-helpers seeded at 30%.
- The strong test: sweep b / c and compare where helping starts to spread with
  rung 1's prediction.

### Rung 3: birth placement (planned)

The same as rung 2 with newborns placed at random. That switch acts directly
on r. Kin selection predicts helping fails. A sub-rung can add local
competition among kin (Taylor 1992), which can cancel the gain from staying
close together.

### Rung 4: kin recognition vs green beard (planned)

Moved to the grid after this ladder stopped:
[eco_evolutionary_kin_recognition](../../discrete_space/eco_evolutionary_kin_recognition/)
(pre-registered and run 2026-12-03: kin recognition supported).

A heritable visible tag and a conditional helping gene ("help if the tag is
like mine"). In some runs the tag is inherited apart from the helping gene,
so non-helpers can carry it. Recognition of real kin should survive that; a
green beard should be exploited.

### Rung 5: nature, nurture and both (planned)

**Question.** Does an evolved pull to share with kin survive a learner that is
rewarded for being selfish?

**The conflict.** The two levels are optimised for different things:

- the learner (PPO) maximises the hunter's own reward, its own energy and
  births. Sharing costs it, so learning alone should learn not to share;
- the helping gene is selected on inclusive fitness: help to relatives turns
  into births of relatives, who carry the same gene. Rungs 2-4 show whether
  it can spread when nothing learns.

**Arms**, as in the stag hunt module (nature, nurture, both):

| Arm | Sharing comes from | Expected under kin selection |
| --- | --- | --- |
| E, nature only | the helping gene h alone; no learning (rung 2's setting, frozen movement) | h rises, if rungs 0-2 passed |
| L, nurture only | PPO learns a share action; h inherited, not expressed | sharing learned away (selfish reward) |
| B, both | PPO plus h, which adds β · h to the share action's logit (as genes.py adds its bias to the movement logits) | the open question: h rises while the policy learns to cancel it, or h's pull survives |

- **The share action:** a second, binary action (share or not) taken at a
  catch, with the recipient fixed as in rungs 0-2 (the nearest hunter within
  `kin_help_radius`), so the learner chooses whether, not whom.
- **Movement** is learned in L and B as in the stag hunt's section 3, with
  deer learning alongside; E keeps rung 2's frozen movement. Whether E's
  movement should be frozen at L's or B's policy is decided in the
  pre-registration.
- **Positive control (nurture can do it):** an L run whose reward is own
  reward + r × the recipient's, r taken from rung 0. If even this does not
  learn kin-directed sharing, a failure of L or B says nothing about kin
  selection.

**Measures** (to be fixed in the pre-registration): the share rate at catches;
the relatedness of actual recipients (rung 0's catch-recipient measure, now for
real acts); h's trajectory against a neutral-gene control in E and B; and, in
B, a bias-off evaluation (h's pull switched off at evaluation, as the stag
hunt's section 3.5) to see whether the policy learned to oppose it.

**Warning from the stag hunt.** In its section 3 the innate bias and the
learned policy pulled in opposite directions, and the policy came to lean on
the bias rather than replace it. Rung 5 should expect a mixed result of that
kind and say in advance how it would be read.

## Rung 0: does continuous movement keep relatives together? (pre-registered 2026-12-02)

### Record

`kin_tracking.KinTrackingDeerStagHunt` is the stag hunt environment plus
bookkeeping. It draws no random numbers, so episodes equal the parent world's
for the same seed and actions (tested). Per episode it records:

- every hunter's parent: a birth link (1 birth) or, for a founder, the
  survivor whose genome it copies (0 births); none when the founder pool came
  from outside, as in evaluation, where founders are drawn from a checkpoint's
  pooled gene pool;
- genomes and birth steps;
- every 80 physics steps (10 decisions), every hunter's position;
- at every catch, for each catcher, the nearest other hunter within 128 units
  (deer_food_sharing's sharing radius): the recipient a rung-2 helping act
  would pick, and whether it was a co-catcher; and for rung 1, the catcher's
  energy before the catch, its share of the deer, its gain after the energy
  cap, and the recipient's energy. These fields were added before rung 0 ran;
  they change no measure of the gate (the screen's gate statistic was the same
  with and without them).

### Measures (`relatedness.py`)

- **Pedigree distance d:** births from one hunter to the other through their
  most recent common ancestor (parent-child 1, siblings 2, cousins 4).
  Reported: shares of pairs with d = 1, d ≤ 2, d ≤ 4.
- **Genetic r on the neutral gene:** over pairs, the mean of z_i z_j, with z
  standardised over the hunters alive in the same snapshot. The neutral gene
  is never expressed, so its similarity comes from descent alone.
- **The excess:** r over near pairs (< 128 units) minus r over all pairs of
  the same snapshots. All pairs average about −1 / (n − 1) in a snapshot of n
  hunters (−0.09 at n = 12), so the excess removes that small-population
  offset. It is the r that enters Hamilton's rule for help given to the
  nearest hunter, against a random hunter.
- Also reported, not tested: r by distance bin (0-64, 64-128, 128-200,
  200-400, ≥ 400); near pairs by time since reset (0-1000, 1000-2000,
  2000-4000, ≥ 4000 steps); catch recipients (all, co-catchers, bystanders);
  r far (≥ 400) and near minus far. Near minus far is not the gate: with few
  families, far pairs come out negative and inflate it (found while testing).

### Runs

- The final checkpoints of section 3's main runs, `main3_L1-6` and
  `main3_B1-6`, each with its own learned deer.
- 50 episodes per checkpoint, seeds 0-49, played exactly as the stag hunt's
  `evaluate.py` plays them (`run_rung0.py checkpoint`).
- Pooled per arm: 300 episodes for L, 300 for B.

### Gate

- **Statistic:** the excess r near − r all on the neutral gene, pooled over the
  arm's episodes, with a 95% bootstrap interval over episodes (2000 resamples,
  seed 0).
- **Go:** the L arm's interval lies at or above 0.1. The L arm decides because
  rung 2 freezes the L policy. Then Hamilton's rule can hold among near pairs
  for b / c ≤ 10.
- **Stop:** otherwise. The ladder ends at rung 0 and the result is reported.
  Rung 3's birth-placement switch is not used to rescue it.
- B is reported alongside, and does not decide.

### Limits, stated before running

- Evaluation founders come from a pooled gene pool, so founder-to-founder
  pedigree is unknown (founders start new lineages). Only births within the
  episode build pedigree; the neutral gene still carries older shared descent.
- A founder's parent (in screen mode and training) is found by matching its
  genome to the pool's rows exactly. Rows only match when they share an
  ancestor, unless the mutation rate is zero or all four genes sit at the bound.
- The snapshot interval (80 steps) and radii (128, 400) are fixed here and not
  tuned.

### Screen (done 2026-12-02, not the gate)

To check the pipeline without trained policies, `run_rung0.py screen` plays
hand-coded hunters (straight at the nearest deer in view, else cruise) and
hand-coded deer (flee, graze, cruise) in the touch world with lone touches
catching every young deer, 12 hunters and 20 deer. That setting was the third
tried in a 3-episode check; the first two lost hunters or deer within a few
hundred steps. In 30 consecutive episodes (seed 0) only 4 coexisted to the end,
so the screen population is small and unstable. Result: excess r near − r all
−0.015 (95% interval −0.060 to 0.027), r near −0.148, r all −0.133; pedigree
d ≤ 4 among near pairs 0.36, far 0.31. Hedged reading: with these hand-coded
hunters, relatives were not more related nearby than on average. Learned hunters
move differently, so this says nothing about the gate.

Rung 1 on the same screen (records rerun with the energy fields; the gate
statistic was unchanged): catch-recipient excess r 0.009 (95% interval −0.066
to 0.078), so r_low < 0 and k* is infinite; verdict stop (F1-F3 fail with an
infinite k_run). F0 passed: 48% of catch events had a recipient. Median
catcher gain 1.32; the cap never cut a gain.

## Rung 1: can the helping act pay here? (pre-registered 2026-12-02, before rung 0 ran)

### The act and the rule

- **The rung-2 act:** at a catch, the catcher gives c energy and the
  recipient, the nearest other hunter within 128 units (the one rung 0
  records), gains b = k c.
- **Hamilton's rule** with fitness taken as linear in energy: r b > c, that is
  r k > 1, so k must exceed k* = 1 / r.
- **Linear is a simplification.** Energy above the cap (24) is lost and
  energy near 0 decides survival, so a unit of energy is worth different
  amounts to different hunters. Rung 1 reports how often the cap bites, and
  rung 2 tests the real thing.

### Fixed in advance

| setting | value | why |
| --- | --- | --- |
| r | r_low, the lower end of the 95% interval of the catch recipients' excess r on the neutral gene | the recipients the act would really pick; the lower end, to be cautious |
| excess r per catch | z_c z_r + 1 / (n − 1) | the product against the all-pairs mean of the same n hunters (exactly −1 / (n − 1)) |
| k* | 1 / r_low | Hamilton's threshold |
| k_run | 1.25 k* | the k rung 2 needs for helping to pay with a margin |
| c | 0.5 energy | a tenth of a birth's cost: enough for selection to act on |
| bootstrap | 2000 resamples over episodes, seed 0 | as rung 0 |

### Pass (all four, on the L arm's pooled 300 episodes)

| check | condition | why |
| --- | --- | --- |
| F0, the act happens | at least 25% of catch events (one per catcher) have a recipient | otherwise selection on helping is too weak to beat drift |
| F1, a transfer, not a food source | k_run ≤ 5 | ir_sharing assumed b / c = 3; above 5 the act mainly makes energy |
| F2, rung 0's world still describes rung 2's | (k_run − 1) c ≤ the median catcher's gain at catches with a recipient | the act at most doubles a catch. Food creation itself cannot pass for kin selection: rung 2's global-recipient control creates the same energy |
| F3, the benefit is not lost to the cap | in at least 75% of those events the recipient's headroom (24 − its energy) is at least k_run c | a benefit lost to the cap is no benefit |

- **Pass:** rung 2 is pre-registered with c = 0.5 and k around k_run.
- **Stop:** the ladder ends at rung 1, with the failing checks reported.
  Nothing is retuned: not the margin, not c, not the radius.
- B is reported alongside and does not decide.
- Rung 1 counts only if rung 0's gate said go; it is computed on the same
  records either way (`rung1.py`, run by `launchers/run_gate.sh`).

### What the checks imply, worked out before any real run

F1 alone needs r_low ≥ 1.25 / 5 = 0.25. F2 binds harder when catches are
small: at the screen's median gain of 1.32, k_run ≤ 1 + 1.32 / 0.5 = 3.64, so
r_low ≥ 0.34. The learned hunters' catches may be larger or smaller; that is
measured, not assumed.

### How this setting changed while it was written

A first draft capped F2 at a quarter of the median gain. On the screen's
gains that would have needed r_low ≥ 0.76, near-clones, and it guarded
against something rung 2's control already covers. It was raised to one
(the act at most doubles a catch) before any real data. The screen's verdict
was stop under both, because its r_low is below 0.

## Follow-up A: can a family label make helping pay here? (pre-registered 2026-12-03)

Drafted 2026-12-03, after the ladder closed at rung 0 and after the grid's
rung 4 ([eco_evolutionary_kin_recognition](../../discrete_space/eco_evolutionary_kin_recognition/RESULTS.md))
found that recognising a family label kept helping up with recipients drawn
from the whole grid. Status: **pre-registered 2026-12-03**, agreed with the
user before any number was computed (`follow_a.py`).

**Result (2026-12-03): pass** (r_family 0.75, L arm); see RESULTS.md.
The text below is the design as frozen before the run.

### Why this is a new question, not a rescue

Rung 0 and rung 1 asked whether the **nearest** hunter at a catch is related
enough. They said no, and that stands; nothing here retunes their settings.
This screen asks about a **different act**: the catcher helps a **family
member anywhere** in the world (recognised by a family label, as in the grid's
kin tag arm), not the nearest hunter. It uses the same records, so it costs no
new simulation.

### The act

At each catch, the catcher gives c = 0.5 energy and a family member alive at
that moment, chosen uniformly, gains b = k c. A **family member** is another
hunter with pedigree distance d ≤ 4 within the episode (births through the
most recent common ancestor: parent and child 1, siblings 2, cousins 4).
Founders have no recorded parents in these records (their pool came from
outside), so families are only those built by births during the episode.

### Records and statistic

- The rung 0 records of `main3_L1-6` (300 episodes; decides) and `main3_B1-6`
  (300; reported alongside), as already run (`runs/rung0/` on the user's
  workstation).
- For each catch event: the catcher's family members in the position
  snapshot at or just before the catch. Excess r of that catch = the mean over
  those members of z_c z_m + 1 / (n − 1), with z the neutral gene standardised
  over the snapshot's n hunters plus the catcher (as rung 1).
- r_family: the mean excess over catch events that have at least one family
  member; 95% bootstrap interval over episodes (2000 resamples, seed 0);
  r_low its lower end.

### Pass (all three, on the L arm)

As rung 1, with k* = 1 / r_low and k_run = 1.25 k*:

| check | condition |
| --- | --- |
| F0, the act happens | at least 25% of catch events have a family member alive |
| F1, a transfer, not a food source | k_run ≤ 5 |
| F2, the ecology is kept | (k_run − 1) c ≤ the median catcher gain over all catch events |

- Rung 1's F3 (the recipient has room for the benefit) is **not** checked: the
  records hold the energy of the nearest hunter only, not of family members
  elsewhere. In rung 1 the cap almost never bit (headroom share 0.98-1.0).
- With rung 0's median gain (1.13), F2 alone needs k_run ≤ 3.27, so r_low ≥
  about 0.38. Worked out before computing.
- **Pass:** a continuous-space family-label build (a helping gene, family
  labels, a global-recipient control) is worth pre-registering.
- **Stop:** the continuous world is settled for kin selection with these
  ingredients; nothing is retuned (not d ≤ 4, not c, not the margin).

### Also reported (not part of the gate)

r_family by d = 1, d = 2, d ≤ 4 and any pedigree link; the share of catch
events with a family member; the mean number of family members per catch.

### Choices made at pre-registration (2026-12-03, the user's decision)

1. Family = pedigree distance d ≤ 4 within the episode.
2. The recipient is drawn uniformly from the family members (as the grid's kin
   tag arm), not the closest one.

## Follow-up B: does helping family evolve here? (pre-registered 2026-12-03)

Drafted 2026-12-03 after Follow-up A passed (family members related r about
0.75, so helping them would pay at b / c ≈ 1.75). Follow-up A showed helping
*could* pay. This asks whether a helping gene actually *spreads* when help
goes to family, and not when it goes to anyone. Status: **pre-registered
2026-12-03**, agreed with the user before any code was written.

**Result (2026-12-03): not supported.** Family h_late was above neutral in
1 of 6 checkpoints; helping fell in the family arm as in the global arm. See
[RESULTS.md](RESULTS.md#follow-up-b-2026-12-03-helping-family-does-not-evolve-here-not-supported).

### The world

- `KinTrackingDeerStagHunt` (rung 0) with the final `main3_L1-6` policies,
  **frozen** (hunters and deer; no learning), as in the planned rung 2.
- **Consecutive episodes in one environment**, as in training: each episode's
  founders are the previous episode's survivors, so families carry over
  between episodes (kin_tracking links a founder to the hunter it copies, with
  0 births). 200 episodes per run, 8000 physics steps each.
- A new heritable **helping gene h** in [0, 1]: the probability of helping at a
  catch. It is kept **outside** the genome the policy observes (so the frozen
  policies see exactly what they were trained on), inherited at birth with
  N(0, 0.05) mutation, clipped, and drawn from its own random generator.
  Founders of the first episode: h = 0.5.
- **The act:** at each catch, each catcher, with probability h, gives c = 0.5
  energy and the recipient gains b = k c (capped at the energy maximum), with
  **k = 1.75** (Follow-up A's k_run for the L arm). No recipient: no help, no
  cost.

### Arms

| arm | recipient | expected if kin selection works |
| --- | --- | --- |
| **family** | a living hunter with pedigree distance d ≤ 4 (as Follow-up A), drawn uniformly | h rises |
| **global** | any other living hunter, drawn uniformly | h falls (same energy created, no relatedness) |
| **neutral** | none: h is inherited and mutated but never acts | drift reference |

One run per checkpoint per arm: 3 arms × 6 checkpoints = 18 runs, same
environment seed per checkpoint across arms.

### Readout (fixed before running)

Per run: the population mean of h at the end of each episode; **h_late** =
its mean over episodes 151-200. Also: helps per catch, the r of actual
recipients (as Follow-up A), hunters alive, and episodes ending without
hunters.

### Gate

Paired by checkpoint, on runs whose hunters survive to episode 200:

- **Kin selection supported** if all hold:
  1. family h_late > neutral h_late in at least 5 of the 6 checkpoints;
  2. global h_late < neutral h_late in at least 5 of the 6;
  3. the mean over checkpoints of family − global h_late is at least 0.1.
- **Not supported** if family h_late ≤ neutral in at least 3 of the 6.
- Anything else: inconclusive. Nothing is retuned afterwards.

### Limits, stated before running

- **Frozen policies** were trained without helping; hunters cannot learn to
  seek or avoid family. This tests genetic evolution of helping only.
- **Recognition is idealised:** family members are found anywhere.
- **k is set from Follow-up A**, not produced by the ecology; helping creates
  0.37 energy per act, about a third of a median catch.
- Hunter populations are small (about ten), so drift is strong; the neutral
  arm measures it.
- 200 episodes may hold only a modest number of generations; the readout
  reports generations reached.

### Choices made at pre-registration (2026-12-03, the user's decision)

1. k = 1.75 (Follow-up A's k_run for the L arm).
2. 200 episodes per run.
3. h starts at 0.5.

### Implementation notes (2026-12-03, written with the code, before any run)

- `follow_b.py`. The help is applied at the catch, before the catch's own
  energy is added, because the parent world adds gains, costs and starvation
  in one method; a catcher needs at least c before its meal.
- Family is pedigree d ≤ 4 over the environment's whole lifetime (a founder's
  link to the hunter it copies counts 0 births), so families span episodes.
- h, help decisions and recipient draws use their own generator, so the
  neutral arm's episodes are exactly the rung 0 world's (tested).
- h_late averages the episode-end mean h over episodes 151-200 that end with
  hunters alive; a run with none counts as missing, so it cannot satisfy a
  check.

## Follow-up C: which family label keeps relatives related across episodes? (pre-registered 2026-12-03)

Drafted 2026-12-03 after Follow-up B was not supported. In B, the recipients
of family help (d ≤ 4 over the environment's lifetime) were related only r
0.18-0.38, against Follow-up A's 0.75 within single episodes; at b / c = 1.75
helping needs r above 0.57. This is a **screen, not evolution**, like
Follow-up A: it asks which family label, if any, keeps a recipient related
enough across consecutive episodes for helping to pay, and so which label
(and k) a follow-up D evolution run would use. Status: **pre-registered
2026-12-03**, frozen as drafted with the user's agreement before any code was
written.

**Result (2026-12-03): go to follow-up D with d ≤ 1, k = 2.27.** Parent and
child stay related r 0.58 (0.55 to 0.61) across episodes; B's label gives
0.32. Three labels pass; d ≤ 1 needs the smallest k. See
[RESULTS.md](RESULTS.md#follow-up-c-2026-12-03-a-parent-and-child-label-keeps-r-high-enough-go-to-follow-up-d).

### The world

- Follow-up B's **neutral arm**, unchanged: `HelpingDeerStagHunt` with the
  final `main3_L1-6` policies frozen, 200 consecutive episodes, episode k
  with seed k, the first episode's founders from the checkpoint's gene pool
  and later ones from the previous survivors. h never acts, so the episodes
  are the rung 0 world's (tested in B).
- Nothing acts. At each catch, for each catcher still alive, the screen
  records, for every candidate label, the hunters alive that the label
  counts as family and their excess r with the catcher.

### Candidate labels

| label | family member: another living hunter with | note |
| --- | --- | --- |
| **d ≤ 1** | pedigree distance ≤ 1 over the lifetime | parent, child, and copies (founder links count 0 births) |
| **d ≤ 2** | ≤ 2 over the lifetime | adds siblings, grandparents |
| **d ≤ 3** | ≤ 3 over the lifetime | |
| **d ≤ 4** | ≤ 4 over the lifetime | Follow-up B's label (reference) |
| **episode d ≤ 4** | ≤ 4 counting birth links only, so families restart each episode | Follow-up A's label, now in B's world |

### Measure (as Follow-up A and B)

Per catcher event with at least one family member under a label: the mean
over the members of z_c z_m + 1 / (n − 1), z the neutral gene standardised
over the hunters alive (n of them, catcher included), as B logged its
recipients' r. This is the expected r of a uniformly drawn recipient.

**Window: episodes 151-200**, the window of B's readout (r fell over the
first episodes). Units for the bootstrap: episode × checkpoint (300), 2000
resamples, seed 0; r_low is the lower end of the 95% interval of the pooled
r_label.

### Checks per label (Follow-up A's, unchanged)

- F0, the act happens: at least 25% of catcher events have a family member;
- F1, a transfer, not a food source: k_run = 1.25 / r_low ≤ 5;
- F2, the ecology is kept: (k_run − 1) c ≤ the median catcher gain over all
  catch events in the window, c = 0.5.

### Outcome

- **Go to follow-up D** if at least one label passes all three. D uses the
  passing label with the **smallest k_run** (ties: the broader label), with
  k = its k_run, and is otherwise Follow-up B unchanged (arms family, global
  with the same k, neutral; same gate). D is pre-registered separately.
- **Stop** if no label passes: in this world no family label keeps
  recipients related enough across episodes for helping to pay at a feasible
  b / c.

Also reported, not gated: r_label over episodes 1-10, 11-50 and 51-150 (the
fall seen in B); the share of hunters alive in each label's family; family
members per event; each checkpoint separately.

### Limits, stated before drafting the code

- **The neutral world only.** r is measured without helping; helping could
  change who survives and so the families. D tests that.
- **Labels are idealised:** members are found anywhere, by exact pedigree.
- **Copies count as family.** A founder copied from a survivor is at d = 0
  from it, so d ≤ 1 includes the survivor's copies; this is how B counted.
- **r is relative to the hunters alive**, as in A and B; with ten to twenty
  hunters from few families it can be high for close kin by construction.
- The episode label (families restart at each episode) is a bookkeeping
  label; whether a hunter could plausibly recognise it is not addressed.

### Choices made at pre-registration (2026-12-03, the user's decision)

1. The five labels above.
2. Window 151-200, pooled over `main3_L1-6`.
3. D uses the passing label with the smallest k_run.

Cost: one 200-episode run per checkpoint (6 runs, about 1.5 hours on the
workstation, like B), no new training.

### Implementation notes (2026-12-03, written with the code, before any run)

- `follow_c.py`: `ScreeningDeerStagHunt` subclasses B's world in the neutral
  arm and measures at the same point B helped (each living catcher, at the
  catch, before the meal), over the same hunters alive.
- The episode label follows birth links only: a founder's link to the hunter
  it copies ends the line, so a founder starts a new family (tested).
- r per event uses B's formula; an event whose neutral gene has no variance
  counts for the share (F0) but not for r.
- The median gain (F2) is over the catch events kin_tracking records in
  episodes 151-200, as Follow-up A over its records.

## Follow-up D: does helping parents and children evolve here? (pre-registered 2026-12-03)

Drafted 2026-12-03 after Follow-up C said go. C found that parent and child
(lifetime d ≤ 1) stay related r 0.58 (0.55 to 0.61) across consecutive
episodes, so helping them should pay at b / c = 2.27; Follow-up B's label
(d ≤ 4) gave only 0.32. D is **Follow-up B with C's label and k, nothing
else changed**. Status: **pre-registered 2026-12-03**, frozen as drafted with
the user's agreement before any code was written.

**Result (2026-12-04): not supported** (family > neutral in 3 of 6; the
"not supported" rule met at exactly 3). Not gated: family stayed above
global in 6 of 6 (mean difference 0.66). See
[RESULTS.md](RESULTS.md#follow-up-d-2026-12-04-helping-parents-and-children-the-gate-says-not-supported).

### What changes from Follow-up B

| | Follow-up B | Follow-up D |
| --- | --- | --- |
| family recipient | living hunter at lifetime d ≤ 4 | living hunter at lifetime **d ≤ 1** (parent, child, or a co-copy at d = 0) |
| k (b = k c) | 1.75 | **2.27** (C's k_run for d ≤ 1), in both helping arms |

Everything else is B's, unchanged: the frozen final `main3_L1-6` policies;
200 consecutive episodes per run, episode k with seed k; the helping gene h
outside the observed genome, start 0.5, inherited with N(0, 0.05) mutation,
its own generator (help seed 0); the act at each catch (each living catcher
helps with probability h, gives c = 0.5 if it has it, the recipient gains
k c capped, drawn uniformly from the arm's pool; no recipient, no cost); the
arms **family**, **global** (any other living hunter, same k) and
**neutral**; 3 arms × 6 checkpoints = 18 runs.

The neutral arm is rerun, not reused. Its episodes and h do not depend on
the label or k, so it should reproduce B's neutral runs exactly; the
readout checks that.

### Readout and gate (B's, unchanged)

h_late = the mean over episodes 151-200 of the end-of-episode population
mean of h (episodes ending with hunters alive). Also reported: helps per
catcher event, the r of actual recipients, generations reached, and whether
the neutral runs match B's.

- **Kin selection supported** if all hold, paired by checkpoint:
  1. family h_late > neutral h_late in at least 5 of the 6 checkpoints;
  2. global h_late < neutral h_late in at least 5 of the 6;
  3. the mean over checkpoints of family − global h_late is at least 0.1.
- **Not supported** if family h_late ≤ neutral in at least 3 of the 6.
- Anything else: inconclusive. Nothing is retuned afterwards.

### Expectation, stated before running

Per act, with C's r: the family arm's inclusive gain is about
r b − c = 0.58 × 1.14 − 0.5 ≈ +0.16 energy; the global arm's about −0.5.
So h should fall in the global arm, as in B, and rise in the family arm,
but the family arm's advantage is small against the drift B's neutral arm
showed (h_late from 0.09 to 0.91).

### Limits, stated before running

- **Frozen policies**, trained without helping; hunters cannot learn to seek
  family. Genetic evolution only.
- **Recognition is idealised:** parents and children are found anywhere.
- **The label includes co-copies** (founders copied from the same survivor,
  d = 0), as C measured; part of the family is clones.
- **Weak selection against strong drift:** small populations (about ten to
  twenty hunters), one run per checkpoint; a true effect could still come
  out inconclusive.
- **k is from C's screen** and creates 0.63 energy per act, about two thirds
  of a median catch: helping is partly a food source, in both helping arms.
- r was measured in the world without helping; helping may change who
  survives.

### Implementation (planned)

`follow_d.py` subclasses Follow-up B's `HelpingDeerStagHunt`, overriding only
the family pool (d ≤ 1, using B's `family_distance`) and k; `follow_b.py`
stays untouched. Tests: the family pool takes d ≤ 1 only, the act uses
k = 2.27, and the neutral arm equals B's neutral arm step for step. Run on
the workstation like B (18 workers, about 1.5-2 hours).

### Choices made at pre-registration (2026-12-03, the user's decision)

1. Family label d ≤ 1 and k = 2.27 in both helping arms (C's choice rule).
2. Everything else as B: 200 episodes, h0 = 0.5, one run per checkpoint,
   B's gate.
3. The neutral arm rerun (expected identical to B's).

### Implementation notes (2026-12-03, written with the code, before any run)

- `follow_d.py`: `ParentChildHelpingDeerStagHunt` overrides B's family pool
  (d ≤ 1 by B's `family_distance`) and B's act with K = 2.27; the act's code
  and order of random draws are otherwise B's. The runs use B's `report`
  and gate unchanged.
- With `--b-dir`, the neutral runs are compared row for row with B's
  neutral runs and the result is appended to `output.txt` and
  `summary.json`. The comparison is reported, not gated.

## Follow-up E: is helping parents and children more than drift? (pre-registered 2026-12-04)

Drafted 2026-12-04 after Follow-up D. D's gate said not supported (family
above neutral in 3 of 6 checkpoints), but the misses were against neutral
runs that drifted to 0.84-0.91, while family stayed above global in 6 of 6
(not gated). D had one drift path per checkpoint and arm. E repeats D with
**four replicate runs per checkpoint and arm**, so that each arm is
compared as an average over drift paths. Status: **pre-registered
2026-12-04**, frozen as drafted with the user's agreement before any code was
written.

**Result (2026-12-04): kin selection supported.** H family > H neutral in 5
of 6 checkpoints, H global < H neutral in 6 of 6, mean H family − H neutral
0.16. See
[RESULTS.md](RESULTS.md#follow-up-e-2026-12-04-helping-parents-and-children-beats-drift-kin-selection-supported).

### The world

Follow-up D's, unchanged: `ParentChildHelpingDeerStagHunt` (family
recipient at lifetime d ≤ 1, k = 2.27 in both helping arms, c = 0.5), the
frozen final `main3_L1-6` policies, 200 consecutive episodes per run with
episode k on seed k, h started at 0.5 and inherited with N(0, 0.05)
mutation.

**Replicates differ only in the help seed** (the generator for h's
mutations, the help draws and the recipient draws): seeds **1, 2, 3, 4**.
Seed 0 is D's and is not reused, so E is independent of the runs already
seen. The physics and policies use the same episode seeds as in B and D;
in the neutral arm only h's drift path changes between replicates.

Runs: 3 arms × 6 checkpoints × 4 seeds = **72**.

### Readout

Per run, h_late (as B and D). Per checkpoint and arm, **H** = the mean of
the four replicates' h_late (runs whose late episodes all end without
hunters count as missing; a checkpoint with fewer than 3 replicates left in
an arm counts as failing the checks that use it).

Also reported, not gated, to answer D's open question (recipients related
only about 0.27, against Follow-up C's 0.58):

- each help's recipient by relation: parent, child, co-copy (d = 0), and
  the recipient r by relation;
- the family pool size at each catch and the share of catcher events with
  no family member alive;
- the per-replicate h_late, generations reached, and helps per catcher
  event.

### Gate

Per checkpoint, on the replicate means H:

- **Kin selection supported** if all hold:
  1. H family > H neutral in at least 5 of the 6 checkpoints;
  2. H global < H neutral in at least 5 of the 6;
  3. the mean over checkpoints of H family − H neutral is at least 0.1.
- **Not supported** if H family ≤ H neutral in at least 3 of the 6.
- Anything else: inconclusive. Nothing is retuned afterwards.

Compared with B and D, condition 3 now measures family against neutral
(drift), not against global, because D already showed family above global.

### Expectation, stated before drafting the code

From D: family h_late 0.51-0.89, global about 0.05, neutral 0.09-0.91 (one
path each). If helping parents and children is favoured, H family should
sit near D's family values and H neutral near the middle (about 0.5) once
four drift paths are averaged.

### Limits, stated before drafting the code

- Everything in D's limits: frozen policies; idealised recognition; co-copies
  in the family label; helping partly a food source (0.63 energy per act).
- **Four replicates still leave drift.** A neutral replicate mean has a
  spread of roughly 0.15 (D's neutral spread about 0.3, halved by four
  runs); a true but small advantage could still come out inconclusive.
- Replicates share the checkpoint and episode seeds, so they are not
  independent ecologies, only independent paths of h.

### Implementation (planned)

`follow_e.py` subclasses Follow-up D's world, adds the help seed and the
recipient-relation log, and writes `OUT/<arm>_<checkpoint>_s<seed>.json`;
`follow_b.py` and `follow_d.py` stay untouched. Tests: seed 0 reproduces D
exactly; different seeds change the neutral arm's h but not its episodes;
relation counting; the gate on synthetic numbers. Run on the workstation
with 18 workers: 72 runs, about 6-8 hours, longer while the machine is
shared.

### Choices made at pre-registration (2026-12-04, the user's decision)

1. Four replicates, help seeds 1-4 (D's seed 0 not reused).
2. The gate above: replicate means; condition 3 is family − neutral ≥ 0.1.
3. The relation and pool-size readout, not gated.

### Implementation notes (2026-12-04, written with the code, before any run)

- `follow_e.py`: `LoggingParentChildHelping` subclasses D's world. The log
  (family pool size at each catcher event, each recipient's relation and r)
  draws no random numbers and runs before D's act, which is otherwise D's
  code with the same draws in the same order; seed 0 reproduces D step for
  step in all three arms (tested). Different seeds give the same neutral
  episodes and different h (tested).
- Relation: through the shared ancestor that gives the smallest distance
  (ties: the one closer to the catcher), "copy" when d = 0, "parent" when
  that ancestor is 1 birth above the catcher and 0 above the recipient
  (the parent or a co-copy of it), "child" the reverse; anything else is
  "other" (only the global arm).
- A missing H (fewer than 3 replicates with an h_late) counts as failing
  every check that uses it: it never counts towards conditions 1 and 2 or
  the "not supported" rule, and condition 3 needs H for all six
  checkpoints.

## Follow-up F: why does helping parents pay? (pre-registered 2026-12-04)

Drafted 2026-12-04 after Follow-up E (kin selection supported). In E's
family arm 83% of help went to parents, related to the catcher only r 0.25
on the neutral gene (all recipients about 0.28). With b = 2.27 c, Hamilton's
rule on that r says helping should not pay (0.28 × 1.135 − 0.5 < 0), yet the
helping gene was kept up. F is a **screen, not a new evolution test**: it
reruns E's family arm with more logging and asks which of three candidate
explanations accounts for the result. Status: **pre-registered 2026-12-04**,
frozen as drafted with the user's agreement before any code was written.

**Result (2026-12-04):** (1) relatedness on h does not account (r_h 0.27);
(2)+(3) the help's effect on births does (birth balance +0.12, 0.08 to
0.16), mainly through siblings: the help costs the catcher no births and
adds births to its parent. See
[RESULTS.md](RESULTS.md#follow-up-f-2026-12-04-helping-pays-in-births-through-siblings-not-through-relatedness-on-the-helping-gene).

### Candidate explanations

1. **Gene-level relatedness.** The helping gene h is inherited along the
   same lines but is itself selected; relatives may share h more than the
   neutral gene shows.
2. **Energy is worth more to the recipient than to the catcher.** Births
   happen when a hunter's energy reaches the threshold, so a transfer can
   bring a birth forward for the recipient more than it delays one for the
   catcher (help comes just before the catcher's meal).
3. **Siblings.** Helped parents go on to produce offspring, who are the
   catcher's siblings.

### The world

Follow-up E's **family arm**, unchanged: `LoggingParentChildHelping`, the six
`main3_L1-6` checkpoints, help seeds 1-4, 200 episodes: 24 runs. The extra
log draws no random numbers, so every run must reproduce E's family run
exactly (checked: per-episode rows equal E's; a mismatch voids that run).

### Measures

All on episodes 151-200 (E's window), pooled over the 24 runs; 95%
bootstrap intervals over run × episode units (2000 resamples, seed 0).

**(1) r on h.** For each help, r_h = z_c z_m + 1 / (n − 1) with z the
helping gene h standardised over the hunters alive (as the neutral-gene r,
same hunters). Also r_neutral as in E, for the same helps.

**(2) and (3) The help's effect on births, from the help draw.** Whether a
catcher with a family member alive tries to help is a draw against its h,
so, given h, helping is assigned at random. For each catcher event with at
least one family member alive, record whether help happened (treated) or
the draw said no (untreated), the catcher's h, and over the next W = 1000
physics steps (or to the episode's end, whichever comes first):

- B_catcher: births by the catcher;
- B_family: births by the hunters in its family pool at the event (all of
  them, so that treated and untreated events are measured the same way),
  and the part of those births that are the catcher's siblings (births by
  its parent, or a co-copy of it).

Effects are treated − untreated differences, compared within ten bins of h
(deciles over the events) and averaged with the bins' event counts as
weights, so that h's link to lineage does not bias them:
Δ_catcher (expected negative) and Δ_family, Δ_siblings (expected
positive). Events cut short by the episode end count with the steps they
had, as for both groups.

Also reported: at each help, whether the recipient was within c·k of the
threshold before (the help can make a birth) and whether the catcher, after
its meal, ended below the threshold by less than c (the cost delayed a
birth); recipient and catcher energy before the help.

### Which explanations account for the result (fixed before running)

- **(1) accounts** if the lower 95% bound of the helps' mean r_h is at least
  1 / k = 0.44 (helping pays by Hamilton's rule on h).
- **(2)+(3) account** if the birth balance r̄ Δ_family + Δ_catcher has a 95%
  interval above 0, with r̄ the helps' mean r_neutral (helping pays in
  births with the neutral-gene r). **(3) is the main channel** if
  r̄ Δ_siblings alone is above −Δ_catcher (point estimates).
- Each is reported separately; more than one can account. If none does,
  the result is recorded as unexplained by these three.

### Limits, stated before drafting the code

- A screen on the runs E already made; it explains, it does not retest.
- **W = 1000 steps** is a choice: births later than that are missed, in
  both groups.
- **Randomisation holds only given h**: binning by h removes most of h's
  link to lineage, not all.
- Family births are counted over the whole pool, not just the recipient,
  because untreated events have no recipient; this dilutes Δ_family when
  the pool has several members (mean pool about 1.7).
- r is relative to the hunters alive, as in A-E.

### Cost

24 runs, one round on the workstation (about 2-3 hours with 24 workers).

### Choices made at pre-registration (2026-12-04, the user's decision)

1. The family arm only (24 runs); the global arm is not rerun.
2. W = 1000 physics steps.
3. The three criteria above.

### Implementation notes (2026-12-04, written with the code, before any run)

- `follow_f.py`: `TracingParentChildHelping` subclasses E's world. The trace
  draws no random numbers: it reads the family pool and energies before
  E's act, reads the outcome from E's counters after it, takes the
  recipient (for r_h) from E's r computation, and checks the catcher's
  post-meal energy after the step's energy update. Per-episode rows equal
  E's (tested on the screen world; on the real runs, `--e-dir` compares
  them with E's files and voids a run that differs).
- An event's treated flag is "a help happened"; untreated is "the draw
  against h said no". Events where the draw said yes but no help happened
  (catcher poorer than c) are left out, as pre-registered.
- Births are counted in (event step, event step + W], capped at the
  episode's last step; the steps observed are kept per event.
- The h deciles are fixed once on all events in the window; the bootstrap
  resamples run × episode units with those edges. A decile without both
  treated and untreated events is left out of the weighted average.

## Follow-up G: does helping survive a cost paid in births? (pre-registered 2026-12-04)

Drafted 2026-12-04 after Follow-up F. F found that, within 1000 steps, a
help cost the catcher no births and added 0.29 births to its family, so
helping paid in births. Why the cost was free is not settled (see the
correction under F in RESULTS.md): energy order hardly matters (the cap,
24, is twice the birth threshold, 12); the frozen policies observe their
own energy and may compensate; or the window was short. G removes these
escapes by making the cost a **birth debt**, and asks whether helping
parents and children is still favoured. Status: **pre-registered
2026-12-04**, frozen as drafted with the user's agreement before any code was
written.

**Result (2026-12-04):** gate A **no** (H family debt ≥ H family E in 6 of 6,
mean E − debt −0.15); gate B **kin selection supported** (family debt >
neutral in 6 of 6, global debt < neutral in 6 of 6, mean family − neutral
0.31). Caveat: 77% of the family arm's debt was never paid (58% lost at
death, 19% still owed at episode end). See
[RESULTS.md](RESULTS.md#follow-up-g-2026-12-04-helping-survives-a-cost-booked-as-a-birth-debt-but-most-of-the-debt-is-never-paid).

### The change: the cost as a birth debt

Follow-up E's world (parent-and-child recipients at lifetime d ≤ 1,
b = k c with k = 2.27, c = 0.5, frozen `main3_L1-6` policies, 200
consecutive episodes, help seeds 1-4), with one change in both helping arms:

- At a help, the catcher's **energy is not reduced**; instead its debt
  grows by c. The recipient still gains k c at once.
- Just before each birth check, a hunter with debt whose energy has reached
  the birth threshold pays all its debt from its energy; it gives birth only
  if its energy is still at or above the threshold (now or later). So each
  help delays the catcher's next birth by exactly c of energy, which is the
  same as raising its threshold by its debt.
- Debt is personal: not inherited, and lost if the hunter dies.

Because energy is not reduced at the help, the policies (which observe
energy) cannot react to the cost, and the cap cannot absorb it.

### Arms and runs

| arm | new runs | reference from Follow-up E (same seeds) |
| --- | --- | --- |
| **family, debt** | 24 (6 checkpoints × seeds 1-4) | family (cost in energy) |
| **global, debt** | 24 | global (cost in energy) |
| neutral | none: the cost scheme does not touch it | E's neutral runs, reused |

48 new runs. E's runs are reused as references because the code that made
them is unchanged; the neutral arm draws and acts exactly as in E.

### Readout

Per run h_late; per checkpoint and arm, H = the mean over the four
replicates (missing as in E). Also reported: debt paid per birth, the share
of debt lost at death, births per hunter, helps per catcher event.

### Gate (fixed before running)

Two questions, each answered separately:

- **A. Does moving the cost into births lower helping?** Yes if H family
  (debt) < H family (E) in at least 5 of the 6 checkpoints and the mean over
  checkpoints of H family (E) − H family (debt) is at least 0.1. No if
  H family (debt) ≥ H family (E) in at least 3 of the 6. Otherwise
  inconclusive.
- **B. Is helping parents and children still favoured with a birth cost?**
  Supported if H family (debt) > H neutral (E) in at least 5 of 6, H global
  (debt) < H neutral (E) in at least 5 of 6, and the mean of H family (debt)
  − H neutral (E) is at least 0.1 (E's gate, on the debt arms). Not
  supported if H family (debt) ≤ H neutral (E) in at least 3 of 6.
  Otherwise inconclusive.

Reading, fixed now: A no and B supported means helping pays even when it
fully costs births, so F's "free cost" was not needed. A yes and B not
supported means the free cost was what made helping pay. Other
combinations are reported as they come.

### Limits, stated before drafting the code

- **Debt removes the survival cost.** In E a help lowered energy and could
  bring starvation nearer; with debt it cannot, and debt is lost at death.
  The debt arms are harsher on births and softer on survival.
- **The policies see more energy than the hunter can spend on births**
  while it carries debt; they were trained without debt.
- Frozen policies, idealised recognition, k = 2.27 and four replicates per
  checkpoint, as in E.

### Cost

48 runs, two rounds on the workstation (about 4-6 hours with 24 workers).

### Choices made at pre-registration (2026-12-04, the user's decision)

1. The birth-debt rule above, in both helping arms.
2. E's family, global and neutral runs reused as references.
3. The two gates A and B, and the reading.

### Implementation notes (2026-12-04, written with the code, before any run)

- `follow_g.py`: `DebtHelping` subclasses E's world. After E's act, if a
  help happened, the c that E took from the catcher is given back (an exact
  float round trip) and booked as debt; the recipient's gain, the draws and
  the relation log are E's. A catcher still needs at least c energy to
  help, as in E.
- The debt is paid in `_reproduce`, before the parent world's birth check,
  by every living hunter whose energy is at or above the threshold; it is
  paid even if the population cap then blocks the birth.
- Debt is cleared at each reset (founders are new uids, copies without
  debt); the episode row reports debt incurred, paid, still owed by the
  living and lost at death.
