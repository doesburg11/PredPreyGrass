# Forager models with non-linear food value: a paper comparison (2026-12-16)

**Status: a paper comparison (sections 1 to 8, no code) and a calculation (section 9).** Approved by the user on 2026-12-16 (CLAUDE.md section 6, "Forager model with non-linear
food value"). Building anything needs the user's approval.

**Short answer.** One candidate design may be worth a cheap theory screen, and it is only a candidate: **big game that spoils, so that
hunting is a public good** (Hawkes 1993), with one of two protections tested as separate arms: **(A) foragers leave camps where too few
others hunt**, or **(B) shares go only to those seen hunting**. In energy terms arm A meets checks 2 and 3 of the eight entry checks on
paper, and check 1 holds for the ecology without protection; arm B meets checks 2 and 3 only once hunters are common (a rare strict
hunter has nobody to feed, so its surplus spoils). Check 6 is a design requirement. Checks 4, 5, 7 and 8 are unknown. One design gap is open:
the world as sketched has no population regulation. The literature gives a clear reason to fear arm A fails: mobile cheaters can follow
the cooperators ("roving" free riders). Arm B has the strongest support in this project (targeted sharing rescued stag hunting in
`stag_hunt_sharing`, as a fixed rule), but refusing a share brings the refuser nothing, so strictness may drift. Every other model compared here
was already tried in this project and fell short, gives no dilemma, or puts the benefit outside the ecology.

**Added the same day: a second candidate, gifts of meat that partly rots (section 9).** A calculation in births found a band of settings (big carcasses,
slow eating, a half-life of at most about 4 days of upkeep) where a gift is worth at least 3 times a real cost and the same carcasses feed
more foragers. It changes the lesson below: a gift can carry the dilemma after all, if the surplus rots neither at once nor never. Whether
giving lasts against cheaters was tested in one screen (EvolvedCooperation `ecological_models/rotting_meat_exchange`, 2026-12-17): not passed. It was run
twice, because the "never-givers" of the first run paid back gifts. With true never-givers giving held in none of 24 settings either: never-givers came
back and givers were stingy. Memory of the partner went with more giving than shuffled memory in 22 settings, but did not keep cheaters out.
In a short trial with lives 11 times as long and partnerships of about 60 days, giving averaged 94 to 105% of the generous start (1 to 6% with
shuffled memory), but about a third stayed cheaters; by its registered criteria that trial was a stop too.

**The main lesson is not a design but a shift.** In the forms this project tried, making food value non-linear raised a gift's value to
the receiver less than hoped, or lowered its cost to the giver as well. Spoilage and a full store make giving from a surplus free (rung
18b, seasonal_exchange). Starvation near zero can raise the receiver's gain without lowering the giver's cost, but under PPG's energy rules
the measured ratios stayed low, or the gain to the population was small (rescue gifts: 4.4-5.1x when all give, yet only about 1% more
predators). One plausible way out, not demonstrated, is to put the cost in *producing* the food that is then shared, not in giving it.
This is the public-goods reading of hunting by Hawkes (1993), and it is what the candidate uses. Insurance designs are not ruled out in
general; they are not proposed here because three screens of them already fell short.

## 1. Why this comparison

Across about a dozen lines, costly cooperation among predators never reached level 2 in PredPreyGrass. (Level 2: once cooperation is
common, rare defectors are selected out.) The leading reading (human-cooperation-site, `docs/evidence-so-far.md`, "Moved energy") is
that PPG turns energy into births about linearly and wastes almost none. So food moved from one predator to another is worth about as
much to the receiver as to the giver, or it costs the giver nothing, which leaves no dilemma. The question here: is there a forager model
in the literature where food value is strongly non-linear, which gives (a) a real cost to the actor, (b) a benefit produced by the
ecology rather than set by hand, and (c) cheaters that arise?

## 2. What this project already tried with non-linear value

Searched: EvolvedCooperation, PredPreyGrass (main and the kin branch), PredPreyGrass-archive, HunterGatherers, human-cooperation-site
and the HBP Dropbox PDF collection (`01. HBP/External HBP Research/Documents`).

| Source of non-linearity | Where tried | Outcome | Why it fell short |
| --- | --- | --- | --- |
| Variance in returns + death near zero (insurance) | DR rung 9b; PPG `time_limited_births_screen`, `rescue_gift_screen`, `rescue_gift_simulation` | Not passed (all) | Gift mostly worth about 1-3x its cost; in the rescue simulation 4.4-5.1x when all give (2.3-3.1x when nobody else does), but a saved predator eats food another then lacks (+0.7 to 1.2% predators) |
| Store capped, surplus spoils | IR rung 18b theory screen | Not passed at the screen | Either b/c about 1.2-1.3, or giving from above the cap is **free help, no dilemma** |
| The whole store loses half per step, for giver and receiver alike | IR rungs 18a, 18b | 18b not passed at the screen | Decay hits both sides equally, so it adds no value to a gift by itself |
| Store for fruit, seasons | PPG `seasonal_exchange` | Not passed | Gifts repaid by the rough guide, but **giving was not shown to cost anything**; seasons not shown to improve repayment |
| A wait between births (time-limited births) | PPG `specialist_exchange` (second screen) | Not passed | As above: repaid by the rough guide, giving not shown to cost anything |
| Lumpy food (large catches) | DR rung 8b theory screen | Little effect | Lumpy food does not change mean income; the insurance benefit needs starvation plus conserved transfers (9a, 9b) |
| Two necessary foods | PPG `direct_reciprocity_two_foods`, `complementary_gift_screen` | Not passed | 1.3-1.6x where all give; fruit gifts too seldom or not stable |
| Long childhood dependency, helpless infants | PPG kin branch `research/kin-selection-ks00-02` (M1); `aging_family_provisioning` | Not reached / mostly not met | Gift b/c point estimates 2.9, 1.7, 1.0 (8.8 needed; two of the three screens inconclusive, wide intervals); a rescue gave about 2.3 descendants per extra weaned infant (about 15 needed); more food handed over went with fewer surviving children |
| Short-lived rich food, calling others to it | EvolvedCooperation `food_calls` | Not passed | Calling lasted only as a minority of about 6%; never-callers spread when all called |
| Big game shared with neighbours, with linear or diminishing-returns fitness | EvolvedCooperation `stag_hunt_sharing` | Untargeted sharing: no help in the main sweep, helped in 1 of 96 later conditions and hurt in 18. **Targeted sharing (only to other stag hunters, a fixed rule): stag hunting took over (about 0.99) in all 24 ratio-1.5 conditions and 15 of 24 at ratio 1.25**, under diminishing returns | Untargeted sharing is a transfer to free riders. Targeting was not evolving, so whether it lasts was not tested |
| Leaving a slacker partner | EvolvedCooperation `joint_harvest_partner_choice` | Not passed (0 of 1,296 robust) | Worked in one corner only; demands tended to fade where work was lost (cause unresolved) |
| Band sharing by rule (meat and fruit) | PPG `predator_bands` | Viable bands; no cohesion effect | Sharing set by the environment, no dilemma tested |

Two of these come closest to the candidate in section 5. In **`stag_hunt_sharing`**, sharing big game with all neighbours did not
help hunting, but sharing only with other hunters did (as a fixed rule). In **`food_calls`**, bringing others to short-lived food
survived only as a small minority. The candidate keeps their ecology, adds spoilage, and tests two protections, each as one new
ingredient: leaving (arm A) and targeting, now as an evolving trait (arm B).

## 3. Models in the literature

Columns: (a) real dilemma, meaning a cost on the actor at the level of cooperation reached; (b) benefit produced by the ecology;
(c) how cheaters arise. "Local" means the PDF is in the HBP Dropbox collection.

| Model | Where the non-linearity comes from | (a) Dilemma on the actor | (b) Benefit from the ecology | (c) Cheaters | For this project |
| --- | --- | --- | --- | --- | --- |
| **Risk reduction / insurance** (Winterhalder 1986; Kaplan and Hill 1985; Gurven 2004, review) | Variance in returns, with a concave value of food (starvation near zero) | Yes if the giver is not above its needs; otherwise small | Yes: pooling lowers variance | Takers who do not give back (needs reciprocity) | Screened three ways here (section 2): gifts mostly worth 1-3x their cost under PPG's energy rules, up to 4.4-5.1x when all give, with little gain for the population. **Not proposed again.** |
| **Tolerated theft / scrounging** (Blurton Jones 1984; Winterhalder 1996, marginal model) | A large package has falling marginal value to its holder, so defending all of it costs more than it is worth | **No** for the sharing itself: ceding the surplus is in the holder's interest | Yes: the package's value rises when spread over more eaters | Not in the sharing; the problem moves to who *produces* packages | Gives the sharing rule of the candidate for free; by itself no dilemma. |
| **Spoilage + "storage in others' bellies"** (delayed reciprocity; Kaplan and Hill 1985; Cashdan 1985) | Food that spoils is worth nothing to a full holder later | **No** when giving from a surplus (rung 18b: free help) | Yes: food that would rot is eaten | Non-reciprocators, but refusing gains them little | Same problem as 18b and seasonal_exchange. **Not proposed** as a gift design. |
| **Hunting as a public good** (Hawkes 1993; Hawkes, O'Connell and Blurton Jones 2001) | Big game too large to eat alone and widely shared; the hunter keeps no more than others | **Yes**: hunting costs the hunter (time, gathering foregone) while non-hunters eat its catch | Yes: more food enters the camp than gathering would bring | Non-hunters (gatherers who scrounge), by mutation in hunting effort | **The dilemma of the candidate.** Hawkes' own answer (hunters gain attention or mates) is outside the ecology, so the candidate needs another mechanism. |
| **Demand sharing + mobility** (Lewis et al. 2014, agent-based; local) | Unpredictable, hard-to-get meat with compulsory camp-wide sharing; death when energy runs out | Yes: only hunters pay the hunting cost | Yes: sharers survive harsh environments where loners and sedentary sharers die out | Free riders (low hunting propensity) by mutation | **Closest model to arm A, with differences.** Free riders stayed at a time average of about 10% when foragers moved between camps on low *net energy income*; hunters moved more because they pay the hunting cost. Arm A instead uses observed hunting as the trigger, and lets hunting effort and the threshold both evolve by degrees; Lewis et al. used high and low hunting propensities and no evolving threshold. Sharers and loners were mostly compared as separate populations (group survival), so within-population selection (level 2) is not shown. Its support for arm A is therefore limited. |
| **Walk away / contingent movement** (Aktipis 2004, pairs; Aktipis 2011, groups) | None by itself (a mechanism) | Yes in its prisoner's-dilemma payoffs | No: payoffs set by hand | Defectors by mutation | Leaving uncooperative partners or groups resisted invasion and invaded from low frequency. Ecology must supply the payoffs, as in the candidate. Its trigger is the partner's or group's behaviour, as in arm A; Lewis et al.'s trigger is low energy income instead. |
| **Roving free riders** (Enquist and Leimar 1993; Dugatkin and Wilson 1991) | None (a mechanism risk) | n/a | n/a | Mobile cheaters that move on before being found out | **The main risk of the candidate**: mobility can favour cheaters as much as cooperators. |
| **Embodied capital, long childhood** (Kaplan et al. 2000; Kaplan, Gurven and Winking 2009, local; Gurven and Kaplan 2007, local) | Children are net consumers until the late teens; adult net production peaks at about 45 (about 1,750 kcal per day) | For own children: parental investment, not a dilemma among non-kin | Yes: transfers from high to low producers raise growth and survival | Not relevant for kin | Hooper et al. (2015, Tsimane) find transfers follow kinship times productivity. Tried here (kin line, family provisioning): benefit far below the bar. **Not proposed**; dependants may later add eaters to the candidate (Lewis et al. 2014 note that non-producers can be carried). |
| **Cooperative breeding, grandmothers** (Hawkes et al. 1998; Hrdy 2009; Kramer 2010) | Childhood dependency again | Mostly kin-directed | Yes | Kin-structured | Kin line closed 2026-12-16. **Not proposed.** |
| **Costly signalling / show-off** (Hawkes 1991; Smith and Bliege Bird 2000; Gintis, Smith and Bowles 2001, local) | Big, variable catches as a signal of quality | At equilibrium the signal pays the signaller (mates, allies): **no dilemma** | Partly: the benefit is social (mate choice), not ecological | Low-quality individuals that cannot afford the signal | Needs mate choice; benefit not from the ecology. **Not proposed.** |
| **Harsh environments favour cooperators in the long run** (Smaldino, Schank and McElreath 2013) | Death when energy runs out | Yes (prisoner's dilemma, set by hand) | No: payoffs set by hand | Defectors | Defectors win in the short run and cooperators survive through group survival. Warns that a camp model can hold cooperation through camp extinction rather than within-camp selection. |
| **Lab test of risk reduction** (Kaplan, Schniter, Smith and Wilson 2012) | Variance in returns, in a virtual world built to rule out tolerated theft and signalling | Human players, not a model | n/a | n/a | Support for the risk-reduction motive in people; not a model to port. |
| **Need-based transfers** (Aktipis et al., Maasai osotua, simulated ecologies) | Livestock losses; concave survival | Yes | Partly | Not the focus | The same as the insurance lines above. **Not proposed.** |
| Meta-analysis (Jaeggi and Gurven 2013) | n/a | n/a | n/a | n/a | Reciprocity, kinship and tolerated scrounging each had a positive effect on food sharing, independent of the others, with effects of similar size. All three are associated with sharing in real foragers. |

## 4. Reading across the table

1. **Spoilage and a full store make giving free.** They lower what the giver loses to nothing when the food would otherwise be lost
   (rung 18b, seasonal_exchange, Winterhalder 1996). A gift then helps without a dilemma: the easy case of CLAUDE.md section 1.
   Starvation near zero is different: it can raise the receiver's gain while the giver still pays. In this project that route was
   screened three times and fell short (section 2), so it is not proposed again here, though it is not ruled out in general.
2. **The literature also places a dilemma with an ecological benefit in production.** Hawkes (1993) and Lewis et al. (2014) put the cost
   in *hunting*: big, unpredictable, perishable packages that the hunter cannot keep to itself. Spoilage then works *for* the design. It
   creates the benefit (food that would rot is eaten, so the population gets more food, not moved food). It also keeps the hunter's own
   return low, which creates the dilemma.
3. **That turns sharing into a public goods game with an ecological multiplier.** As in the restrained-grazing and punishment lines, such
   a game needs a protection. Kin by place is closed. Two protections fit this ecology: **leaving** camps where too few others hunt
   (Lewis et al. 2014; Aktipis 2004, 2011), and **targeting** shares to those seen hunting (the fixed rule that worked in
   `stag_hunt_sharing`). With spoilage, refusing a share costs the refuser no food, but it also gains the refuser nothing, so strictness
   may drift.

## 5. The candidate: spoiling big game, hunting as a public good, with two protections as separate arms

**World (a camp model, rule-based, CPU).** About 200 foragers in about 20 camps. Each step a forager hunts (with the chance of its
inherited, continuous hunting effort h) or gathers.

- *Gathering*: a small, reliable return g, eaten at once.
- *Hunting*: an extra cost k; with chance q a carcass of size P. The carcass lies in camp for a short time, and every eater can eat at
  most B of it before it spoils.
- *Life*: upkeep, a birth at an energy threshold (the PPG rule), death at zero.
- *Mutation*: in hunting effort and in the protection trait, in small steps, so half-hearted hunters keep arising.
- **Population regulation, still open.** As sketched, every extra hunter adds food (expected income 1 + 1.9h per step in the example
  below), so nothing limits the population. The screen needs a regulating process from the ecology before anything else, for example
  plants and game per camp area that are used up and regrow (g and q falling with the number of foragers in a camp's area). Game that
  can be over-hunted adds a commons on top of the public good; that would change the dilemma and must be kept separate (one variable at a
  time). Until this is specified, the population size, camp sizes and the feasibility of neutral trials (check 8) are assumptions.

**Arms (each against its own control, one protection at a time).**

- **Arm 0, no protection (the dilemma)**: everyone in camp eats (tolerated scrounging, compulsory as in Lewis et al. 2014). Expected:
  scroungers take over.
- **Arm A, leaving**: a forager leaves its camp for another when the share of hunting it has seen there over a window falls below its
  inherited threshold θ; leaving has a travel cost. Control: leaving at the same rate but at random times (trigger shuffled). A second
  trigger, low net energy income as in Lewis et al. (2014), is a different variable and would be a separate arm.
- **Arm B, targeting**: a carcass is eaten only by the hunter and by camp members whose observed hunting is above the hunter's inherited
  threshold τ. Refusing costs no food (the rest spoils) and has no defence cost in the simplest version; a defence cost is a later
  variable. Control: the observed hunting records shuffled. This is the evolving version of the fixed rule that rescued stag hunting
  in `stag_hunt_sharing`.

**A rough calculation on paper (immediate expected food only; values chosen to show the structure, a screen would map them).**
g = 1, k = 0.1, q = 0.1, P = 30, B = 5, camp of n = 6 to 10, no protection (arm 0).

- *The hunter's direct return* (from its own catches, not counting other hunters' catches it also eats): q x min(B, P/n) - k. It is at
  most q x B - k = 0.4 per hunting step, **against 1 from gathering**, whatever the camp size, because nobody can eat more than B of a
  carcass. This is the condition qB - k < g. In a camp of 10 the hunter's share is P/n = 3, its direct return 0.2 and the **cost
  c = 0.8 per hunting step**; in a camp of 6 it is 0.4 and c = 0.6.
- *The camp's gain*: q x min(P, nB) = **3 meat per hunting step against 1.1 from gathering**, as soon as at least 6 eaters are in camp,
  so the camp gains 1.9 food per hunting step (check 3). The other members together gain 2.5 to 2.7: **b/c about 3.4 (camp of 10) to
  4.2 (camp of 6)**, at any frequency of hunters, as long as the camp holds enough eaters (check 2). With fewer eaters, part of the
  carcass spoils and b falls.
- *What a protection must deliver in arm A*: hunting is favoured, in this fixed-size, linear-food approximation, if the regression of
  the **other camp members' mean hunting effort** on the focal forager's own effort exceeds c/b = **0.24 to 0.30**. (With the whole
  camp, the focal forager included, the same condition reads R > (g + k)/(qP) = 0.37; both say the same thing.) Variable camp sizes,
  travel costs and non-linear fitness change these numbers; they are a guide for the screen, not a sufficient condition.
- *Arm B*: where targeting works, an identified non-hunter is left with g = 1 while hunters in an all-hunter camp get about
  qP - k = 2.9: cheating then does not pay when hunting is common. That is the protection working, not an absence of a dilemma; arm 0
  holds the dilemma. The open question for B is whether τ stays strict (check 5).
- **These are food units, not offspring.** With lumpy catches, death at zero and threshold births, food differences need not become
  the same birth differences. Checks 1 and 2 are met energetically under these assumptions; in births they are unknown until the
  screen measures them.

**Why this differs from what failed.**

- `stag_hunt_sharing` had sharing without spoilage and without leaving; its targeting was a fixed rule. `food_calls` had short-lived food
  and no exclusion or leaving. `joint_harvest_partner_choice` left a slacker in *pairs*, where the harvest curve, not spoilage, set the
  stakes, and its leaving had a search cost.
- Whether either protection pays its user privately is unknown. Leaving raises the leaver's expected meat only if the new camp is
  better, and it may not repay the travel cost. Refusing a share gains the refuser nothing, so a strict τ may be neutral and drift.

**Main risks, named before any screen.**

- **Roving scroungers** (Enquist and Leimar 1993), arm A: scroungers with a high θ also leave low-hunting camps and move into hunter
  camps, and nothing excludes them. Cooperation then holds only if hunters keep leaving faster than scroungers arrive (Aktipis 2011).
- **Strictness drifts** (both arms): when all hunt, θ and τ are never used and drift, as demands faded in joint harvest (check 5).
- **Camp extinction instead of selection** (Smaldino et al. 2013; Lewis et al. 2014's own comparisons): cooperation could last because
  scrounger camps fail, while within every camp scroungers still win. The screen must split selection into within- and between-camp
  parts and test level 2 within the population.
- **A mixture, not level 2**: Lewis et al. kept about 10% free riders. A stable mixture of hunters and scroungers is not level 2
  (food_calls showed the same).
- **No regulation found that keeps the dilemma** (above): a regulating process may change who gains from hunting.
- **Real foragers**: among the Hadza, Smith et al. (2018) found cooperators assorted in camps despite much moving, but detected no
  preference to live with cooperators; people responded in kind to their camp-mates. This does not rule out arm A, but it gives it no
  support from that population.

## 6. The eight entry checks (CLAUDE.md section 3)

| Check | Arm A (leaving) | Arm B (targeting) |
| --- | --- | --- |
| 1. Cheating pays at the cooperation level really reached | **Met energetically on paper** for the ecology without protection (arm 0): qB - k < g, at every frequency. In births: unknown. At the level the screen reaches: unknown. | Same for arm 0 |
| 2. The ecology produces the benefit, clearly above the cost, rare and common | **Met energetically on paper** while camps hold about 6 or more eaters (b/c about 3.4 to 4.2); falls in small camps, and leaving may make camps small. In births: unknown. | **Only when eligible hunters are common.** A rare strict hunter has no eligible eaters: it eats qB = 0.5, pays k = 0.1, against g = 1 from gathering, so hunting lowers camp food by 0.6 per step and benefits nobody. Missing when hunters are rare |
| 3. More food, not moved food | **Met on paper**: meat that would spoil is eaten (+1.9 food per hunting step in the example) | Met on paper only when eligible hunters are common; when rare, the surplus spoils |
| 4. Protection acts many times per life, before a cheater reproduces | **Unknown**: timing can be set (observation window, travel cost) but is not yet shown to beat a cheater's time to reproduce | **Unknown**: a refusal is possible at every carcass, but before a cheater reproduces depends on q and the birth threshold |
| 5. Strict as good as lenient, with errors | **Unknown** | **Unknown, at risk**: refusing gains the refuser nothing, so strictness is at best neutral and may drift; errors in observing hunting may make strict hunters refuse unlucky hunters |
| 6. First screen has evolving traits, half-hearted cheaters, continuing mutation | **A design requirement** (h and θ continuous and mutating), not a demonstrated property | **A design requirement** (h and τ) |
| 7. Run-down protection can recover | **Unknown** | **Unknown** |
| 8. Control loses cooperation, also with newborns next to the parent; tests finish | **Unknown**: with newborns in the parent's camp, kinship may keep hunting on its own; whether neutral trials finish depends on the open population regulation | **Unknown**, same |

Summary: checks 2 and 3 met energetically on paper for arm A, and for arm B only once hunters are common; check 1 met energetically for the ecology without protection; check 6 a
design requirement; checks 4, 5, 7 and 8 unknown. Births, not food, decide; those are untested.

## 7. Proposal

One proposal, for the user's approval. Nothing is built before that.

- **Goal**: level 2 (once hunting is common, rare scroungers and half-hearted hunters are selected out), through a dilemma and a benefit
  that both come from the ecology. Level 1 (hunting starting rare spreads and persists while scroungers keep arising) is not expected
  first: a lone hunter's catch is eaten by scroungers.
- **How**: first close the design gap (a regulating process from the ecology that keeps the dilemma of arm 0), then a CPU-only theory
  screen of the camp model. It maps (q, P, B, k, camp count, travel cost) to find where (i) the dilemma holds in births at the level
  reached (arm 0), (ii) each protection produces the needed assortment without kinship, and (iii) with h and θ or τ evolving under
  mutation, hunting stays high where the arm's own control loses it. Pass bars, a halfway kill rule and the invader set (pure scroungers,
  half-hearted hunters, roving scroungers with high θ, hunters with θ = 0 or τ = 0) are fixed in a pre-registration first. Only if an arm
  passes is a PPG port proposed, with prey kept as a rule-based source of large, spoiling carcasses.
- **Chance**: screen passes (either arm) **~15%**, a subjective, low-confidence estimate. Basis: targeted sharing worked as a fixed rule
  in `stag_hunt_sharing`, but `food_calls`, untargeted sharing and partner choice all fell short on near relatives of this question;
  roving cheaters are a known counter-result for arm A; strictness may drift in arm B; Lewis et al. kept a 10% mixture with a different
  trigger; and population regulation is not yet designed. If it passes, **level 2 reached in PPG ~10%** (basis: every earlier port to
  PPG lost ground against its toy model).
- **Where**: new module `EvolvedCooperation/ecological_models/spoiling_game_camps`, cloned from
  `EvolvedCooperation/ecological_models/joint_harvest_partner_choice`. That module already has leaving with an evolving choosiness,
  cheaters of every degree, mutation, a screen over many ecologies and a robustness rule; the change is pairs to camps and the harvest
  curve to a spoiling carcass. The sharing rules (to all neighbours, or targeted) come from
  `EvolvedCooperation/ecological_models/stag_hunt_sharing`.

**Or none.** If the user judges the design too close to `food_calls` and `stag_hunt_sharing` (it is those two plus spoilage and an
evolving protection), the honest alternative is to record that no suitable design was found. The table in section 3 holds no other model
that meets checks 2 and 3 with a dilemma and a benefit from the ecology.

## 8. Prediction against outcome

| Prediction (CLAUDE.md section 6, 2026-12-16) | Chance given | Outcome of this comparison |
| --- | --- | --- |
| A suitable design found | ~30% | **Partly**: one candidate with two arms; arm A meets checks 2 and 3 energetically on paper, arm B only once hunters are common; checks 4, 5, 7 and 8 unknown, population regulation open, and a named counter-result for arm A (roving cheaters). Not suitable by the user's bar until a screen. |
| Level 2 from there | ~10-15% | Not tested. New estimate: screen ~15% x PPG level 2 ~10%, so about 1.5% end to end from today. |

Second opinion: Codex (gpt-6.1-sol, medium) reviewed the first draft on 2026-12-16. It confirmed the arithmetic and found that the
world had no population regulation, that the gift lesson was stated too generally, that checks were judged in food rather than births,
that the assortment threshold needed a definition, that section 2 left out targeted sharing's success and the rescue simulation's
higher ratios, that Lewis et al.'s trigger differs from arm A's, and that checks 4 and 5 were overstated. All were taken up in this version. A targeted re-review the same day found them resolved (population regulation acknowledged as open) and one new point: arm B
produces no benefit when hunters are rare. That was fixed in checks 2 and 3.

## 9. Partial decay of carried food: a check on paper (2026-12-16)

**Status: a calculation for one forager at a time, not a simulation of a population and not a registered test. It met the bars fixed before its
first run.** Asked for by the user, from their idea: limited intake plus food that degrades. Script: [partial_decay.py](partial_decay.py)
(about 25 minutes on 28 cores, with `--wait` for the birth wait); output: [partial_decay_results.json.gz](partial_decay_results.json.gz).

**Answer.** In a band of settings, meat that is slow to eat and quick to rot gives what the gift lines lacked: a gift worth at least 3 times
its cost *in births*, a real cost to the giver, and more foragers fed from the same carcasses. Both of the user's ingredients are needed.
**It does not show that giving lasts.** A forager that never gives does better among givers in every setting that met the bars, so everything
depends on a protection, and none was tested.

### The idea

A forager carries more meat than it can eat today. What it keeps rots in part before it is eaten. Let f be the share of the gift that the giver
would still have eaten later. With PPG's births as today, no other deaths, no wait between births, and a population that neither grows nor shrinks,
a unit of food *eaten* is worth the same to everybody (1/5 birth). So a gift to somebody with empty hands, who eats it at once, is worth
**1/f times its cost**. With other deaths or a wait the value differs somewhat by state, which the script includes: with other deaths a gift of 2
is worth about 0.37 to 0.39 births instead of 0.40. Food that rots at once
gives f = 0 (free, no dilemma); food that never rots gives f near 1 (moved energy, no benefit).

As a check on the script: with no rot and no limit on eating, it gives b/c = 1.000 and 0.200 births per unit. This is the "moved energy"
pattern in its pure form: it follows from PPG's birth rule, whoever is hungry.

### The model

Energy in days of upkeep (one day is about 100 steps in the base world): birth at 12, a newborn gets 5, death at 0, the body holds 24. Each day:
catch a carcass of P days' food with a fixed chance; meet one other forager; eat at most A; pay 1; what is still carried rots with a given
half-life. The chance of a catch is set so that a newborn has one birth on average. Gift rule: who carries at least 2 more than today's meal and
a reserve ("keep") gives 2 to somebody with empty hands. Carried meat is capped at twice a carcass plus one gift, and rounded at random to whole days of
food (right on average); both were varied (below). The births are exact for this model; only the exchange between two partners is drawn at random (20,000
pairs). Mapped: P 5 to 40, A 2 to 8, half-life from a quarter of a day to never, keep 0 to 10.

### Bars (fixed before the first run) and outcome

| Bar | Asked | Outcome |
| --- | --- | --- |
| 1 Worth | b/c at least 3 in births, when nobody else gives and when everybody does | met in the band below |
| 2 Costly | b/c at most 20, cost at least 0.01 births | met |
| 3 Common | givers and receivers each at least 5% of forager-days | met; never the only bar missed |
| 4 Repaid | two lasting partners who both give: gifts received later worth at least 1.5 times all gifts given (a count of gifts at average values) | met, with partners for life; in births, see below |
| 5 More food | the same carcasses feed at least 5% more foragers | met: median +25% (middle 90%: 12 to 51%); rescue gifts gave about 1% |
| **Together** | same "keep", two neighbouring half-lives, two neighbouring P or A, with and without 1% other deaths a day | **met** |

133 of 864 cells met all five. With finer units of food (half days) 129 did and with a cap of four carcasses 133; 116 cells passed in all three versions. Half-lives (in days) where they were met both with and without other deaths, for at least one "keep":

| Carcass P (days of food) | Eats at most 2 a day | 4 a day | 8 a day |
| --- | --- | --- | --- |
| 5 | 0.5 to 1 | none | none |
| 10 | 0.5 to 2 | 0.5 | 0.5 |
| 20 | 1 to 4 | 0.5 to 1 | 0.5 |
| 40 | 0.5 to 4 | 0.25 to 1 | 0.25 |

So the band needs big carcasses, slow eating and a half-life of at most about 4 days. The faster foragers eat, the narrower it gets: they turn the
carcass into births themselves. An example (P = 20, A = 2, keep 2):

| Half-life (days) | b/c, nobody / all give | Foragers fed | Bars |
| --- | --- | --- | --- |
| 0.5 | 18 / 42 | +35% | missed: almost free |
| 1 | 7.4 / 12.7 | +43% | met |
| 2 | 4.1 / 6.9 | +37% | met |
| 4 | 2.7 / 4.3 | +29% | missed: worth too little |
| never rots | 1.1 / 2.4 | +4% | missed |

With a wait of 10 days between births more cells met the bars (227 of 864), and giving keeps its cost there.
In `specialist_exchange` and `seasonal_exchange` the cost was no longer visible with a wait.

### Added after the first result and a Codex review (reported, not part of the bars)

- **Keeping up the exchange pays the giver, in births, if the partner does the same.** Compared are the giver's births if both go on giving as long as both live,
  and its births if it refuses now and neither ever gives again. The difference was above zero in all 133 cells: median +0.87 (middle 90%: 0.18 to 8.4), where a
  newborn has one birth on average. Without rot it is negative (-1.3 in the example). This assumes a partner that reacts without error. It is not yet a
  protection: no strategies compete.
- **There is a dilemma, and it is strong.** In all 133 cells a forager that never gives has more births among givers than a giver: median 1.17
  against 1 (middle 90%: 1.02 to 1.53). A lone giver among non-givers has fewer: median 0.84 (0.66 to 0.98).
- **Half-hearted givers are nearly as big a threat.** One that keeps 10 more than the rule asks had a median of 1.13, and at least as many births as a giver in all 133 cells. Milder
  cheaters are what broke restrained grazing. A protection must notice *how much* somebody gives, not only whether.
- **It needs partners that stay together.** With a 5% chance a day that they separate, keeping up the exchange still paid in births in 123 of the 133
  cells; with 10% in 97; with 20% in 46 (in bar 4's terms: 99, 75 and 46).

A second, separate piece of code that follows single random lives gave the same births in three cells (for example 1.382 against 1.382 for a never-giver).

### What it does not show

- **Nothing evolves and no population is simulated.** The exchange pays the giver when both partners are faithful and make no errors. That does not say that
  strict partners beat lenient ones or that cheaters are kept out. That is where `joint_harvest_reciprocity` lost: work was kept in no run
  once demands and forgiveness could evolve.
- **Meeting is free and sure:** one other forager every day, always noticed, and the partner is known. Catches are independent of each other and of numbers.
- **Feeding more foragers assumes the same number of carcasses.** More foragers may hunt the game down.
- **Others cannot help themselves.** If camp-mates can take meat unasked (tolerated theft), giving is not a decision.
- **The settings are far from PPG today**, where a catch is eaten at once and is worth about 2.3 days. A port needs big prey, a limit on eating, carried
  meat and rot. These are realistic, but the numbers are chosen, not measured in real foragers.
- 432 settings per death rate were looked at. The bars ask for neighbouring settings to agree, but this is a map, not a test.

### A correction

In the discussion before this check I (Claude) said that partial decay had never been tested here. That was too strong. In the indirect-reciprocity ladder
(rungs 18a and 18b) a predator's *whole* store kept half its energy per step, for giver and receiver alike. New here is that *carried* food
rots while *eaten* food keeps its value.

### The eight entry checks, for gifts of rotting meat between partners

| Check | State |
| --- | --- |
| 1. Cheating pays at the level really reached | **Met when all give or nobody does** (calculated, in births); the level a population reaches is unknown |
| 2. Benefit from the ecology, clearly above the cost, rare and common | **Met in the band** (calculated, in births) |
| 3. More food, not moved food | **Met in the band**: less meat rots |
| 4. Protection acts many times per life | **Unknown**: no protection was built. Lasting partners give it chances to act: in half of the 133 cells at least 57% of gifts were followed by a return gift |
| 5. Strict as good as lenient, with errors | **Unknown, the main risk** |
| 6. Evolving traits, half-hearted cheaters, mutation | A requirement for the next step (how much to keep, how strict to be) |
| 7. Run-down protection can recover | **Unknown** |
| 8. Control loses cooperation; tests finish | **Unknown** |

### Second opinion

Codex (gpt-6.1-sol, medium) found no bug in the calculation and confirmed the numbers against the output. It found that bar 4 counts gifts and does not show a
gain in births, that the pair draws were presented as exact, that the cap and rounding of carried meat were neither disclosed nor varied, and that the
1/5-birth rule was stated too broadly. All were taken up: the gain in births was calculated and two versions were added. A targeted re-review found the new
code correct. The verdict on the bars did not change.

### Prediction against outcome

| Prediction (2026-12-16, before the check) | Chance given | Outcome |
| --- | --- | --- |
| A range of retention with b/c of at least 3 in births and enough chances to repay | ~35% | **Yes** |
| Level 2 later, if so | ~10% | Not tested |

## Sources

Local (HBP Dropbox, `01. HBP/External HBP Research/Documents`):

- Lewis, Vinicius, Strods, Mace and Migliano (2014). High mobility explains demand sharing and enforced cooperation in egalitarian
  hunter-gatherers. *Nature Communications* 5: 5789. Read for this note: abstract, results on free riders (time average about 10%).
- Kaplan, Gurven and Winking. An evolutionary theory of human life span: embodied capital and the human adaptive complex. In
  *Handbook of Theories of Aging* (filed as "Human Life Span - Embodied Capital ... (n.d.)"). Net production peaks about age 45.
- Gurven and Kaplan (2007). Longevity among hunter-gatherers: a cross-cultural examination. *Population and Development Review*.
- Gintis, Smith and Bowles (2001). Costly signaling and cooperation. *Journal of Theoretical Biology*.
- Smith, Larroucau, Mabulla and Apicella (2018). Hunter-gatherers maintain assortativity in cooperation despite high levels of
  residential change and mixing. *Current Biology* 28: 3152-3157 (Hadza: assortment persists with mobility, but no evidence of a
  preference to live with cooperators; people respond in kind).

Checked online (2026-12-16):

- Winterhalder (1996). A marginal model of tolerated theft. *Ethology and Sociobiology* 17: 37-53.
  [eScholarship](https://escholarship.org/uc/item/2m40q8cx)
- Hawkes (1993). Why hunter-gatherers work: an ancient version of the problem of public goods. *Current Anthropology* 34: 341.
  [journal](https://www.journals.uchicago.edu/doi/10.1086/204182)
- Aktipis (2004). Know when to walk away: contingent movement and the evolution of cooperation. *J. Theor. Biol.* 231: 249-260;
  Aktipis (2011), *Evolution and Human Behavior* 32: 263 (groups). [ADS record 2011](https://ui.adsabs.harvard.edu/abs/2011EHumB..32..263A)
- Smaldino, Schank and McElreath (2013). Increased costs of cooperation help cooperators in the long run. *American Naturalist* 181:
  451-463. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC3835414)
- Kaplan, Schniter, Smith and Wilson (2012). Risk and the evolution of human exchange. *Proc. R. Soc. B* 279: 2930-2935.
  [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC3385467)
- Hooper, Gurven, Winking and Kaplan (2015). Inclusive fitness and differential productivity across the life course determine
  intergenerational transfers in a small-scale human society. *Proc. R. Soc. B* 282: 20142808. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC4345452)
- Jaeggi and Gurven (2013). Reciprocity explains food sharing in humans and other primates independent of kin selection and tolerated
  scrounging: a phylogenetic meta-analysis. *Proc. R. Soc. B*. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC3757985)
- Need-based transfers in simulated ecologies (Aktipis and colleagues). [PDF](https://www.humangenerosity.org/wp-content/uploads/2015/02/Hao-et-al-2014.pdf)

Cited from standard knowledge, not re-checked here (verify before quoting them on the site): Blurton Jones (1984, tolerated theft);
Winterhalder (1986, diet choice, risk and food sharing); Kaplan and Hill (1985, Ache food sharing); Cashdan (1985); Gurven (2004, *BBS*
review "To give and to give not"); Hawkes (1991, show-off); Hawkes, O'Connell and Blurton Jones (1998, grandmothers; 2001, Hadza meat
sharing); Kaplan, Hill, Lancaster and Hurtado (2000, *Evolutionary Anthropology*); Smith and Bliege Bird (2000, Meriam turtle hunting);
Enquist and Leimar (1993, *Animal Behaviour*, mobile free riders); Dugatkin and Wilson (1991, "Rover"); Hrdy (2009); Kramer (2010).
