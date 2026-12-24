# A gain with reputation: a camp fire whose camp can refuse (2026-12-24)

**Status: a paper design note, no code, no runs.** Asked for by the user on 2026-12-24 ("do the gain with reputation design
note"), after [`../gain_and_dilemma_across_lines/README.md`](../gain_and_dilemma_across_lines/README.md). That comparison
found that the lines with both a gain to the population and a dilemma came closest, but were protected only by place, and
that reputation was never combined with a gain produced by the ecology. This note works out one such design and checks it
against the eight entry checks (PredPreyGrass `CLAUDE.md` section 3). Building or running anything needs the user's
approval; it would reopen the search (section 6 of that file).

**Outcome (2026-12-24):** the user approved the trial of section 6 ("run the camp fire gate trial"); registered and run in
EvolvedCooperation `ecological_models/camp_fire_gate` (three seeds as sketched; strictness starting at 0.5). **STOP**: at cost
2.9 the gate kept mean fuel at 0.23 (0.25 needed), at 3.5 helping was lost. Within the crowding variant the gate worked and
its information mattered (shuffled gate and matched random refusal lost helping like no gate), but crowding alone took most
of the camp fire's helping, and the gate kept helping only up to the same cost (2.3) as the camp fire without either.
Strictness rose only where helping was cheap. Line closed (hard stop). The text below is as written before the trial.

## Short answer

- **Candidate:** the camp fire world (EvolvedCooperation `ecological_models/camp_fire_screen`), with one new ingredient: a
  camp **refuses or expels** predators in bad standing, judged by the fuel they were seen to bring. The camp fire's own
  write-up already names "camps that can refuse newcomers" as a possible next line.
- **Why this one:** the camp fire is the group C line with a gain measured in predators (the same prey fed 26 to 27% more
  of them when all helped at 0.5) and a dilemma by its registered check. It failed on one point: predators that follow warm
  camps (freeloaders that move in) went with the collapse above a fuel cost of 2.3, so helping lasted only over costs
  spanning a factor 1.36 (1.5 was needed). A gate by standing aims at exactly those freeloaders.
- **The central difficulty, found on paper:** in the camp fire, warmth is shared without rivalry: one unit of fuel warms
  every camp member alike. That is what makes the gain, but it also means that **refusing a freeloader frees no warmth for
  anyone**. So a strict gate is no better for its user than a lenient one (entry check 5 fails), and strictness would
  drift away under mutation, letting freeloaders back in. Making warmth rival (shared out among sitters) makes strictness pay,
  but turns the fire back towards a gift that moves energy, which stage 33 found weak.
- **A middle way:** warmth stays shared up to a comfortable circle (about the seven full helpers a fire needs) and thins
  beyond it. Then a refusal pays the camp's members a little once the camp is crowded, and costs nothing otherwise.
  Whether that is enough is the open question. It cannot be settled on paper; a short evolving trial in the existing model
  would show it (entry check 6 asks for such a trial before any registration anyway).
- **Recommendation:** no build yet. If the user wants to go on, the next step would be a short evolving trial (two seeds, a
  few costs, as the camp fire's own trials), with a stop rule written beforehand: does strictness stay high, and does helping
  last over a wider band of costs than without the gate? Rough chances below.

## 1. The world it builds on

From `camp_fire_screen/world.py` and its README (unchanged numbers):

- 144 camps on a 12 x 12 torus, each with a hunting ground of living prey; predators hunt within 3 camps.
- PredPreyGrass upkeep 0.15 per step, birth at energy 12, a child gets 5.
- A predator with fuel trait x pays a cost of k times the warmth it gives itself, and gives **every member of its camp,
  itself included**, that warmth (in proportion to x) as less upkeep. Warmth adds up to a ceiling of 30% of upkeep per head, reached by seven full helpers. A camp has 14 places.
- With chance 1/75 per step a predator looks at a camp nearby and moves there with probability `move` (an evolving trait)
  if a member is warmer there: this is the freeloader that wore helping down.
- Newborns start in the mother's camp (10% next to it).
- Outcome of the registered screen: helping arose, lasted and was lost in both controls at k = 1.7 to 2.3 (a factor 1.36);
  without following it stayed at 0.46 to 0.58 at every cost up to 3.5 (two reported arms, not judged).

So the camp fire already passes most of what the gain comparison asks for: a gain from saving energy (partly set by hand:
the warmth per unit of fuel), a dilemma, many acts per life. What it lacks is protection against freeloaders who move in.

## 2. The new ingredient: standing and a gate

All of it is a sketch for discussion, not a fixed design.

- **Standing.** A predator's standing is the fuel it was last seen to bring. Camp-mates see it with chance q each step (q =
  0.8 as in the indirect-reciprocity grid model is one choice). A predator is in good standing with an observer if its seen
  fuel is at least that observer's **strictness** s, an evolving trait (0 = admits anyone).
- **Gate at entry.** A predator that tries to move into a camp is admitted if a randomly drawn member in good standing,
  judging by that member's strictness and its own view, finds the newcomer good. A newcomer nobody there has seen is judged by
  its standing in its old camp, seen with chance q (one choice; it could also be refused or admitted by default).
- **Expulsion.** Each step, with a small chance, a resident in bad standing with a randomly drawn member in good standing is
  sent to a camp nearby, where it meets that camp's gate. This reaches never-helpers born in the camp, who are not caught
  at entry, and lets the protection act many times per life.
- **Who may judge:** only members in good standing. If a camp has none, it has no gate and works as in the camp fire now
  (this is the recovery rule, entry check 7).
- **Crowding (the middle way of the short answer):** warmth per head is as now up to 7 members and falls in proportion to
  7 / n beyond (n members, at most 14). One choice, set by hand like the warmth per unit of fuel.
- **Controls:** (a) standing shuffled: the gate judges each predator by the seen fuel of a random other predator;
  (b) refusal at random at the same rate as the real gate refuses in the same run (so that a shuffled gate with a different
  effective threshold is not mistaken for the loss of information). References in the same batch: no gate with crowding,
  and the camp fire as it is (no gate, no crowding).

## 3. Does a strict gate pay its user? (entry check 5)

The question that decides whether reputation can do any work here. Per step, take a camp with n incumbent members, and let
W be the warmth per head from all fuel in the camp, already capped at the ceiling, before the crowding factor.

- **Without crowding** (the camp fire now): every member gets W whatever n is. Admitting a freeloader changes no member's
  warmth. A strict judge and a lenient one do equally well; only the camp's later helping share differs, and that benefit
  falls on all members and on their kin in later steps, not on the judge in particular. So a refusal has no direct payoff
  for the judge. Strictness is then a second-order public good: it can still be selected, through relatedness and through
  the later success of strict camps, as helping itself is in the camp fire, but only indirectly. Drift under 1% mutation per
  trait is a risk, not a prediction (it is what let defectors back in through unconditional cooperators in other lines; not
  tested here).
- **With crowding:** when a camp already has n of at least 7 incumbents, admitting one more lowers every incumbent's warmth,
  the judge's included, from W x 7 / n to W x 7 / (n + 1): an **avoided crowding loss** of 7 W / (n (n + 1)) per incumbent
  per step while the newcomer stays. At the ceiling W = 0.045 per step (30% of upkeep 0.15) and n = 10, about 0.0029 per
  step, about 2% of upkeep. This is not the net payoff of a refusal: it leaves out the warmth a refused newcomer would have
  brought (zero for a freeloader, not for a helper refused in error), whether this judge is the one drawn, and any later
  effects. So in a crowded camp, a refusal that succeeds against a newcomer who would have stayed pays the judge a little
  each step, over many steps.
- **With fewer than 7 incumbents** (the first loss comes when a camp of 7 admits an eighth) a refusal frees nothing, so a gate
  at small camps gives the judge no direct payoff.

**Reading:** with crowding, check 5 becomes "probably weakly met, in crowded camps". Whether that weak, intermittent payoff
keeps strictness high against 1% mutation per trait cannot be told on paper: in the grid model, by contrast, help to those
in bad standing fell to 0.003 because each such act cost the helper its whole cost at once. This is the main uncertainty
of the design.

## 4. The eight entry checks

| Check | Status | Reason |
|---|---|---|
| 1 Cheating pays at the level reached | **met in the camp fire** (registered check 6, at the passing costs); with a gate, unknown | a freeloader admitted pays nothing and gets the camp's warmth; a working gate lowers the payoff to cheating (with seen fuel only at chance q, delays and unseen newcomers, it need not remove it) |
| 2 The ecology produces the benefit, clearly above the cost, rare and common | **partly** | saved upkeep from shared warmth; the warmth per unit of fuel is set by hand (the user accepted this for the camp fire on 2026-12-22); when helpers are rare, fires are small, but helping arose from none in the passing band |
| 3 More food instead of moved | **met** (a saving, not a transfer) | the same prey fed 26-27% more predators; as a rough guide this is far below the grid model's +136 to +230% where helping by reputation lasted in most runs (stages 32-33), so the gain may be too small for reputation |
| 4 Protection acts many times per life | **likely met** | gate at every move and a small chance of expulsion every step; to be counted in a trial |
| 5 Strict at least as good as lenient, with errors | **weak or missing** | section 3: neutral without crowding, weakly met with it; errors (q below 1) make strict judges refuse some helpers, which costs the camp |
| 6 Evolving traits, half-hearted cheaters, mutation, short trial before registration | **can be met** | fuel, move and strictness all evolve by degrees with the camp fire's mutation; half-helpers arise; a short trial is the proposed next step |
| 7 Run-down protection recovers | **met by design** | a camp without members in good standing has no gate and behaves as now; members who bring fuel regain standing |
| 8 The control loses cooperation, also with newborns next to their parent, and tests finish | **main risk** | place already keeps some helping (the camp fire kept it at low costs even with random birth), so a shuffled gate may not lose helping where the camp fire alone keeps it. The test would therefore be whether the gate **widens the band of costs** beyond the camp fire's 1.36 and the shuffled gate does not; neutral trials were not part of the camp fire and would need their own timing check |

Met: 3, 7 (and 1 for the camp fire itself). Partly or likely: 2, 4, 6. Weak or a risk: 5, 8. By the rule of section 3,
point 2, a missing check needs a reason to go on: here the reason is that check 5 can be measured cheaply in the existing
model before anything is registered.

## 5. What would matter for the goal, and can the design give it?

- **What would matter:** level 2 with a dilemma (once helping is common, freeloaders that move in and never-helpers born in
  the camp do not spread), then level 1 (helping that starts rare arises and lasts while they keep arising), **outside PPG
  first**, in a world with PPG's energy rules, and only then a port to predators in PPG.
- **Can it give it?** Only if the gate is kept strict by selection and widens the band of costs over which helping lasts
  (check 5 and 8), and the wider band comes with helping itself (fuel), not only with emptier camps: a gate could also widen
  the band by keeping camps small and so lowering the load on each fire. A trial would therefore report refusals,
  expulsions, moves, camp size and fuel side by side. If strictness drifts away, the design reduces to the camp fire that already failed. A narrower,
  weaker result is also possible: the gate helps, but only with crowding set by hand, which would be a partly assumed
  benefit again.
- **Not answered here:** whether the +26% gain is large enough for reputation to work (stage 33 points to "large gain
  needed", but in a different model, by a rough guide); whether predators that learn rather than inherit would use the gate.

## 6. If the user wants to go on: a short evolving trial

A sketch, to be pre-registered only after the user's approval:

- **Where:** a new module `EvolvedCooperation/ecological_models/camp_fire_gate`, cloned from
  `EvolvedCooperation/ecological_models/camp_fire_screen` (the world this note builds on; the only line in group C with a
  gain measured in predators), with standing, gate, expulsion and crowding added, and the gate switchable off.
- **Trial:** costs k = 1.7, 2.3, 2.9 and 3.5; two starts (nobody helping, everybody helping fully), so that arising from a
  low start is seen as well as keeping; arms: gate, shuffled gate, matched random refusal, no gate, each with crowding, and
  the camp fire as it is (no gate, no crowding) as the reference. The reading is limited to "does the gate add to this
  crowding variant?". Three seeds per arm and start, as a short trial; with so few seeds a single run can move a mean, which
  the stop rule must allow for. About the size of the camp fire's trials (well under an hour on the workstation).
- **Stop rule (to be fixed before the trial; a sketch):** measures are mean fuel and mean strictness over the second half of
  each run, averaged over seeds and both starts. Go on to a registered screen only if, at the fixed costs 2.9 and 3.5 (where
  the camp fire without a gate lost helping: fuel at most 0.07), all hold: (i) the gate arm keeps mean fuel at least 0.25 and
  mean strictness at least 0.3; (ii) the no-gate arm with crowding has mean fuel at most 0.15; (iii) the shuffled gate and the
  matched random refusal each have mean fuel at most 0.15. Otherwise stop; the line ends.
- **Chances (rough, for the user's decision; each conditional on the step before):** the trial meets its go rule ~25%
  (strictness has only a weak payoff, section 3); given that, a registered screen passes ~35%; given that, level 2 with a
  dilemma in that world ~30%; given that, a port reaches level 1 for predators in PPG ~30%. Overall about 1% for level 1 in
  PPG (0.25 x 0.35 x 0.30 x 0.30). Based on: the camp fire's own record (go rule met, screen failed narrowly), the weak
  payoff to strictness worked out above, and the gain being far below the grid model's.

## 7. Related work (from memory, not checked against the papers here)

- Theory on **social exclusion** in public goods games (for example Sasaki and Uchida, 2013) found exclusion favoured where
  excluding a free rider raises the excluder's own share of the good. That is the rivalry of section 3: in the camp fire,
  without crowding, there is none.
- Ostrom's design principles for lasting commons (1990) begin with **clearly defined boundaries**: who may use the resource.
  A camp gate is such a boundary.
- In this project: the camp fire screen (EvolvedCooperation `ecological_models/camp_fire_screen/RESULTS.md`, closing decision
  naming camps that refuse newcomers); the PPG reputation port, where helping lasted with shuffled reputations too (the
  check 8 risk); stage 33 (EvolvedCooperation `.../indirect_reciprocity/ladder/rung17e_moved_benefit/RESULTS.md`).

## Review

Codex (gpt-reserve, medium, 2026-12-24) checked the argument against `camp_fire_screen/world.py` (rules and constants).
Confirmed: the arithmetic of the avoided crowding loss (0.0029 per step at n = 10, about 1.9% of upkeep), and that the judge,
as an incumbent, gains it. Fixed after its points: that loss is named as an avoided loss, not the net payoff of a refusal;
"strictness would drift" replaced by "no direct payoff; drift a risk"; crowding treated as part of the change, with the camp
fire as it is added as a reference and the reading limited to what the gate adds; a matched random-refusal control added
next to the shuffled gate; the stop rule made specific (fixed costs, measures and averaging); a start from nobody helping
added; the chances labelled conditional, with a separate step for the port (overall about 1%, earlier stated as about 3%);
the band of costs to be read together with camp size, so that emptier camps are not mistaken for helping. The related-work
section stays marked as from memory and is not used as evidence.
