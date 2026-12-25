# Does refusing pay the refuser? A recheck of earlier screens against stage 37 (2026-12-25)

**Status: a reading of code and results, no runs, no new code.** Asked for by the user on 2026-12-25 ("do the refusal saving
recheck note"). Follows [`../large_gain_aimed_help/README.md`](../large_gain_aimed_help/README.md), section 2, which read three
screens from their summaries; this note reads eleven from their code. Building anything needs the user's approval; new
cooperation lines are on hold (PredPreyGrass `CLAUDE.md` section 6).

**Question.** In stage 37 (EvolvedCooperation rung 17i, 2026-12-25) a registered test supported, in the indirect-reciprocity
grid model, that established helping lasts because refusing someone in bad standing saves the refuser the cost of helping:
removing the saving made helping collapse in 96 of 100 runs; taking about as much energy without removing it did not (100 of
100 lasted). In every other screen where a protection could wear away, it did. Did refusing (or leaving, withholding,
excluding, punishing) pay the one who did it in those screens?

**Short answer.**
- **Where the protection wore away, the protective act did not pay its actor in the way it does in the grid model:** it
  saved nothing (leaving a partner after the first round, turning a freeloader from a fire), cost search time (partner
  choice, fair splitting), cost the actor directly (punishment), or saved the cost but was answered as if it were cheating
  (memory of the partner's last act).
- **The grid model has four features together, read from its rules:** (1) refusing saves the refuser the whole cost of
  helping; (2) it costs no search or lost turn; (3) a justified refusal does not hurt the refuser's own standing (observers who
  see the receiver as bad still see the refuser as good); (4) refusals come often (10 acts per individual per state), and
  cheaters keep arriving. Stage 37 tested only (1). (Rung 18a reuses the same rules.)
- **The memory-of-last-act screen is the informative case:** refusing to work for an idler did save the cost there, and still
  strictness fell (forgiveness rose, work kept in 0 of 16,560 runs). There, the partner responds to the effort it saw, not the
  reason for it, and failed work starts such echoes, so a lenient partner loses less. Keeping (1) did not prevent the failure;
  this is consistent with feature (3) also mattering (the screen's own reading was similar, untested).
- **The four features are not enough on their own:** two PPG-side screens had (1) to (3) but the act was rare (sharing after a
  corpse bite: 0.02 decisions per carnivore-step; rescue gifts: givers rarely asked), and both failed for other reasons (no
  contrast with shuffled standing; standing that could not recover).
- **This is a pattern across screens that differ in many other ways, not a tested cause.** It turns stage 37's result into a
  list of what a next design should be checked for (section 4).

## 1. The reference: what refusing does in the grid model

Code: EvolvedCooperation `ecological_models/nowak_mechanisms/indirect_reciprocity/ladder/rung17i_refusal_matched_drain/model.py`.

- A donor is paired with a neighbour every turn (`play_sp`, about line 1890); a refusal loses no turn.
- If it consults and sees the receiver in bad standing, its chance to help becomes Bg (lines 1914-1919); if it does not help,
  nothing is taken from it: the cost c / k is charged only if it helped (lines 1950-1957).
- Observers judge by standing: apart from assessment errors (a flip of the judgement), a donor that does not help is seen as
  bad only by an observer who saw the receiver as good (`check_standing_genes`, lines 2220-2222). An observer who sees the
  receiver as bad does not mark the refuser bad.
- Unconditional defectors and half-helpers arrive every 200 states, and G and Bg mutate.

## 2. The screens, read from their code

Readings of the code by two delegated passes, with file and line references, spot-checked for the reference model, the
memory screen and the rotting-meat screen. "Saves" and "costs" are relative to cooperating with the same cheater.

| Screen (repo) | Protective act | (1) Saves the actor the cost | (2) No search or lost turn | (3) Justified act not held against the actor | (4) Acts often | Outcome for the protection |
|---|---|---|---|---|---|---|
| IR grid model, stages 29-37 (EvolvedCooperation IR ladder) | refuse someone in bad standing | yes, c per refusal | yes | yes (standing rule) | yes, 10 acts per state | held (level 1 with a dilemma); removing (1) made it collapse (stage 37) |
| Living prey, rung 18a (same ladder) | as the grid model (same `play_sp`) | yes | yes | yes | yes | discriminators 99.9-100% in test runs; screen stopped: shuffled control mixed |
| PPG reputation sharing (PPG `predpreygrass/evolutionary/discrete_space/eco_evolutionary_ir_sharing`) | refuse a carnivore in bad standing after a bite | yes, c = 0.5-1 energy | yes | yes | **no**: 0.02 decisions per carnivore-step | defectors lost about as fast with shuffled standing (kin or space, not reputation) |
| Rescue gifts to those in good standing (PPG `predpreygrass/evolutionary/continuous_space/rescue_gift_simulation`, second check) | withhold a gift from an asker in bad standing | yes, 4 energy | yes | yes (standing changes only for acts to those seen as good) | **no**: givers rarely asked (0.2% of requests refused under personal standing) | giving lasted in 0 of 40 runs; with family standing, standing could not recover |
| Rotting meat (EvolvedCooperation `ecological_models/rotting_meat_exchange`) | withhold a gift (giving is gated by the carried surplus and by a limit on unreturned gifts) | **small**: 2 units of rotting surplus | yes (no leaving) | **partly no**: a withheld gift does not change the partner's count, which stays high, so a conditional partner may stop giving too (judgement) | **no**: 2.5-3.6 gifts per life (25-43 with longer lives) | limits loosened, never-givers 14-95%; longer lives: giving held on average, about a third cheaters |
| Memory of the last act (EvolvedCooperation `ecological_models/joint_harvest_reciprocity`) | idle after the partner idled | yes, about 0.10 net per round against an idler | yes (no leaving) | **no**: the partner's response uses the effort it saw, not the reason for it (`screen.py` lines 93-95) | yes, every round | forgiveness rose, demand fell; work kept in 0 of 16,560 runs; 63% when both frozen |
| Leaving a slacker (EvolvedCooperation `ecological_models/joint_harvest_partner_choice`) | leave after the first round | **no**: effort is spent every round whatever the partner does | **no**: the leaver can stay single while it searches (expected wait 0-9 rounds by the code's find chance) | n/a | yes | demand fell (0.42-0.60 of the best where work failed); 0 of 1,296 robust |
| Fair splitting (EvolvedCooperation `ecological_models/partner_choice_fairness`) | leave or refuse a stingy partner | **no**: the stingy offer is already paid, and still beats being alone | **no**: about T rounds alone | n/a | yes | thresholds ended at about 0.04-0.06; KILL twice |
| Camp fire gate (EvolvedCooperation `ecological_models/camp_fire_gate`) | turn away or expel a freeloader | **no, not privately**: warmth is shared; with crowding the small saving (about 2% of upkeep) goes to every camp-mate | yes | yes | yes | strictness rose only where fuel was cheap; STOP |
| Punishment (EvolvedCooperation `ecological_models/altruistic_punishment`) | fine a defecting group-mate | **no**: the punisher pays 0.2/n per defector | yes | yes | yes | defectors near 0.2 through conflict between groups; level 2 not met |
| Food calls (EvolvedCooperation `ecological_models/food_calls`) | none | - | - | - | - | callers settled near 6%; never-callers spread when all called |

Numbers are from each module's RESULTS.md; the feature columns are readings of the code (judgements where marked "partly").
Rung 18b (surplus gifts, theory only) shows the opposite edge: help given from food above a cap costs the giver nothing, so
refusing saves nothing either, and there is no dilemma.

## 3. What the comparison suggests (and does not)

- **Every screen where the protection wore away lacks at least one of features (1) to (3)**, except the two PPG-side
  screens, which lack (4). Only the grid model and rung 18a (the same rules) have all four; in the grid model the protection
  held, in rung 18a's screen discriminators held but the shuffled control was mixed.
- **The memory screen does not show that (1) is sufficient.** Keeping the saving there came with being answered as a cheater,
  and with errors that start such echoes; a forgiving partner lost less. One screen amid many other differences. This fits a known contrast in the theory of indirect
  reciprocity (cited from memory, not re-checked: Leimar & Hammerstein 2001; Panchanathan & Boyd 2003): norms that count every
  refusal as bad ("image scoring") are unstable, while norms that excuse justified refusals ("standing") can be stable.
- **Features (1) to (4) are not shown to be sufficient:** the two PPG-side screens had (1) to (3) and still failed, for
  reasons of their own (too few decisions to build reputations; standing that could not recover).
- **Not a tested cause.** The screens differ in their act, ecology, population structure and tests; only (1) has been tested
  by an intervention (stage 37), and only in the grid model. A pattern of four features over eleven screens can be fitted after
  the fact; it is offered as a list to check, not as an explanation that has been shown.

## 4. What a next design would be checked for (proposal for the design search, not an instruction)

A design with a protection by refusal (any form of choice, exclusion or conditional help) would be checked, on paper and in
its first screen, for:

1. **Refusing saves the refuser the full cost of the act it withholds**, measured in the design's own currency (energy,
   births), and the saving is not small next to its upkeep.
2. **Refusing costs no search, lost turn or lost share** (the refuser meets the next partner at once, or keeps its share).
3. **A justified refusal is not held against the refuser**, by third parties or by the partner (a standing-like rule, or no
   retaliation), and errors do not start long echoes.
4. **Refusals come many times per life**, and cheaters keep appearing, so the saving keeps applying.

A fifth point, added on 2026-12-25 after the chase design's two grid steps. It is a reading from one pilot, not a tested
result:

5. **The cost of helping shows up in births**, the currency selection acts on, both when helping is rare and when it is
   common. In the grid model births are paid in lumps of 4 from the store and are also capped by free cells. A small cost
   then matters only when it pushes the store below a multiple of 4, or when space does not cap births first. Depending on
   the store and on crowding, the same act can cost a whole birth or nothing.
   - In rung 19b (the chase on the grid's food on cells), helping rose to about half or more of full helping with standing
     shuffled too, in the few runs that survived. One possible reason is that its cost seldom cost a birth there; this was
     not measured.
   - In rung 19a the opposite happened: helping was held near zero. The diagnostic traced that to how food reached
     individuals (prey met by random living individuals anywhere on the grid, little food stored on empty cells), not to
     the help rule.
   - A design's first screen would therefore count, for helpers and for non-helpers, how often an act's cost changed the
     number of births. That check comes before any evolving run.
   - Records: EvolvedCooperation `ecological_models/nowak_mechanisms/indirect_reciprocity/ladder/rung19a_chase_help/RESULTS.md`
     and `.../rung19b_chase_located_food/RESULTS.md`.

These overlap PredPreyGrass entry checks 4 (the protection acts many times per life) and 5 (strict cooperators do at least as
well as lenient ones), and make check 5 concrete. The user added points 1-3 (with 4 already covered by entry check 4) as entry check 9
and point 5 as entry check 10 on 2026-12-25 (PredPreyGrass `CLAUDE.md`, section 3).

A paper design built to these four points (help with a neighbour's chase of passing prey):
[`../design_with_paying_refusal/README.md`](../design_with_paying_refusal/README.md).

PredPreyGrass's own base rules read against all ten entry checks (2026-12-25):
[`../base_rules_vs_entry_checks/README.md`](../base_rules_vs_entry_checks/README.md).

## 5. Chances (judgement)

- That a design meeting these four on paper also has the large gain and the value of about three times its cost (the other
  two parts of the evidence page's hypothesis, "What a Design Would Need"): about 15%, as in the large-gain note; this recheck
  narrows the search, it does not make a design more likely to exist.
- Level 1 in PredPreyGrass (cooperation starting rare arises and lasts while defectors keep arising) from this note alone:
  about 2% (judgement), through a better-aimed design search.

## 6. Sources

Code and results files named in section 2; EvolvedCooperation
`ecological_models/nowak_mechanisms/indirect_reciprocity/ladder/rung17i_refusal_matched_drain/RESULTS.md` (stage 37); the
large-gain note's section 2. The literature in section 3 is cited from memory.

## Review

Codex (gpt-reserve, medium, 2026-12-25), of this note and the sentence on the evidence page, with spot checks of four
claims against the code: hedging adequate; the cost-only-if-helped and effort-paid-every-round claims supported. Fixed:
the standing claim now names assessment errors; the memory screen's response is described as using the effort seen, not
its reason; the rotting-meat gate and the partner-choice wait are stated precisely; "(1) alone was not enough" and
"(3) needed" softened to "does not show (1) is sufficient" and "consistent with (3) also mattering"; the site sentence no
longer says the grid model "alone" has the four features (rung 18a shares its rules).
