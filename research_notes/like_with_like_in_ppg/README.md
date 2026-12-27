# Could PredPreyGrass keep like with like? A paper check of entry check 11 (2026-12-26)

**Status: paper only, no runs, no code.** Asked for by the user on 2026-12-26, after entry check 11 was added to
PredPreyGrass `CLAUDE.md` section 3 ("like sits next to like while helping is rare": relatedness of neighbours on the
helping trait about 0.3 or more in the IR grid, with a protection that works). **Short answer: not in the measured
continuous base world through the parent-offspring clustering it has now.** In that trained world, relatives stay near each other for about 100 physics steps after a birth,
out of a generation of about 2,500-3,100; under a simple model, reaching 0.3 within a radius of 200 would take
relatives staying together about 11-12 times longer. Placing newborns closer would change almost nothing. Of the
levers considered, only a change in how predators move or live together (home ranges, camps that offspring stay in, or copying of neighbours) could close the gap, and each is a new
line (the user's approval needed; the stop of 2026-12-14 holds) with its own problems, listed below. **Copying of neighbours (section 4b, 2026-12-27):** the
imitation test of the IR grid (rung 17b) does not directly test this; under a rough analogy, copying would need high rates to reach 0.3
(about 1.5-1.6 times the birth rate in the discrete base world, 20-30 times in the continuous one), and in one graph model (Ohtsuki et al. 2006)
payoff-biased copying adds local competition of its own. **Grid test (2026-12-27, [`../why_arising_fails/README.md`](../why_arising_fails/README.md) section 3i):** in rung 17c's world with newborns mixed, neutral copying did not bring arising back (0 of 200 at each rate; the relatedness it gave stayed at 0.05-0.22, below the analogy's forecast), while copying only a richer neighbour did in part (35 of 200) at a probe relatedness of only 0.07, against this section's expectation; with standing shuffled it gave 0 of 200, and relatedness during the runs stayed at about 0.08 while helping was rare (why_arising_fails section 3j).

## 1. What is known

From `predpreygrass/non_evolutionary/continuous_space/base_environment_continuous` RESULTS.md section 6 (replays of the
trained policies of BE-01 to BE-05, 20 episodes each) and its output files in `analysis/results/neighbour_relatedness/`:

- World 800 × 800 (torus), about 11 predators, newborns placed 32 from the parent, top speed 5 per physics step,
  episodes of 8,000 physics steps that start again from 6 unrelated predators.
- Births: 28-35 predator births per episode, so about 0.0003-0.0004 births per predator per physics step (with 11
  predators; 0.0004 is used below, the upper end). A generation is therefore about 2,500-3,100 physics steps, and an
  episode holds about 3 generations.
- Relatedness of neighbours by lineage (tags every 2,000 steps), relative to the population:

  | Radius R | 50 | 100 | 200 |
  |---|---|---|---|
  | r | 0.14-0.16 | 0.08-0.09 | 0.03-0.04 |
  | Neighbours of a predator that has any | 1.1 | 1.4 | 2.5 |

- The grid of entry check 11: about 2.6 occupied neighbours, relatedness 0.46 with newborns beside the parent;
  helping from none became established in half as many runs as there, or fewer, below about 0.3 (research note
  `why_arising_fails`, section 3g).

## 2. A simple model that fits these numbers

Count, for one predator, the related and unrelated predators within R.
- **Unrelated:** at random positions, about ρπR², with ρ = 11 / 640,000 per unit area: 0.13 within 50, 0.54 within
  100, 2.2 within 200.
- **Related:** mostly the parent-offspring pairs of recent births. Each birth gives two predators one relative each
  for as long as the pair stays within R, a time T_R. So the related count is about K = 2 β T_R, with β ≈ 0.0004 per
  step.
- r ≈ K / (K + unrelated count) when relatives are few. This is the local share of related neighbours; the measured r
  also subtracts the lineage's share of the whole population (about 0.1-0.2 here) and counts more distant kin, so the
  approximation is rough.

Solving for T_R from r = 0.146, 0.083 and 0.037 (values within the runs' ranges) gives about 29 steps within 50, 61
within 100 and 104 within 200 (with 0.035 at R = 200, about 98). T_R grows about in proportion to R: under the model,
parent and newborn draw apart at about 1.7-2 units per step, roughly a third of top speed. The model is fitted to these
three numbers, not tested against others, so it shows only that the measured relatedness is consistent with
fast-separating parent-offspring pairs and no lasting clustering; it does not establish that as the cause.

## 3. What would 0.3 take?

Keep the neighbourhood of the grid (about 2.5 neighbours, so R = 200 at this density). For r = 0.3 the related count
must be K ≈ 0.3 × 2.2 / 0.7 ≈ 0.93, so T_200 ≈ 0.93 / 0.0008 ≈ 1,160 steps, against about 104 now: relatives would have
to stay within 200 of each other for about half a generation, about 11-12 times longer (under this model).

Levers, one at a time (paper estimates under the same model):
- **Newborns placed beside the parent instead of 32 away:** saves about 32 / 1.8 ≈ 17 steps of separation, so T_200 ≈
  121 and r ≈ 0.04. Almost no change.
- **More predators in the same world** (wanted anyway, so that drift does not swamp selection in 11 predators): more
  unrelated neighbours at the same radius, so r falls; to keep 2.5 neighbours the help radius would shrink, and so
  would T_R. No gain on its own.
- **Slower separation of relatives** (slower movement, or policies that stay put): r = 0.3 needs a separation speed
  of about 0.17 units per step instead of 1.8, over half a generation. With chasing prey and searching for grass this
  seems unlikely without a rule that keeps predators near a place.
- **Home ranges or a camp that offspring stay in** (philopatry): relatedness then comes from the make-up of the camp,
  not from pairs drifting apart. In a simple island model at equilibrium (many camps of n predators, asexual, a
  fraction m of each camp replaced by newcomers from other camps per generation), relatedness within a camp relative
  to the population is roughly 1 / (1 + 2nm); 0.3 needs nm ≈ 1.2, for example camps of 10 with a share m ≈ 0.12 of
  newcomers (about one newcomer per generation). An approximation, not exact for a few finite camps. With about 11 predators in all, that is one camp: the world would need many
  more predators.
- **Copying of neighbours** (culture instead of kin): if predators copy the helping trait of those near them, like can
  sit next to like without relatives. Not tried in PredPreyGrass; in the IR grid, imitation (rung 17b) did not meet its
  test, but that test does not bear on entry check 11 (section 4b).
- **Longer episodes:** an episode holds about 3 generations and starts from unrelated predators. Clustering by descent
  builds up over generations, so any of the levers above also needs runs that do not restart, or start from clustered
  lineages.

## 4. Problems with each route

- **Entry check 8** asks that the control lose cooperation also when newborns start next to their parent. Any design
  that keeps relatives together must show that its protection, not the clustering alone, keeps helping; in the grid
  this held (with standing shuffled, no run had a first rise).
- **Human foragers:** Hill et al. (2011, Science 331: 1286-1289; 32 foraging societies, census data; checked
  2026-12-27 from the abstract only) report that most individuals in residential groups are unrelated in most of the
  societies examined. Dyble et al. (2015, Science), recalled as pointing the same way, is not checked here. A PredPreyGrass
  design that reached 0.3 by kin camps would then fit humans poorly. If like next to like matters for humans, copying
  of neighbours (cultural clustering) may be the closer analogue; that would need a design of its own.
- **One model:** the bar of 0.3 comes from one grid world with help worth 3 times its cost by assumption; it is not a
  general threshold, and whether PredPreyGrass would need it at all is not shown.

## 4b. Copying of neighbours: a paper check (2026-12-27)

Asked for by the user on 2026-12-27 (no runs, no code). Question: can copying the helping trait of neighbours, instead
of descent, give relatedness of neighbours on that trait of about 0.3 (entry check 11), and what does the earlier
imitation test say about it?

**What rung 17b tested, and why it does not bear on entry check 11.** EvolvedCooperation
`ecological_models/nowak_mechanisms/indirect_reciprocity/ladder/rung17b_imitation` (RESULTS.md, 2026-12-02): at
probability 0.2 per individual-step, an individual compared itself with a random occupied Moore neighbour and, if that
neighbour carried more energy, copied its heritable help genes with probability min(1, d / 4). Takeover from a 2%
discriminator start: 71/100 with imitation, 73/100 without (McNemar p = 0.70); shuffled 0/100. Four differences from
what entry check 11 asks:
- The start was 2% discriminators (about 30-40 in a population of about 1,600-2,000), not helping from none.
- Newborns were already placed next to their parent ("random placement" in rung 17a2 is the order of placement, not a
  random cell), so like already sat next to like by descent; copying was added on top.
- Copying was rare compared with births: 0.047 copies per individual-step. The background death rate is 0.1 per
  state, so lives last about 10 states or less, and with a roughly steady population births about equal deaths, about
  0.1 or more per individual-step. If so, copies were under half the identity-making events, and births were already
  local.
- Relatedness of neighbours was not measured.
So rung 17b shows that energy-biased copying at that rate did not detectably speed spread from 2% in a world already
clustered by descent. It does not directly test entry check 11, and neither supports nor rules out copying as a route
to like next to like.

**How much copying would be needed (a heuristic analogy, not an estimate from a model of copying).** A copy makes two current neighbours alike, as a
birth beside the parent does. The cell-swap sets of `research_notes/why_arising_fails` (sections 3f-3g) give, in rung
17c's grid at about 2.6 neighbours, relatedness 0.46 with all newborns beside the parent, 0.35 with 5% moved away, 0.27
with 10% and 0.14 with 25%. Treat s as the share of identity-making events that are not local; by linear
interpolation r = 0.3 at s ≈ 0.08. If newborns land anywhere (s = 1 for births) and copies of neighbours come at a rate
c per individual against births at rate β, then s ≈ β / (β + c), so r ≈ 0.3 needs c ≈ 11 β. This treats a copy as
equivalent to a local birth and a moved newborn as a scattered birth, which is untested; take the results as orders of
magnitude:
- **IR grid with newborns scattered:** c ≈ 1.1 or more copies per individual per state, more than one per state in
  lives of about 10 states: the trait would change far more often than once per life.
- **Discrete base world** (25 × 25, RESULTS.md section 1: 0.16-0.19 within 4 cells, about 2.6 neighbours, births
  0.008 per predator-step): read on the same curve, 0.175 corresponds to a share s₀ ≈ 0.2 of non-local events, i.e.
  births that are about 80% local in this sense (extrapolated, and only if the world's own separation of relatives
  acts like the grid's moved newborns, not shown). Adding local copies at rate c gives s ≈ s₀ β / (β + c); s ≈ 0.08
  then needs c / β ≈ 0.2 / 0.081 − 1 ≈ 1.5-1.6, about 0.012-0.013 copies per predator-step (one per about 80 steps,
  about 1.5-1.6 per generation of 125 steps).
- **Continuous base world:** with the model of section 2, a copy creates a like pair at once; if copier and model are
  on average about half of R = 200 apart, the pair stays within 200 for perhaps about 50 steps (assumed, about half of
  the 104 for a birth). Each copy, like each birth, gives two predators one like neighbour each, so copies add
  2 c T to K and births keep their 2 β × 104. K ≈ 0.93 then needs c ≈ 0.0085-0.009 copies per predator-step, about
  20-30 times the birth rate, or about one copy every 110-120 steps (about 20-30 per generation).

**What theory says about copying as the route (checked against abstracts or supplements, 2026-12-27).**
- **Copying creates local competition too.** In Ohtsuki et al. (2006, Nature 441: 502-505), in their approximation
  for graphs with k neighbours under weak selection, cooperation is favoured when b / c > k with death-birth updating
  and when b / c > k + 2 with imitation updating (supplement). In that model, payoff-biased copying of neighbours is
  not a free source of assortment: imitation creates local competition for being copied, and the higher threshold
  reflects it, as relatives competing for space does with births.
- **Copying driven by success that is not reproduction can weaken selection for helping.** Lehmann, Feldman and
  Foster (2008, American Naturalist 172: 12-24) found in their models that when cultural variants spread by imitation
  driven by non-reproductive success, a copied variant is not removed from its source group, which intensifies
  competition within the group and can reduce, or under some assumptions reverse (favouring harm), selection for
  helping. Later authors (Richerson, Boyd and Henrich, as summarised in a search result; source not read here)
  attributed the result partly to assumptions about mixing and cultural adaptation.
- **In the IR grid, copying by energy would be expected to work against rare helpers** (a model-based expectation,
  not measured in rung 17b): if helpers pay a cost before standing protects them, they carry less energy while help is
  rare and are copied less. Rung 17b's rule copied the richer neighbour, so it would add selection against the helping
  trait in the phase where entry check 11 says like next to like is needed. Neutral (unbiased) copying would avoid that
  bias but adds drift; conformist copying usually suppresses rare traits, helping included.

**Human evidence (correlational; local clustering in one study, population differentiation in the other).** Apicella et al. (2012, Nature 481: 497-501; Hadza,
205 adults): cooperators clustered, cooperation varied more between camps than within them, and social distance was
reported to explain the assortment about as well as genetic relatedness and physical proximity. Bell, Richerson and McElreath (2009,
PNAS 106: 17671-17674): cultural F_ST between neighbouring countries averaged about 0.08, an order of magnitude above
the genetic F_ST (about 0.005). Neither measures relatedness of neighbours on a helping trait at the scale of entry
check 11 (F_ST 0.08 between countries is not comparable with r 0.3 among about 2.6 neighbours), and neither shows that
clustering came before helping.

**Answer.**
- Rung 17b does not test this route: copying was rare relative to births and came on top of clustering by descent, and
  the test started from 2%, not none.
- Under the analogy above, relatedness 0.3 by copying would require roughly: about 11 times the birth rate where
  newborns land anywhere (more than one copy per state in the grid), about 1.5-1.6 times in the discrete base world
  (one per about 80 steps), about 20-30 times in the continuous one. A factor of 2 either way would not surprise.
- In Ohtsuki et al.'s model, cooperation under imitation updating on a graph with k neighbours is favoured when
  b / c > k + 2 (against k with death-birth updating), and copying by energy would be expected to work against helpers
  while they are rare. So copying, the route closest to the human evidence, would in those models likely need a more
  favourable benefit-to-cost ratio or additional protection; whether that holds in PredPreyGrass is not shown.
- Any test (for example, in rung 17c's grid with newborns moved anywhere, plus neutral copying of a neighbour at rates
  around 1 per state) is a new probe and needs the user's approval; the why_arising_fails probe is closed.
- **Tested in the grid afterwards (2026-12-27, why_arising_fails section 3i):** the analogy predicted the pattern poorly
  (neutral copying at 0.95 per individual-state, a little below the 1.1 it asked for, gave relatedness 0.05, and no
  arising), and the
  expectation that copying by energy works against rare helpers did not hold either (35 of 200 established, weak
  helping favoured in the probe). The second finding was not predicted (at most 5 at ~85%).

## 5. What this does not show

No PredPreyGrass world was run for this note. The discrete base world (`predpreygrass/non_evolutionary/discrete_space/
base_environment_discrete`, a 25 × 25 grid, 1,000 steps) was measured afterwards (2026-12-27, its RESULTS.md section 1,
six trained runs): 0.24-0.28 among the 8 Moore neighbours (about 1.2) and 0.16-0.19 within 4 cells (about 2.6
neighbours), against 0.03-0.04 at a similar count in the continuous world. Newborns start next to the parent,
predators move at most one cell per step and generations last about 125 steps there, which is consistent with the
levers of section 3; the discrete world is close to, but below, the bar of about 0.3, without any change.
The model in section 2 is fitted to three measured values of one world and uses rough numbers (11 predators, births
counted per episode).

## 6. Chances (estimate tracking)

- **Proposal (2026-12-26):** a clear paper answer ~70%; level 3 from it ~3% (level 3: cooperation rises from a rare
  start, clearly above a control).
- **Outcome:** a clear answer for the continuous base world: not reachable by the simple parameter changes considered
  here; under the model, only a structural change in how long relatives stay together, or in how predators live
  together, could reach the bar. Not shown for other worlds, nor that PredPreyGrass needs the bar at all. Level 3 from it ~3%, unchanged; PredPreyGrass level 1 (cooperation
  starting rare arises and lasts while defectors keep arising) ~0.7%, unchanged.
- **Copying of neighbours (section 4b), proposal (2026-12-27):** a clear paper answer ~60%; PredPreyGrass level 1
  from it ~0.7%. **Outcome:** a partly clear theoretical answer, against the forecast of a clear one: rung 17b does not
  directly test the question; under a rough analogy copying would need high rates to reach 0.3, and in Ohtsuki et al.'s
  model payoff-biased copying adds local competition. Forecasts kept, not updated quantitatively: PredPreyGrass level 1
  ~0.7% and level 3 ~3% (no PredPreyGrass world was run, and the copying rate needed in the discrete world, about 1.5
  times the birth rate, is within reach of a design, so the note neither opens nor closes the route).
- **Grid test of copying (why_arising_fails section 3i):** outcome in that note. Payoff-biased copying brought arising back in part
  there at low probe relatedness; level forecasts unchanged (PredPreyGrass level 1 ~0.7%, level 3 ~3%) until the route is
  checked without standing and in a PredPreyGrass world.

## Review

- **Codex, wording and arithmetic review** (gpt-reserve, medium, 2026-12-26; `codex_review.txt`). Arithmetic confirmed
  in form. Taken: the island-model m is now defined as the fraction replaced per generation (as a count the example
  would give 0.05, not 0.3); the birth rate is a range with 0.0004 as its upper end, and the generation 2,500-3,100
  steps; the r values used are named and the ratio given as 11-12; the model's fit is "consistent with", not a cause;
  the short answer and outcome are narrowed to the measured continuous world and the levers considered.
- **Codex, wording and arithmetic review of section 4b** (gpt-reserve, medium, 2026-12-27; `codex_review_copying.txt`),
  plus one targeted re-review (all findings resolved, no new error). Taken: the discrete-world step written out
  (s = s₀ β / (β + c), c / β ≈ 1.5-1.6); the 2cT term for copies stated; the birth rate of rung 17b's world made
  conditional on a steady population; "does not bear on" became "does not directly test"; Ohtsuki et al. and Lehmann
  et al. stated as results of their models; the energy bias marked as an expectation, not measured; the forecasts
  labelled as kept, with the reason. Not taken: its point on "11-12 times" (section 3 already states that it uses the
  upper birth rate) and on Hill 2011 (cited in section 4, outside the excerpt it read).
