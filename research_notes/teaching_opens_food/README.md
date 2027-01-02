# Does teaching survive cheaters when knowledge opens up new food? A paper check (2027-01-02)

**Paper note with a small sum (`check.py`); no animals were simulated.** Asked for by the user on 2027-01-02, as an exception to two stops (new cooperation lines, and cultural learning).
Building anything needs a new decision.

## Conclusion: not as proposed; a changed design could be worth one cheap screen

- **The proposal was half wrong.** It said that what teaching lacked in PredPreyGrass (where it was never tested) was a gain to the group, and that knowledge which opens up new food would repair that. New food does give the group a
  gain. It does not by itself protect the teacher: whoever learns without teaching can enjoy the same food. In the closest published model the size of the benefit even drops out of the comparison between sharers and
  freeloaders (Mesoudi et al.; sharing costs nothing there, so this is a guide, not a proof for costly teaching).
- **What can protect is choosing the pupil.** In that model sharing spread among non-relatives when people shared with those known to share.
- **But lessons come early and teaching comes late.** With one big secret, or a few, a cheater has learned all it needs before anybody finds out. Under the timing assumed in our sum, no value of the lesson then keeps it
  out. With many small lessons spread over life, refusing can deter a cheater.
- **Free watching undoes it.** If nine tenths can be picked up by watching, refusing to teach is a weak threat, and mostly none.

## What others found

| Source | Model | Finding that matters here |
| --- | --- | --- |
| Mesoudi, Jimenez, Jensen & Chang, *From information free-riding to information sharing* ([preprint](https://ideas.repec.org/p/osf/socarx/a9zty.html), for *Phil. Trans. R. Soc. B*) | Innovators who share, innovators who hide, and freeloaders. Fixed number of people; whoever earns more is copied | Open sharing beats freeloading only if sharing itself brings a reward larger than the cost of innovating, **however large the knowledge's benefit is**. Against hiding, a larger benefit makes sharing *harder*. Three things supplied the reward: sharing with one's own children; choosing pupils by reputation; and competition between groups together with punishment. Sharing with children alone builds up far less knowledge |
| Kobayashi, Wakano & Ohtsuki, *A paradox of cumulative culture* ([author's copy](https://ir.soken.ac.jp/record/5406/files/KWO.pdf)) | How long to spend on improving what was learned | Culture is a public good that freeloaders use up. Learning from parents only helps in an endless population, but even a little learning from others, or a finite population, undoes most of it. Improving knowledge costs now and pays generations later, so a rare improver is usually lost first |
| Fogarty, Strimling & Laland 2011 ([PDF](https://lalandlab.wp.st-andrews.ac.uk/files/2015/08/Publication169.pdf)) | One teacher, one related pupil | Teaching does not pay where the skill is easily copied, nor where teachers seldom have it. Knowledge that builds up helps |
| Ye, Tao & Jaques 2025, *Multi-Agent Craftax* ([arXiv](https://arxiv.org/html/2508.15679v1)) | Learning agents in a rich world with tools and recipes | With an expert present agents did **no better** than alone. The authors' guess: staying close to the expert costs exploring and collecting |

**What is left open**, as far as the parts we read show. In Mesoudi et al. the number of people is fixed and nobody competes for food, so new knowledge never feeds more people. Sharing is free to the sharer;
the cost is in innovating. And it is not tested whether single cheaters, introduced again and again, do worse than neutral newcomers, which is what this project asks of "lasts".

**Advanced worlds.** The Craftax result is a warning against starting there: agents did not even learn from an expert, so a failure of teaching could not be read.

## Our sum: can refusing to teach keep cheaters out?

`check.py`: knowledge comes in separate pieces, learned evenly over the first quarter of life or over the whole of it. A share is picked up by watching, the rest is taught. Everybody teaches as often as
it is taught. A lesson is worth more the earlier it comes. A cheater learns and never teaches; after one or three refusals nobody teaches it again. The table gives the worth of a lesson at birth, in
units of its cost to the teacher, above which a rare cheater does worse.

| Pieces of knowledge | Learned during | Nothing by watching (found out after 1 / 3 refusals) | Half by watching | Nine tenths by watching |
| --- | --- | --- | --- | --- |
| 1 | any | impossible | impossible | impossible |
| 3 | youth | impossible | impossible | impossible |
| 3 | whole life | 4.5 / impossible | 18 / impossible | impossible |
| 10 | youth | 2.0 / impossible | 6.5 / impossible | impossible |
| 10 | whole life | 2.5 / 4.1 | 3.1 / 12.5 | impossible |
| 30 | youth | 1.3 / 2.0 | 1.6 / 6.5 | impossible |
| 30 | whole life | 2.1 / 2.5 | 2.3 / 3.1 | 4.5 / impossible |
| 100 | whole life | 2.0 / 2.1 | 2.1 / 2.3 | 2.5 / 4.1 |

- **"Impossible" rests on the timing.** It means that the cheater is found out only after its last lesson. The sum assumes that requests to teach come evenly over life, that the first ones come from birth on, and that
  after the last allowed refusal everybody knows at once. With few lessons, one early request could reverse the outcome.
- **Number and timing decide whether any worth is enough; worth decides whether it is reached.** In a steady population nobody can teach more often, on average, than lessons are taken. One skill gives one act per life. The
  reputation model in which helping reached level 1 (helping that starts rare spreads, and lasts while cheaters keep arising) had about 70.
- **Left out, mostly making it harder:** a newborn cannot teach yet; cheaters who teach now and then; mistakes in who is known as a cheater; young that start with a clean name. Pupils who
  become rivals for the same food can work both ways: teaching costs more, but refusing also pays more.
- **It covers one thing only:** a single cheater who never teaches, among teachers. Not repeated invasions or half-hearted cheaters, and nothing about starting from rare. A lone teacher finds nobody who refuses cheaters. It needs relatives nearby, or has to teach its own young first.

## The changed design

| | As proposed | Changed |
| --- | --- | --- |
| Knowledge | a few steps that open up food | many small pieces (30 or more), each opening a little more food, some going out of date |
| Whom to teach | random pupils as a control only | pupils chosen by whether they teach others |
| Watching for free | a risk | a dial, from none to nine tenths |
| Cheaters | learn, never teach | also half-hearted ones, and ones who teach only what everybody knows |

It is close to the reputation ladder that already reached level 1, with a lesson instead of food as the help. What would be new: the gain follows from what knowledge unlocks, not from a fixed
"worth three times its cost", and the help is not used up. How much food each piece unlocks would still be **set by us**.

| Entry check | | Why |
| --- | --- | --- |
| 1. Cheating pays | met on paper | saves the lessons |
| 2. Benefit from the ecology, rare and common | partly | follows from unlocked food, but we set how much; small while knowledge is rare |
| 3. More food, not moved food | met by design | new food |
| 4. Protection acts many times per life | only with many pieces | the sum above |
| 5. Strict at least as good as lenient | unknown | |
| 6. Evolving traits and half-hearted cheaters in the first screen | planned | |
| 7. Protection recovers | unknown | |
| 8. Control loses cooperation | unknown | shuffled reputations; relatives nearby may blur it, as before |
| 9. Refusing pays the refuser | met on paper | saves the lesson |
| 10. Cost counted in births | to do first | time not spent eating |
| 11. Spreads while rare | **the weakest point** | needs like next to like, and a rare teacher has little to teach |

## What it means

- **Do not build the design as first proposed**, and do not start in an advanced world such as Craftax.
- **The changed design is worth at most one cheap screen**, outside PredPreyGrass, with a hard stop. Rough chances: the screen passes ~20%; if so, level 1 in that model ~20%; carried over to PredPreyGrass
  ~2%, because predators there have no food that only knowledge opens.
- **What a success would add:** a sixth simple model at level 1, the first in which the help is knowledge. It would bring PredPreyGrass hardly closer.
- **Forecast against outcome.** The proposal gave ~25% that the first screen passes, for the first design. After this check that design would get below 5%.
- **Review** (Codex, gpt-6.2-sol): the sum and the table are right. Taken over: what "impossible" rests on, the two-sided effect of rivals, the limits of the comparison with Mesoudi et al., and the scope of the sum.

## How far the sources were read

Mesoudi et al.: main text of the accepted version up to the start of the discussion, not the supplement. Kobayashi et al.: abstract, introduction and part of the discussion. Fogarty et al.: model and main results. Ye et al.: most of
the main text, through a reading tool. **Not read:** models in which teaching strangers pays because pupils are worth competing for (a "biological market"); the pages were not accessible.

```bash
python research_notes/teaching_opens_food/check.py   # no packages needed; under a second
```
