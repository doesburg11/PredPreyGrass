# Time-limited births: theory screen

**Status (2026-12-12): not passed; hard stop.** A minimum interval between births raised the
value of a gift of surplus energy from about 0.9 to about 1.7 times its cost (same givers and receivers), but 3
was needed, and predators held surplus to give in only about 1% of their living steps (5% needed). Details:
[RESULTS.md](RESULTS.md) section 1.3.

Asks, without training, whether a minimum interval between a predator's births
makes a gift of surplus energy worth at least 3 times more to a hungry receiver
than it costs the giver, while still costing the giver something (a dilemma
that known mechanisms could solve). Three earlier sharing screens failed because,
with births at an energy threshold, energy is worth about as much to the giver
as to the receiver.

The screen is a payoff model of one predator's energy (value of energy in own
births within 4,000 physics steps), calibrated on plays of the trained BE-01
checkpoint of [base_environment_continuous](../base_environment_continuous/),
and checked against them before any verdict.
