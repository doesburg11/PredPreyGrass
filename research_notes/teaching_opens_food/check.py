"""The sum behind README.md: can refusing to teach known cheaters keep them out? No animals are simulated.

A life lasts 1. Everybody can learn `pieces` of knowledge, spread evenly over the first part `young` of life. A share `watch` of them
is picked up for free by watching; the rest must be taught. Every lesson costs the teacher 1 and is worth `worth` to a pupil who gets it
at birth, and less in proportion to the life that is left. Everybody is asked to teach as often as it is taught on average, evenly over life.
A cheater learns but refuses; after `chances` refusals nobody teaches it any more. It can still watch."""
from itertools import product


def value(a, b):
    """Life left, summed over lessons spread evenly between ages a and b (0 <= a <= b <= 1)."""
    return (b - a) - (b * b - a * a) / 2


def worth_needed(pieces, young, watch, chances):
    """Lowest worth of a lesson (in units of its cost) at which a rare cheater does worse than a teacher. None: impossible."""
    lessons = pieces * (1 - watch)  # taught per life; in a steady population also given per life
    caught = chances / lessons  # age at which the cheater is found out
    if caught >= young:
        return None
    lost = lessons / young * value(caught, young)  # lessons missed, weighted by the life left
    return lessons / lost  # saved cost over that


if __name__ == "__main__":
    # a limit that must hold: found out at birth and learning at birth, every lesson is lost, so worth 1 is enough
    assert abs(worth_needed(1e9, 1e-6, 0, 1e-9) - 1) < 1e-3
    print("pieces young watch | needed worth of a lesson, found out after 1 and after 3 refusals")
    for pieces, young, watch in product((1, 3, 10, 30, 100), (0.25, 1.0), (0.0, 0.5, 0.9)):
        r = [worth_needed(pieces, young, watch, c) for c in (1, 3)]
        print(f"{pieces:5d} {young:5.2f} {watch:5.1f} |", *[("impossible" if x is None else f"{x:.1f}") for x in r])
