import numpy as np
import pytest

from predpreygrass.evolutionary.continuous_space.rescue_gift_simulation import compete as c
from predpreygrass.evolutionary.continuous_space.rescue_gift_simulation import pilot_repair as p
from predpreygrass.evolutionary.continuous_space.rescue_gift_simulation.tests.test_compete import scene


@pytest.mark.parametrize("giver,receiver,error,after", [(6, 4, 0, 2), (14, 4, 0, 10), (6, 4, 1, 6), (2, 4, 1, 2), (2, 0, 1, 6), (4, 0, 0, 0), (4, 4, 0, 4),
                                                        (0, 4, 0, 0), (1, 0, 0, 5), (5, 4, 0, 5)])
def test_any_gift_earns_good_standing(giver, receiver, error, after):
    st = scene([5.005, 20.0], [receiver, giver])
    c.run(st, 1, 1, True, False, error=error, food=0.0, restore=True)
    assert st["label"][1] == after


def test_summary():
    def rows(lasting):
        people = lambda q: [[1 - q, q, 0, 0]] * c.CHUNKS  # noqa: E731
        return [{"shuffled": s, "b": b, "alive": 5, "people": people(0.1 if b < lasting and not s else 0.9), "good_at_end": 1, "asked": 2, "made": 1}
                for s in (False, True) for b in range(p.RUNS)]

    assert p.summary(rows(14))["outcome"] == "GO ON" and p.summary(rows(13))["outcome"] == "STOP"
    assert p.summary(rows(13))["true"]["giving_lasts"] == 13 and np.isclose(p.summary(rows(0))["shuffled"]["made_per_asked"], 0.5)
