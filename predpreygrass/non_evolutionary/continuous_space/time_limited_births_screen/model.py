"""The payoff model of RESULTS.md section 1: one predator's energy, step by
step, in world A (births at the threshold) and world B (the same, but at most
one birth per T + 1 physics steps).

The model is a Markov chain on an energy grid E_i = i * dx (i = 0..N-1, E_0 =
0 is death, E_{N-1} = 24 the cap) and a clock tau = 0..T. One physics step,
in the base environment's order (SPEC.md sections 5-6):

1. Catch: with probability lam, energy rises by g_k with probability p_k
   (offered catch energy, binned to multiples of dx); capped at 24.
2. Cost: energy falls by m. m = q * dx + r with 0 <= r < dx; the chain moves
   q grid steps down, then one more with probability r / dx (so expected
   energy falls by exactly m).
3. Starvation: index 0 (energy at or below 0) is death.
4. Birth: at or above 12 (and in B only if tau = 0): one birth, energy falls
   by 5, tau = T. Otherwise tau falls by 1 (not below 0). In A tau is counted
   the same way but never blocks a birth.

backward() gives V[tau, i], the expected number of births within the next H
steps from the start of a step; forward() gives the occupation measure of a
newborn (E = 5, tau = 0) over its first H steps, its starvation and its
births. Both use the same step, so expected births agree exactly (tested).
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import fftconvolve

CAP = 24.0
THRESHOLD = 12.0
CHILD = 5.0
NEWBORN = 5.0


@dataclass(frozen=True)
class Params:
    lam: float  # probability of at least one catch per step
    gains: np.ndarray  # offered energy of each catch step (observed values)
    m: float  # mean cost per step
    T: int  # steps a birth is blocked after a birth (world B)
    H: int = 4000  # horizon in physics steps
    dx: float = 0.05  # energy grid


def split_kernel(gains, dx):
    """Probability of moving j grid steps, each gain g split between
    floor(g / dx) and floor(g / dx) + 1 so that the expected move is g."""
    g = np.asarray(gains, dtype=float) / dx
    if len(g) == 0 or g.min() <= 0:
        raise ValueError("gains must be positive")
    lo = np.floor(g + 1e-9).astype(int)
    frac = np.clip(g - lo, 0.0, None)
    kernel = np.zeros(lo.max() + 2)
    np.add.at(kernel, lo, (1 - frac) / len(g))
    np.add.at(kernel, lo + 1, frac / len(g))
    return kernel


class Chain:
    def __init__(self, params, world):
        if world not in ("A", "B"):
            raise ValueError("world must be 'A' or 'B'")
        self.p = params
        self.world = world
        dx = params.dx
        self.N = int(round(CAP / dx)) + 1
        for value in (CAP, THRESHOLD, CHILD, NEWBORN, 2.0, 6.0, 18.0):
            if abs(value / dx - round(value / dx)) > 1e-9:
                raise ValueError(f"grid {dx} does not contain {value}")
        self.i_threshold = int(round(THRESHOLD / dx))
        self.i_child = int(round(CHILD / dx))
        self.i_newborn = int(round(NEWBORN / dx))
        # Catch kernel: each observed offered gain is split linearly between
        # the two neighbouring grid multiples (keeps its expected energy).
        self.kernel = split_kernel(params.gains, dx)  # kernel[j]: probability of j grid steps
        self.q, rem = divmod(params.m, dx)
        self.q = int(self.q)
        self.a = rem / dx  # probability of one extra step down
        self.T = int(params.T)
        self.rows = self.T + 1

    # --- one step, backward (values) ----------------------------------------

    def _gain_backward(self, S):
        """E[S at min(i + j, N-1)] over the catch outcome, for every row."""
        lam, k = self.p.lam, self.kernel
        J = len(k) - 1
        ext = np.concatenate([S, np.repeat(S[:, -1:], J, axis=1)], axis=1)
        # correlation: sum_j k[j] ext[:, i + j]
        corr = fftconvolve(ext, k[::-1][None, :], mode="valid", axes=1)
        return (1 - lam) * S + lam * corr[:, : self.N]

    def _cost_backward(self, U):
        """E[U at i - q - Bernoulli(a)], with index <= 0 meaning death (0)."""
        q, a = self.q, self.a
        out = np.zeros_like(U)
        # index i -> i - q (prob 1 - a) or i - q - 1 (prob a)
        if q < self.N:
            out[:, q:] += (1 - a) * U[:, : self.N - q]
        if q + 1 < self.N:
            out[:, q + 1 :] += a * U[:, : self.N - q - 1]
        return out

    def _after_cost(self, V_next):
        """U[tau, i]: value just after the cost step at index i with clock
        tau, including the birth check and the clock update."""
        it, ic = self.i_threshold, self.i_child
        U = np.empty((self.rows, self.N))
        older = np.empty_like(V_next)  # value with the clock one step older
        older[0] = V_next[0]
        if self.T > 0:
            older[1:] = V_next[:-1]
        U[:] = older
        birth_rows = slice(None) if self.world == "A" else slice(0, 1)
        U[birth_rows, it:] = 1.0 + V_next[self.T, it - ic : self.N - ic][None, :]
        U[:, 0] = 0.0  # starved
        return U

    def step_backward(self, V_next):
        U = self._after_cost(V_next)
        V = self._gain_backward(self._cost_backward(U))
        V[:, 0] = 0.0
        return V

    def backward(self, H=None):
        H = self.p.H if H is None else H
        if self.world == "A" and self.T > 0:
            # In A the clock never blocks a birth, so values do not depend on it.
            single = Chain(Params(self.p.lam, self.p.gains, self.p.m, 0, self.p.H, self.p.dx), "A")
            return np.repeat(single.backward(H), self.rows, axis=0)
        V = np.zeros((self.rows, self.N))
        for _ in range(H):
            V = self.step_backward(V)
        return V

    # --- one step, forward (mass) -------------------------------------------

    def _gain_forward(self, D):
        lam, k = self.p.lam, self.kernel
        moved = fftconvolve(D, k[None, :], mode="full", axes=1)
        out = (1 - lam) * D + lam * moved[:, : self.N]
        out[:, -1] += lam * moved[:, self.N :].sum(axis=1)  # capped
        return out

    def _cost_forward(self, D):
        q, a = self.q, self.a
        out = np.zeros_like(D)
        if q < self.N:
            out[:, : self.N - q] += (1 - a) * D[:, q:]
        if q + 1 < self.N:
            out[:, : self.N - q - 1] += a * D[:, q + 1 :]
        # mass moved below index 0 dies
        dead = D.sum() - out.sum() + out[:, 0].sum()
        out[:, 0] = 0.0
        return out, dead

    def step_forward(self, D):
        """Returns (mass at the start of the next step, starved, births)."""
        it, ic = self.i_threshold, self.i_child
        D, dead = self._cost_forward(self._gain_forward(D))
        births = 0.0
        new = np.zeros_like(D)
        if self.world == "A":
            can = np.ones(self.rows, dtype=bool)
        else:
            can = np.zeros(self.rows, dtype=bool)
            can[0] = True
        birthing = D[can, it:]
        births = birthing.sum()
        staying = D.copy()
        staying[can, it:] = 0.0
        if self.T == 0:
            new[0] = staying[0]
        else:
            new[0] = staying[0] + staying[1]
            new[1:-1] = staying[2:]
            new[-1] = 0.0
        new[self.T, it - ic : self.N - ic] += birthing.sum(axis=0)
        return new, dead, births

    def forward(self, H=None):
        """Occupation measure (expected steps spent at the start of a step in
        each state, over a newborn's first H steps), total starvation and
        expected births."""
        H = self.p.H if H is None else H
        D = np.zeros((self.rows, self.N))
        D[0, self.i_newborn] = 1.0
        occupation = np.zeros_like(D)
        starved = births = 0.0
        for _ in range(H):
            occupation += D
            D, dead, born = self.step_forward(D)
            starved += dead
            births += born
        return occupation, starved, births

    # --- helpers ---------------------------------------------------------------

    def energies(self):
        return np.arange(self.N) * self.p.dx

    def index(self, energy):
        return int(round(energy / self.p.dx))
