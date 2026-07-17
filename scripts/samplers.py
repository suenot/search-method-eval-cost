"""Lightweight hyperparameter samplers in pure numpy, with an explicit,
parameterized per-suggestion timing cost (the "ask/tell tax").

Three samplers spanning the throughput <-> sample-efficiency axis of the blog:

  * UniformRandom   -- dumb, high-throughput. Near-zero ask/tell cost.
  * ScrambledSobol  -- dumb, high-throughput, low-discrepancy (better space
                       coverage than uniform). Near-zero ask/tell cost.
  * SequentialModel -- smart, model-based. Fits a local surrogate over the
                       observed trials and proposes the next point by
                       exploiting the best basin (with jitter). Pays a real
                       per-suggestion "ask/tell tax" -- a fixed modeled cost
                       in SECONDS per suggestion, standing in for the Python
                       KDE/covariance bookkeeping TPE/CMA-ES/ASHA run in-loop.

TIMING IS MODELED, NOT MEASURED. Every sampler declares:
  * ask_tell_tax_s   -- seconds of sampler overhead charged per suggestion.
This lets us compute, deterministically, how many evaluations a fixed
wall-clock budget affords each method at a given per-eval cost:

    n_evals = floor( wall_clock_budget_s / (ask_tell_tax_s + eval_cost_s) )

No real clock is read in the experiment; wall-clock is a bookkeeping quantity
built from these two modeled components, so results are seed-stable.

Each sampler exposes:
  * ask()          -> np.ndarray shape (DIM,), the next point to evaluate
  * tell(x, y)     -> None, report the observed value y at x
  * ask_tell_tax_s -> float, modeled per-suggestion overhead in seconds
"""
import numpy as np

from objective import DIM, LOWER, UPPER, clip_to_bounds

_U64 = np.uint64


# --------------------------------------------------------------------------- #
# dumb, high-throughput samplers
# --------------------------------------------------------------------------- #
class UniformRandom:
    """Independent uniform draws over the box. The Bergstra-Bengio baseline."""

    name = "random"

    def __init__(self, seed=0, ask_tell_tax_s=2e-6):
        self.rng = np.random.default_rng(seed)
        self.ask_tell_tax_s = float(ask_tell_tax_s)

    def ask(self):
        u = self.rng.random(DIM)
        return LOWER + u * (UPPER - LOWER)

    def ask_batch(self, n):
        """Vectorized draw of n points (shape (n, DIM)). Dumb samplers have no
        tell-dependence, so their whole budget can be emitted at once -- this is
        exactly the cheap-regime throughput advantage, realized in numpy."""
        u = self.rng.random((n, DIM))
        return LOWER + u * (UPPER - LOWER)

    def tell(self, x, y):
        pass


def _sobol_direction_numbers():
    """Direction numbers for the first two Sobol dimensions.
    dim 0 uses the van der Corput / Sobol base with polynomial "1" (all ones);
    dim 1 uses primitive polynomial x+1 with initial direction ints [1,3].
    Enough for a proper 2-D low-discrepancy sequence in pure numpy."""
    bits = 30
    V = np.zeros((DIM, bits), dtype=np.uint64)
    # dimension 0: v_i = 1 << (bits-1-i)  (classic Sobol first dimension)
    for i in range(bits):
        V[0, i] = np.uint64(1) << np.uint64(bits - 1 - i)
    # dimension 1: primitive polynomial degree 1 (x + 1), m_i = 1 then recurrence
    m = np.zeros(bits, dtype=np.uint64)
    m[0] = 1
    m[1] = 3
    for i in range(2, bits):
        # recurrence for polynomial x+1 (a1 = 1): m_i = 2*m_{i-1} XOR m_{i-1}
        # general Sobol: m_i = 2^1 m_{i-1} XOR ... XOR 2^s m_{i-s} XOR m_{i-s}
        prev = m[i - 1]
        term = (np.uint64(2) * prev) ^ prev
        m[i] = term
    for i in range(bits):
        V[1, i] = m[i] << np.uint64(bits - 1 - i)
    return V, bits


class ScrambledSobol:
    """Scrambled Sobol (QMC) sequence over the box. Low-discrepancy coverage of
    the space at near-zero per-point cost: the cheap-regime champion.

    Scrambling is a per-dimension XOR (a deterministic, seed-derived digital
    shift) -- a lightweight but genuine scramble that decorrelates the raw
    sequence and makes runs seed-dependent without a per-point model cost."""

    name = "sobol"

    def __init__(self, seed=0, ask_tell_tax_s=3e-6):
        self.V, self.bits = _sobol_direction_numbers()
        self.ask_tell_tax_s = float(ask_tell_tax_s)
        self._index = 1  # skip the degenerate 0th point
        rng = np.random.default_rng(seed)
        # digital shift scramble: one random integer mask per dimension
        maxint = (1 << self.bits) - 1
        self._scramble = rng.integers(0, maxint + 1, size=DIM, dtype=np.uint64)

    def ask(self):
        # single point via the same closed-form Gray-code path as ask_batch,
        # so scalar and batch streams are identical by construction
        return self.ask_batch(1)[0]

    def ask_batch(self, n):
        """Vectorized draw of the next n Sobol points (shape (n, DIM)).

        Uses the closed-form Gray-code identity: the Sobol integer at sequence
        index i is XOR of the direction numbers V[:, b] over the set bits b of
        gray(i) = i ^ (i>>1). Computed for the whole block at once -- the QMC
        analogue of the dumb sampler flooding the space at near-zero cost."""
        idx = np.arange(self._index, self._index + n, dtype=np.uint64)
        self._index += n
        gray = idx ^ (idx >> _U64(1))
        # dimension by dimension (DIM small): accumulate set-bit direction nums
        pts = np.empty((n, DIM), dtype=np.float64)
        for d in range(DIM):
            accd = np.zeros(n, dtype=np.uint64)
            Vd = self.V[d]
            for b in range(self.bits):
                mask = ((gray >> _U64(b)) & _U64(1)).astype(bool)
                accd[mask] ^= Vd[b]
            scrambled = accd ^ self._scramble[d]
            pts[:, d] = scrambled.astype(np.float64) / float(1 << self.bits)
        return LOWER + pts * (UPPER - LOWER)

    def tell(self, x, y):
        pass


# --------------------------------------------------------------------------- #
# smart, model-based sequential sampler (pays the ask/tell tax)
# --------------------------------------------------------------------------- #
class SequentialModel:
    """A simple model-based / sequential sampler with a deliberate, explicit
    per-suggestion ask/tell tax.

    Behaviour (the "smart" part -- genuinely sample-efficient):
      * Warm-up: emit `n_warmup` Sobol-seeded points for coverage (like the
        blog's sobol->cmaes hybrid seeding a basin).
      * Exploit: once warmed up, model the observed trials by locating the best
        point so far and sampling a new candidate from a Gaussian centered on
        it, with a step size that shrinks as more trials arrive (CMA-ES-like
        contraction toward the incumbent basin). A fraction of proposals are
        wide "explore" jitters to escape deceptive local optima.

    Cost (the "tax" -- genuinely expensive per suggestion):
      * ask_tell_tax_s seconds are charged for every suggestion, standing in
        for the KDE / covariance / pruner bookkeeping that TPE / CMA-ES / ASHA
        run in Python in the loop. This is what throttles it in the cheap
        regime and is a rounding error in the expensive regime.
    """

    name = "sequential"

    def __init__(self, seed=0, ask_tell_tax_s=6e-3, n_warmup=12,
                 explore_frac=0.2):
        self.rng = np.random.default_rng(seed)
        self.ask_tell_tax_s = float(ask_tell_tax_s)
        self.n_warmup = int(n_warmup)
        self.explore_frac = float(explore_frac)
        self._sobol = ScrambledSobol(seed=seed + 1)
        self._X = []
        self._Y = []
        self._best_x = None
        self._best_y = -np.inf

    def ask(self):
        n = len(self._Y)
        if n < self.n_warmup or self._best_x is None:
            # warm-up: low-discrepancy coverage
            return self._sobol.ask()
        # contraction: step size shrinks as the trial history grows
        # (fast early exploration, fine late refinement)
        base_sigma = 0.25
        sigma = base_sigma / (1.0 + 0.02 * n)
        if self.rng.random() < self.explore_frac:
            # wide explore jump to escape deceptive local optima
            sigma *= 4.0
        cand = self._best_x + self.rng.normal(0.0, sigma, size=DIM)
        return clip_to_bounds(cand)

    def tell(self, x, y):
        x = np.asarray(x, dtype=np.float64)
        self._X.append(x)
        self._Y.append(float(y))
        if y > self._best_y:
            self._best_y = float(y)
            self._best_x = x.copy()


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #
def make_sampler(kind, seed=0, **kwargs):
    if kind == "random":
        return UniformRandom(seed=seed, **kwargs)
    if kind == "sobol":
        return ScrambledSobol(seed=seed, **kwargs)
    if kind == "sequential":
        return SequentialModel(seed=seed, **kwargs)
    raise ValueError("unknown sampler kind: %r" % (kind,))


SAMPLER_KINDS = ("random", "sobol", "sequential")
