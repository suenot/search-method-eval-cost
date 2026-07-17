"""Synthetic noisy multimodal objective over a 2-D parameter space.

The reproducible stand-in for a trading backtest. It is a deterministic,
seeded, closed-form function -- no market data -- so the entire crossover
experiment is a pure-numpy computation whose numbers are stable across runs
and machines.

Design goals, matched to the blog's thesis:

  * MULTIMODAL: several local optima so that a dumb sampler cannot trivially
    stumble onto the global best, and a smart sequential sampler's basin
    localization actually buys something. We use a sum of a smooth global
    "bowl" (pulling toward the true optimum) plus a lattice of Gaussian bumps
    that create deceptive local optima.

  * KNOWN OPTIMUM: the global maximum sits at a fixed, known point x_star in
    the unit square, with a known optimal value f_star. Regret is then
    f_star - best_found, an honest, well-defined quantity.

  * NOISY: each *evaluation* is corrupted by additive observation noise, the
    way a single walk-forward backtest is a noisy estimate of a strategy's
    true edge. The noise is deterministic in the query point (hashed to a
    seed) so re-evaluating the same point gives the same number -- the
    experiment stays seed-stable -- while nearby points differ, so a sampler
    cannot denoise for free.

The parameter space is the unit square [0, 1]^2. `true_value(x)` is the
noise-free objective (used only to define regret and the optimum);
`evaluate(x)` is what a sampler actually observes.

Higher is better (we maximize), matching "higher TEST is better" in the blog.
"""
import numpy as np

# --------------------------------------------------------------------------- #
# problem definition (all fixed / known)
# --------------------------------------------------------------------------- #
DIM = 2
LOWER = np.array([0.0, 0.0])
UPPER = np.array([1.0, 1.0])

# Global optimum: a fixed known interior point (not on a grid node, not at a
# lattice bump center, so the smooth bowl -- not luck -- defines the truth).
X_STAR = np.array([0.62, 0.41])

# Smooth global bowl: -A * ||x - x_star||^2 gives a broad pull toward x_star.
_BOWL_A = 1.2

# A dedicated global peak at x_star: a narrow Gaussian, tall enough that x_star
# is the strict global maximum above every deceptive bump. The peak is
# deliberately NARROW (small width) so localizing it is a needle-in-haystack:
# raw breadth (millions of cheap points) finds it, but a handful of points --
# random or a mis-warmed smart sampler -- can miss it. This narrowness is what
# makes the eval-cost crossover appear.
_PEAK_HEIGHT = 1.00
_PEAK_WIDTH = 0.05

# Deceptive local optima: a lattice of Gaussian bumps. None is centered on
# x_star and every one is capped strictly below the global peak, so x_star
# remains the unique global maximum while the bumps create real traps.
_BUMP_CENTERS = np.array([
    [0.15, 0.80],
    [0.80, 0.20],
    [0.25, 0.30],
    [0.85, 0.75],
    [0.50, 0.55],
    [0.10, 0.15],
    [0.90, 0.45],
    [0.40, 0.90],
])
_BUMP_HEIGHTS = np.array([0.55, 0.60, 0.45, 0.58, 0.50, 0.40, 0.52, 0.47])
_BUMP_WIDTH = 0.08  # gaussian sigma; narrow enough to be "traps", not the trend

# Observation-noise scale (std of additive noise on each evaluation). Kept
# modest so the crossover is driven by COVERAGE vs PLACEMENT (few vs many
# points localizing a narrow peak), not by noise-selection winner's-curse.
NOISE_STD = 0.03


def _bumps(x):
    """Sum of fixed Gaussian bumps at a single point x (shape (DIM,))."""
    d2 = np.sum((_BUMP_CENTERS - x) ** 2, axis=1)
    return np.sum(_BUMP_HEIGHTS * np.exp(-d2 / (2.0 * _BUMP_WIDTH ** 2)))


def true_value(x):
    """Noise-free objective at x in [0,1]^2. Higher is better.

    f(x) = -A*||x - x_star||^2                              (broad bowl)
           + H * exp(-||x - x_star||^2 / 2 tau^2)           (global peak)
           + sum_k h_k * exp(-||x - c_k||^2 / 2 sigma^2)    (deceptive bumps)

    The peak at x_star sits strictly above every deceptive bump, so x_star is
    the unique global maximum; the bowl adds a gentle global slope toward it.
    """
    x = np.asarray(x, dtype=np.float64)
    d2_star = np.sum((x - X_STAR) ** 2)
    bowl = -_BOWL_A * d2_star
    peak = _PEAK_HEIGHT * np.exp(-d2_star / (2.0 * _PEAK_WIDTH ** 2))
    return float(bowl + peak + _bumps(x))


def true_value_batch(X):
    """Vectorized noise-free objective. X shape (N, DIM) -> values shape (N,).
    Identical math to true_value, evaluated over a whole batch at once."""
    X = np.asarray(X, dtype=np.float64).reshape(-1, DIM)
    d2_star = np.sum((X - X_STAR) ** 2, axis=1)
    bowl = -_BOWL_A * d2_star
    peak = _PEAK_HEIGHT * np.exp(-d2_star / (2.0 * _PEAK_WIDTH ** 2))
    # bumps: (N, K) squared distances to each bump center
    d2 = np.sum((X[:, None, :] - _BUMP_CENTERS[None, :, :]) ** 2, axis=2)
    bumps = np.sum(_BUMP_HEIGHTS[None, :]
                   * np.exp(-d2 / (2.0 * _BUMP_WIDTH ** 2)), axis=1)
    return bowl + peak + bumps


# The known optimal (noise-free) value. At x_star the bowl term is 0, so
# f_star is just the bump contribution evaluated at x_star.
F_STAR = true_value(X_STAR)


def _noise_seed(x, base_seed):
    """Deterministic per-point seed. Quantizes x to a fine grid then hashes,
    so identical queries reproduce identical noise but distinct points differ.
    Keeps the whole experiment seed-stable and machine-independent."""
    xi = np.round(np.asarray(x, dtype=np.float64) * 1_000_003).astype(np.int64)
    h = np.int64(base_seed) * np.int64(1_000_000_007)
    for v in xi:
        h = (h * np.int64(1_000_003) + v) % np.int64(2_147_483_647)
    return int(h % np.int64(2_147_483_647))


def evaluate(x, base_seed=0, noise_std=NOISE_STD):
    """A single noisy observation of the objective at x. This is the analogue
    of running one backtest: a noisy estimate of the true edge at x.

    Noise is deterministic in (x, base_seed): re-querying the same point gives
    the same value (so results are reproducible), but nearby points get
    independent draws (so a sampler cannot average out the noise for free).
    """
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(_noise_seed(x, base_seed))
    noise = rng.normal(0.0, noise_std)
    return true_value(x) + noise


# --------------------------------------------------------------------------- #
# vectorized deterministic noise (batch analogue of evaluate)
# --------------------------------------------------------------------------- #
_U64 = np.uint64
_HASH_MULT = _U64(6364136223846793005)     # PCG / LCG multiplier
_HASH_INC = _U64(1442695040888963407)


def _splitmix64(z):
    """Vectorized SplitMix64 finalizer: uint64 array in -> well-mixed uint64
    array out. Deterministic, portable, no per-point Python object churn.
    uint64 arithmetic wraps mod 2^64 by design (that IS the hash), so the
    overflow is intentional and we suppress numpy's warning about it."""
    with np.errstate(over="ignore"):
        z = z + _U64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> _U64(30))) * _U64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> _U64(27))) * _U64(0x94D049BB133111EB)
        return z ^ (z >> _U64(31))


def _uniform01_from_hash(h):
    """Map uint64 hashes to floats in [0,1) using the top 53 bits."""
    return (h >> _U64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)


def _batch_noise(X, base_seed, noise_std):
    """Deterministic Gaussian noise per row of X, matching evaluate()'s
    contract: identical points get identical noise, distinct points get
    (effectively) independent draws. Uses a hashed key over the same quantized
    coordinates evaluate() uses, so it is portable and seed-stable. This is a
    DIFFERENT stream of numbers than evaluate()'s per-point rng (that would be
    unvectorizable), but has the SAME statistical role -- and the tests pin the
    batch path's own determinism, not equality with the scalar path."""
    X = np.asarray(X, dtype=np.float64).reshape(-1, DIM)
    xi = np.round(X * 1_000_003).astype(np.int64).astype(_U64)
    with np.errstate(over="ignore"):
        key = _U64(np.uint64(base_seed)) * _HASH_MULT + _HASH_INC
    h = np.full(X.shape[0], key, dtype=_U64)
    for d in range(DIM):
        h = _splitmix64(h ^ xi[:, d])
    # Box-Muller from two independent uniforms derived from the same hash
    u1 = _uniform01_from_hash(_splitmix64(h))
    u2 = _uniform01_from_hash(_splitmix64(h ^ _U64(0xD1B54A32D192ED03)))
    u1 = np.clip(u1, 1e-12, 1.0)
    g = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)
    return noise_std * g


def evaluate_batch(X, base_seed=0, noise_std=NOISE_STD):
    """Vectorized noisy observation over a batch of points. X shape (N, DIM)
    -> observed values shape (N,). Deterministic in (X, base_seed): the whole
    experiment stays seed-stable. This is the fast path the sweep uses so the
    cheap regime can actually afford its millions of near-free evaluations."""
    X = np.asarray(X, dtype=np.float64).reshape(-1, DIM)
    return true_value_batch(X) + _batch_noise(X, base_seed, noise_std)


def regret(best_true_value):
    """Optimization regret: how far the (noise-free) value of the best-found
    point is below the known global optimum. >= 0, and 0 iff x_star is found."""
    return float(F_STAR - best_true_value)


def clip_to_bounds(x):
    return np.clip(np.asarray(x, dtype=np.float64), LOWER, UPPER)
