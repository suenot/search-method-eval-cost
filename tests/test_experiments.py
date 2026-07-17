"""Deterministic invariants for the eval-cost search-method crossover engine.

These assert the QUALITATIVE structure the blog claims -- cheap eval lets the
dumb high-throughput samplers afford more evaluations and win, expensive eval
lets the smart sequential sampler's placement win on regret, and a finite
crossover eval-cost sits between -- plus the properties that make the whole
thing reproducible (a known optimum, seed-stable objective and samplers,
modeled timing). Nothing brittle is pinned to an exact float.

Run: python -m pytest tests/ -q
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from objective import (  # noqa: E402
    DIM, X_STAR, F_STAR, LOWER, UPPER,
    true_value, true_value_batch, evaluate, evaluate_batch, regret,
)
from samplers import (  # noqa: E402
    make_sampler, SAMPLER_KINDS,
    UniformRandom, ScrambledSobol, SequentialModel,
)
import run_all  # noqa: E402


# --------------------------------------------------------------------------- #
# objective: known optimum, multimodality, seed-stable noise
# --------------------------------------------------------------------------- #
def test_x_star_is_global_optimum_on_grid():
    """X_STAR is the (near-)global maximum of the noise-free objective: no grid
    point beats F_STAR by more than a hair, and the best grid point sits right
    next to X_STAR. This is what makes regret a well-defined, honest quantity."""
    g = np.linspace(0.0, 1.0, 251)
    gx, gy = np.meshgrid(g, g)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    vals = true_value_batch(pts)
    best = float(vals.max())
    best_pt = pts[int(np.argmax(vals))]
    # nothing meaningfully exceeds F_STAR (grid discretization slack only)
    assert best <= F_STAR + 0.02
    # and the maximizer is essentially X_STAR
    assert np.linalg.norm(best_pt - X_STAR) < 0.03


def test_objective_is_multimodal():
    """There are deceptive local optima away from X_STAR -- a smart sampler can
    get trapped, so localizing the global peak is non-trivial."""
    # the bump centers should be local maxima: value at a bump center exceeds
    # the value a little away from it, for several bumps
    from objective import _BUMP_CENTERS  # noqa: E402
    trapped = 0
    for c in _BUMP_CENTERS:
        here = true_value(c)
        around = [true_value(c + d) for d in
                  ([0.06, 0], [-0.06, 0], [0, 0.06], [0, -0.06])]
        if all(here > a for a in around):
            trapped += 1
    assert trapped >= 4                       # a genuine multimodal landscape


def test_evaluate_is_noisy_but_seed_stable():
    x = np.array([0.3, 0.7])
    # re-querying the same point gives the same value (reproducible)
    assert evaluate(x, base_seed=0) == evaluate(x, base_seed=0)
    # noise is actually present (observed != true)
    assert evaluate(x, base_seed=0) != true_value(x)
    # a different base seed generally gives a different draw
    assert evaluate(x, base_seed=0) != evaluate(x, base_seed=1)


def test_evaluate_batch_deterministic_and_noise_scale():
    P = np.random.default_rng(0).random((40_000, DIM))
    e1 = evaluate_batch(P, base_seed=0)
    e2 = evaluate_batch(P, base_seed=0)
    assert np.array_equal(e1, e2)                     # seed-stable
    noise = e1 - true_value_batch(P)
    assert abs(np.std(noise) - 0.03) < 0.01           # ~NOISE_STD
    assert abs(np.mean(noise)) < 0.005                # zero-mean


def test_true_value_batch_matches_scalar():
    P = np.random.default_rng(1).random((100, DIM))
    b = true_value_batch(P)
    s = np.array([true_value(p) for p in P])
    assert np.max(np.abs(b - s)) < 1e-12


def test_regret_nonnegative_and_zero_at_optimum():
    assert regret(F_STAR) == pytest.approx(0.0, abs=1e-12)
    assert regret(true_value([0.0, 0.0])) > 0.0


# --------------------------------------------------------------------------- #
# samplers: coverage, batch/scalar consistency, the ask/tell tax
# --------------------------------------------------------------------------- #
def test_sampler_batch_matches_scalar():
    for kind in ("random", "sobol"):
        a = np.array([make_sampler(kind, seed=5).ask() for _ in range(1)])  # noqa
        s1 = make_sampler(kind, seed=5)
        scalar = np.array([s1.ask() for _ in range(1000)])
        s2 = make_sampler(kind, seed=5)
        batch = s2.ask_batch(1000)
        assert np.allclose(scalar, batch)


def test_samplers_stay_in_bounds():
    for kind in SAMPLER_KINDS:
        s = make_sampler(kind, seed=0)
        for _ in range(200):
            x = s.ask()
            s.tell(x, evaluate(x))
            assert np.all(x >= LOWER - 1e-9) and np.all(x <= UPPER + 1e-9)


def test_sobol_covers_space_better_than_uniform():
    """Scrambled Sobol is low-discrepancy: its empirical CDF over a coarse grid
    is closer to uniform than i.i.d. random at the same count."""
    n = 4096
    sob = make_sampler("sobol", seed=0).ask_batch(n)
    rnd = make_sampler("random", seed=0).ask_batch(n)
    bins = 8
    exp = n / (bins * bins)

    def chi2(pts):
        h, _, _ = np.histogram2d(pts[:, 0], pts[:, 1], bins=bins,
                                 range=[[0, 1], [0, 1]])
        return float(np.sum((h - exp) ** 2 / exp))

    assert chi2(sob) < chi2(rnd)                      # Sobol more uniform


def test_ask_tell_tax_ordering():
    """The smart sampler's per-suggestion tax is orders of magnitude above the
    dumb samplers' -- the fixed cost the crossover is built on."""
    r = make_sampler("random", seed=0)
    q = make_sampler("sequential", seed=0)
    assert q.ask_tell_tax_s > 100 * r.ask_tell_tax_s


def test_sequential_is_sample_efficient_at_low_budget():
    """With a small, equal eval budget the smart sampler reaches lower regret
    than random -- the placement advantage that expensive evals reward."""
    def best_regret(kind, n, seed):
        s = make_sampler(kind, seed=seed)
        bx, bo = None, -np.inf
        for _ in range(n):
            x = s.ask()
            y = float(evaluate(x, base_seed=seed))
            s.tell(x, y)
            if y > bo:
                bo, bx = y, x
        return regret(true_value(bx))
    n = 150
    seq = np.mean([best_regret("sequential", n, s) for s in range(6)])
    rnd = np.mean([best_regret("random", n, s) for s in range(6)])
    assert seq < rnd                                  # smart wins at low budget


# --------------------------------------------------------------------------- #
# timing model: modeled, deterministic, and the affordability arithmetic
# --------------------------------------------------------------------------- #
def test_affordable_evals_math():
    # 150 s at 1e-4 s/eval + ~0 tax -> ~1.5M evals for a dumb sampler
    n = run_all.affordable_evals(150.0, 2e-6, 1e-4)
    assert 1_400_000 < n < 1_500_000
    # cheaper eval -> strictly more evals
    assert (run_all.affordable_evals(150.0, 2e-6, 1e-4)
            > run_all.affordable_evals(150.0, 2e-6, 1e-2))


def test_cheap_eval_dumb_affords_more_evals():
    """CHEAP eval: the dumb samplers afford far more evaluations than the smart
    sampler at equal wall-clock, because the smart sampler's ask/tell tax
    throttles it. This is the throughput advantage."""
    ec = 1e-4
    rnd = run_all.run_method("random", ec, seed=0)
    sob = run_all.run_method("sobol", ec, seed=0)
    seq = run_all.run_method("sequential", ec, seed=0)
    assert rnd["n_evals"] > 20 * seq["n_evals"]
    assert sob["n_evals"] > 20 * seq["n_evals"]
    # throughput (evals/s) ordering: dumb >> smart
    assert rnd["throughput_evals_per_s"] > 20 * seq["throughput_evals_per_s"]


def test_expensive_eval_evals_converge():
    """EXPENSIVE eval: the ask/tell tax becomes a rounding error, so every
    method affords roughly the same (small) number of evals -- smartness is
    then effectively free."""
    ec = 1.0
    rnd = run_all.run_method("random", ec, seed=0)
    seq = run_all.run_method("sequential", ec, seed=0)
    # both around wall_clock / eval_cost ~ 150; within 10% of each other
    assert abs(rnd["n_evals"] - seq["n_evals"]) < 0.1 * rnd["n_evals"]


# --------------------------------------------------------------------------- #
# the crossover: cheap -> dumb wins, expensive -> smart wins, finite crossover
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def small_sweep():
    # a cheap and an expensive eval-cost, a handful of seeds: fast but enough
    # to expose the regime inversion deterministically
    costs = [1e-4, 1.0]
    return run_all.sweep(costs, n_seeds=6), costs


def test_expensive_eval_sequential_wins_on_regret(small_sweep):
    curves, costs = small_sweep
    i = costs.index(1.0)
    seq = curves["sequential"][i]["mean_regret"]
    dumb = min(curves["random"][i]["mean_regret"],
               curves["sobol"][i]["mean_regret"])
    assert seq < dumb                                 # smart wins expensive


def test_cheap_eval_dumb_competitive_or_wins(small_sweep):
    curves, costs = small_sweep
    i = costs.index(1e-4)
    seq = curves["sequential"][i]["mean_regret"]
    dumb = min(curves["random"][i]["mean_regret"],
               curves["sobol"][i]["mean_regret"])
    # in the cheap regime the dumb samplers' breadth reaches at least as low a
    # regret as the smart sampler (they win, or tie within noise)
    assert dumb <= seq + 1e-3


def test_finite_crossover_exists():
    """A finite crossover eval-cost exists on a grid spanning orders of
    magnitude: dumb wins below it, smart wins above it."""
    costs = list(np.logspace(-4, 0, 9))
    curves = run_all.sweep(costs, n_seeds=6)
    cross = run_all.find_crossover(curves)
    assert cross["found"]
    c = cross["crossover_eval_cost_s"]
    assert c is not None
    assert costs[0] < c < costs[-1]                   # strictly interior
    # sanity: at the cheapest cost dumb is not beaten; at the dearest smart wins
    dumb_cheap = min(curves["random"][0]["mean_regret"],
                     curves["sobol"][0]["mean_regret"])
    assert curves["sequential"][0]["mean_regret"] >= dumb_cheap - 1e-3
    dumb_exp = min(curves["random"][-1]["mean_regret"],
                   curves["sobol"][-1]["mean_regret"])
    assert curves["sequential"][-1]["mean_regret"] < dumb_exp


# --------------------------------------------------------------------------- #
# determinism
# --------------------------------------------------------------------------- #
def test_run_method_deterministic():
    a = run_all.run_method("sobol", 1e-3, seed=1)
    b = run_all.run_method("sobol", 1e-3, seed=1)
    assert a == b
    c = run_all.run_method("sequential", 1e-1, seed=2)
    d = run_all.run_method("sequential", 1e-1, seed=2)
    assert c == d


def test_sweep_deterministic():
    costs = [1e-3, 1e-1]
    s1 = run_all.sweep(costs, n_seeds=3)
    s2 = run_all.sweep(costs, n_seeds=3)
    assert s1 == s2


def test_objective_constants_stable():
    # X_STAR and F_STAR are fixed, known constants (regret needs a fixed optimum)
    assert list(X_STAR) == [0.62, 0.41]
    assert np.isfinite(F_STAR) and F_STAR > 0.9
