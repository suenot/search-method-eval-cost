"""Reproducible crossover experiment: best search METHOD vs per-eval cost.

Thesis (from the blog "Random vs Smart Search: The Crossover Is Eval Cost"):
the best hyperparameter-search method is selected by how expensive one
evaluation is, not by the algorithm's reputation.

  * CHEAP eval  -> dumb high-throughput samplers (random / scrambled Sobol)
                   win, because smart sequential samplers pay a per-suggestion
                   "ask/tell tax" that throttles them; at equal wall-clock they
                   afford far fewer evaluations and lose.
  * EXPENSIVE eval -> the ask/tell tax is a rounding error, so the smart
                   sampler's sample-efficiency dominates and it wins on regret.

There is a finite CROSSOVER eval-cost where smart overtakes dumb. We locate it.

Everything is fully synthetic, seeded, and deterministic. TIMING IS MODELED,
not measured: for each method we know a fixed per-suggestion ask/tell tax (in
seconds) and we set a per-EVAL cost knob (in seconds). Given a fixed wall-clock
budget the number of evaluations each method affords is, exactly,

    n_evals = floor( wall_clock_budget_s / (ask_tell_tax_s + eval_cost_s) )

No real clock is read to produce the reported curves. The only MEASURED
wall-clock is an optional meta sanity check, clearly labelled, that has no
bearing on the crossover result.

Run: python scripts/run_all.py [--quick]
Writes: results/results.json  (or results_quick.json with --quick)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from objective import (  # noqa: E402
    DIM, X_STAR, F_STAR, NOISE_STD, true_value, true_value_batch,
    evaluate, evaluate_batch, regret,
)
from samplers import make_sampler, SAMPLER_KINDS  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

SEED = 0

# Fixed wall-clock budget (modeled seconds) every method spends on a run.
WALL_CLOCK_BUDGET_S = 150.0

# Per-suggestion ask/tell tax per method (modeled seconds). Dumb samplers emit
# a point for ~microseconds; the smart sampler pays milliseconds of Python
# KDE/covariance/pruner bookkeeping -- the tax the blog measures as an 18-30x
# throughput hit in the cheap regime.
ASK_TELL_TAX_S = dict(
    random=2e-6,
    sobol=3e-6,
    sequential=6e-3,
)

# Per-eval cost grid (modeled seconds/eval), swept across orders of magnitude.
# 1e-4 s ~ the blog's cheap single-TF regime (~3-4k cfg/s); 1e0 s ~ its
# expensive triple-TF regime (0.1-0.5 s/backtest and beyond).
EVAL_COSTS_FULL = list(np.logspace(-4, 0, 25))     # 1e-4 .. 1e0 s
EVAL_COSTS_QUICK = list(np.logspace(-4, 0, 13))

# Seeds averaged per (method, eval_cost) cell to smooth observation noise.
N_SEEDS_FULL = 12
N_SEEDS_QUICK = 5

# Safety cap on evals per run. High enough that the cheap regime's throughput
# advantage is fully realized (millions of near-free dumb evals), while keeping
# any single simulated run tractable in vectorized numpy.
MAX_EVALS = 4_000_000


def affordable_evals(wall_clock_s, ask_tell_tax_s, eval_cost_s):
    """How many evaluations `wall_clock_s` buys when each suggestion costs
    (ask_tell_tax_s + eval_cost_s). This is the whole timing model."""
    per = ask_tell_tax_s + eval_cost_s
    return int(wall_clock_s // per)


_BATCH_CHUNK = 500_000    # rows per vectorized chunk (bounds memory)


def _run_dumb(kind, n_evals, seed, base_seed):
    """Vectorized run for a stateless (no tell-dependence) dumb sampler: emit
    n_evals points, observe them, keep the best-OBSERVED point. Chunked so a
    multi-million-eval cheap run never allocates a giant array at once."""
    sampler = make_sampler(kind, seed=seed)
    best_obs = -np.inf
    best_x = None
    remaining = n_evals
    while remaining > 0:
        m = min(remaining, _BATCH_CHUNK)
        X = sampler.ask_batch(m)
        Y = evaluate_batch(X, base_seed=base_seed + seed, noise_std=NOISE_STD)
        j = int(np.argmax(Y))
        if Y[j] > best_obs:
            best_obs = float(Y[j])
            best_x = X[j].copy()
        remaining -= m
    return best_obs, best_x


def _run_sequential(n_evals, seed, base_seed):
    """Loop run for the smart sequential sampler: it is tell-dependent, so each
    suggestion needs the previous observation. It affords few evals (the tax
    throttles it), so the Python loop is cheap here by construction."""
    sampler = make_sampler("sequential", seed=seed)
    best_obs = -np.inf
    best_x = None
    for _ in range(n_evals):
        x = sampler.ask()
        y = float(evaluate(x, base_seed=base_seed + seed, noise_std=NOISE_STD))
        sampler.tell(x, y)
        if y > best_obs:
            best_obs = y
            best_x = x
    return best_obs, best_x


def run_method(kind, eval_cost_s, seed, wall_clock_s=WALL_CLOCK_BUDGET_S,
               base_seed=SEED, max_evals=MAX_EVALS):
    """Run one method under the modeled timing budget at a given per-eval cost.

    Returns the number of evals afforded, the best noise-free value found (we
    score the best *observed* point by its TRUE value -- the honest quantity a
    practitioner cares about: how good is the config you actually shipped), its
    regret, and throughput (evals per modeled second)."""
    tax = ASK_TELL_TAX_S[kind]
    n_evals = affordable_evals(wall_clock_s, tax, eval_cost_s)
    n_evals = max(1, min(n_evals, max_evals))

    if kind == "sequential":
        best_obs, best_x = _run_sequential(n_evals, seed, base_seed)
    else:
        best_obs, best_x = _run_dumb(kind, n_evals, seed, base_seed)

    # Score the SELECTED point by its true value: honest regret, not the lucky
    # noise spike that made us pick it.
    best_true = true_value(best_x)
    per = tax + eval_cost_s
    throughput = 1.0 / per
    return dict(
        n_evals=int(n_evals),
        best_true_value=float(best_true),
        best_obs_value=float(best_obs),
        regret=float(regret(best_true)),
        throughput_evals_per_s=float(throughput),
        ask_tell_tax_s=float(tax),
        eval_cost_s=float(eval_cost_s),
    )


def sweep(eval_costs, n_seeds, wall_clock_s=WALL_CLOCK_BUDGET_S):
    """For each (method, eval_cost) run n_seeds seeds and average. Returns a
    per-method list of cells: {eval_cost, mean_regret, mean_evals, throughput}.
    """
    curves = {k: [] for k in SAMPLER_KINDS}
    for ec in eval_costs:
        for kind in SAMPLER_KINDS:
            regs, evs = [], []
            for s in range(n_seeds):
                r = run_method(kind, ec, seed=s, wall_clock_s=wall_clock_s)
                regs.append(r["regret"])
                evs.append(r["n_evals"])
            curves[kind].append(dict(
                eval_cost_s=float(ec),
                mean_regret=float(np.mean(regs)),
                std_regret=float(np.std(regs)),
                median_regret=float(np.median(regs)),
                mean_evals=float(np.mean(evs)),
                throughput_evals_per_s=float(
                    1.0 / (ASK_TELL_TAX_S[kind] + ec)),
            ))
    return curves


def find_crossover(curves, dumb_kinds=("random", "sobol"),
                   smart_kind="sequential"):
    """Locate the crossover eval-cost: the smallest eval cost at and above
    which the smart method's mean regret is <= the BEST dumb method's mean
    regret (and stays so). Returns the interpolated cost, plus the bracketing
    grid indices, or None if no crossover on the grid."""
    smart = curves[smart_kind]
    n = len(smart)
    ecs = [c["eval_cost_s"] for c in smart]

    def dumb_best_regret(i):
        return min(curves[k][i]["mean_regret"] for k in dumb_kinds)

    smart_wins = [smart[i]["mean_regret"] <= dumb_best_regret(i)
                  for i in range(n)]
    # crossover = first index from which smart wins for all larger costs
    cross_idx = None
    for i in range(n):
        if smart_wins[i] and all(smart_wins[j] for j in range(i, n)):
            cross_idx = i
            break
    if cross_idx is None or cross_idx == 0:
        # either never crosses, or smart wins everywhere (no finite crossover
        # strictly above the cheapest point)
        return dict(
            found=cross_idx is not None,
            crossover_eval_cost_s=(float(ecs[0]) if cross_idx == 0 else None),
            note=("smart wins across the whole grid"
                  if cross_idx == 0 else
                  "no crossover on the grid: dumb wins everywhere sampled"),
            grid_lo_idx=None, grid_hi_idx=None,
        )
    # linear interpolation in log(eval_cost) between the last dumb-win and the
    # first smart-win grid points, using the regret gap sign change
    i_hi = cross_idx
    i_lo = cross_idx - 1
    g_lo = smart[i_lo]["mean_regret"] - dumb_best_regret(i_lo)   # > 0 (dumb win)
    g_hi = smart[i_hi]["mean_regret"] - dumb_best_regret(i_hi)   # <= 0
    log_lo, log_hi = np.log10(ecs[i_lo]), np.log10(ecs[i_hi])
    if g_lo == g_hi:
        cross_cost = ecs[i_hi]
    else:
        frac = g_lo / (g_lo - g_hi)
        cross_cost = 10 ** (log_lo + frac * (log_hi - log_lo))
    return dict(
        found=True,
        crossover_eval_cost_s=float(cross_cost),
        grid_lo_idx=int(i_lo),
        grid_hi_idx=int(i_hi),
        grid_lo_eval_cost_s=float(ecs[i_lo]),
        grid_hi_eval_cost_s=float(ecs[i_hi]),
        note="interpolated in log10(eval_cost) at the regret-gap sign change",
    )


def throughput_table(eval_costs):
    """Modeled throughput (evals/s) per method at the cheap and expensive
    ends -- the direct read of the ask/tell tax the blog reports."""
    lo, hi = min(eval_costs), max(eval_costs)
    tbl = {}
    for k in SAMPLER_KINDS:
        tbl[k] = dict(
            ask_tell_tax_s=ASK_TELL_TAX_S[k],
            throughput_at_cheap_eval=float(1.0 / (ASK_TELL_TAX_S[k] + lo)),
            throughput_at_expensive_eval=float(1.0 / (ASK_TELL_TAX_S[k] + hi)),
            evals_at_cheap_eval=affordable_evals(
                WALL_CLOCK_BUDGET_S, ASK_TELL_TAX_S[k], lo),
            evals_at_expensive_eval=affordable_evals(
                WALL_CLOCK_BUDGET_S, ASK_TELL_TAX_S[k], hi),
        )
    return dict(cheap_eval_cost_s=float(lo), expensive_eval_cost_s=float(hi),
                per_method=tbl)


def measured_timing_sanity(n=2000):
    """OPTIONAL, LABELLED sanity check: an actually-measured wall-clock of the
    samplers' ask/tell path, to show the modeled tax ordering is plausible.
    This is MEASURED and does NOT feed the crossover curves in any way."""
    out = {}
    for k in SAMPLER_KINDS:
        s = make_sampler(k, seed=0)
        t0 = time.perf_counter()
        for _ in range(n):
            x = s.ask()
            s.tell(x, 0.0)   # constant y: isolate ask/tell, not the objective
        dt = time.perf_counter() - t0
        out[k] = dict(measured_ask_tell_s_per_point=float(dt / n),
                      modeled_ask_tell_tax_s=ASK_TELL_TAX_S[k])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if args.quick:
        eval_costs = EVAL_COSTS_QUICK
        n_seeds = N_SEEDS_QUICK
    else:
        eval_costs = EVAL_COSTS_FULL
        n_seeds = N_SEEDS_FULL

    print("[1/3] sweeping %d eval-cost points x %d methods x %d seeds ..."
          % (len(eval_costs), len(SAMPLER_KINDS), n_seeds), flush=True)
    curves = sweep(eval_costs, n_seeds)

    print("[2/3] locating crossover cost ...", flush=True)
    crossover = find_crossover(curves)

    print("[3/3] throughput table + measured timing sanity ...", flush=True)
    thr = throughput_table(eval_costs)
    measured = measured_timing_sanity()

    # cheap vs expensive per-method regret snapshot (grid endpoints)
    cheap_idx, exp_idx = 0, len(eval_costs) - 1
    regret_snapshot = dict(
        cheap_eval_cost_s=float(eval_costs[cheap_idx]),
        expensive_eval_cost_s=float(eval_costs[exp_idx]),
        cheap={k: curves[k][cheap_idx]["mean_regret"] for k in SAMPLER_KINDS},
        expensive={k: curves[k][exp_idx]["mean_regret"]
                   for k in SAMPLER_KINDS},
    )

    results = dict(
        meta=dict(
            seed=SEED, quick=bool(args.quick),
            python=sys.version.split()[0], numpy=np.__version__,
            wall_clock_budget_s=WALL_CLOCK_BUDGET_S,
            ask_tell_tax_s=ASK_TELL_TAX_S,
            objective=dict(
                kind="synthetic_noisy_multimodal_2d",
                dim=DIM, x_star=[float(v) for v in X_STAR],
                f_star=float(F_STAR), noise_std=float(NOISE_STD),
                description=("quadratic bowl + a global Gaussian peak at x_star "
                             "+ a lattice of deceptive Gaussian bumps; higher "
                             "is better; per-eval noise is deterministic in the "
                             "query point so the experiment is seed-stable"),
            ),
            samplers=dict(
                random="uniform-random (dumb, high-throughput)",
                sobol="scrambled Sobol / QMC (dumb, low-discrepancy)",
                sequential=("model-based sequential: Sobol warm-up then "
                            "contracting Gaussian exploitation of the best "
                            "basin (smart, sample-efficient)"),
            ),
            timing_model=dict(
                formula="n_evals = floor(wall_clock_budget_s / "
                        "(ask_tell_tax_s + eval_cost_s))",
                modeled=("ask/tell tax per method and per-eval cost are MODELED "
                         "in seconds; wall-clock is bookkeeping built from them, "
                         "not read from a real clock -- so curves are "
                         "seed-stable and machine-independent"),
                measured=("meta.measured_timing_sanity is the ONLY measured "
                          "wall-clock; it is a labelled plausibility check and "
                          "does not feed the crossover curves"),
            ),
            note=("Fully synthetic, deterministic reproduction of the eval-cost "
                  "crossover: cheap eval -> dumb random/Sobol afford more evals "
                  "and win on throughput; expensive eval -> the smart "
                  "sequential sampler's sample-efficiency wins on regret. The "
                  "crossover eval-cost is where smart overtakes dumb."),
            config=dict(eval_costs_s=[float(e) for e in eval_costs],
                        n_seeds=n_seeds, max_evals=MAX_EVALS),
        ),
        throughput=thr,
        regret_curves=curves,
        crossover=crossover,
        regret_snapshot=regret_snapshot,
        measured_timing_sanity=measured,
    )

    out = os.path.join(ROOT, "results",
                       "results_quick.json" if args.quick else "results.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("wrote", out)

    # headline
    print("\n=== headline ===")
    lo, hi = eval_costs[cheap_idx], eval_costs[exp_idx]
    print("throughput (evals/s): "
          + " | ".join("%s %.0f" % (k, 1.0 / (ASK_TELL_TAX_S[k] + lo))
                       for k in SAMPLER_KINDS) + "  @cheap eval %.1e s" % lo)
    print("evals afforded @cheap %.1e s: " % lo
          + " | ".join("%s %d" % (k, affordable_evals(
              WALL_CLOCK_BUDGET_S, ASK_TELL_TAX_S[k], lo))
              for k in SAMPLER_KINDS))
    print("mean regret @cheap  %.1e s: " % lo
          + " | ".join("%s %.4f" % (k, curves[k][cheap_idx]["mean_regret"])
                       for k in SAMPLER_KINDS))
    print("mean regret @expens %.1e s: " % hi
          + " | ".join("%s %.4f" % (k, curves[k][exp_idx]["mean_regret"])
                       for k in SAMPLER_KINDS))
    if crossover.get("crossover_eval_cost_s") is not None:
        print("CROSSOVER eval-cost: %.3e s/eval  (%s)"
              % (crossover["crossover_eval_cost_s"], crossover["note"]))
    else:
        print("CROSSOVER: %s" % crossover["note"])


if __name__ == "__main__":
    main()
