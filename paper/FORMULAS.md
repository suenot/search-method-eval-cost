# Formula spec: the eval-cost crossover between dumb and smart search

Notation: `x` a point in the parameter space `[0,1]^2`; `f(x)` the noise-free
objective (higher is better); `x_star` the global optimum, `f_star = f(x_star)`;
`eval_cost_s` the modeled per-evaluation cost in seconds; `tax_m` the modeled
per-suggestion ask/tell tax of method `m` in seconds; `B` the fixed wall-clock
budget in seconds. Every equation below maps to a field in
`results/results.json`, produced by `scripts/run_all.py` (objective in
`scripts/objective.py`, samplers in `scripts/samplers.py`).

**Modeling note (load-bearing honesty).** TIMING IS MODELED, NOT MEASURED. The
per-eval cost and the per-method ask/tell tax are fixed numbers in seconds; the
wall-clock budget is bookkeeping built from them via the `n_evals` formula
below, never read from a real clock. This makes every reported curve
seed-stable and machine-independent. A single actually-measured `perf_counter`
sanity check is recorded (`meta.measured_timing_sanity`) but is NON-load-bearing:
it does not feed the crossover curves. The modeled tax stands in for the real
KDE / covariance / pruner overhead that TPE / CMA-ES / ASHA pay in Python in the
loop, which the accompanying blog measured as an 18-30x throughput hit.

---

## 1. The synthetic objective

**Source:** a deterministic, seeded, closed-form stand-in for a noisy trading
backtest. Multimodal (deceptive traps), with a known global optimum so regret
is well defined.

```
f(x) = -A * ||x - x_star||^2                              (broad quadratic bowl)
       + H * exp(-||x - x_star||^2 / (2 tau^2))           (narrow global peak)
       + sum_k h_k * exp(-||x - c_k||^2 / (2 sigma^2))    (deceptive bumps)
```

with `A = 1.2`, `H = 1.0`, `tau = 0.05`, `sigma = 0.08`, eight bump centers
`c_k`, and `x_star = (0.62, 0.41)`. The narrow peak (`tau = 0.05`) is a
needle: broad coverage (millions of cheap points) localizes it, but a handful
of points can miss it -- this narrowness is what makes the crossover appear.

Map: `objective.true_value` / `true_value_batch`;
`meta.objective.x_star = [0.62, 0.41]`, `meta.objective.f_star`,
`meta.objective.dim = 2`.

## 2. Noisy observation and regret

**Source:** each evaluation is a noisy estimate of the true edge, the way one
walk-forward backtest is a noisy estimate of a strategy's edge. Noise is
deterministic in the query point (hashed to a seed), so the experiment is
seed-stable while nearby points get independent draws.

```
observe(x) = f(x) + eps,   eps ~ Normal(0, noise_std^2),  noise_std = 0.03
regret(x_best) = f_star - f(x_best)         (>= 0; scored by TRUE value, not the
                                             lucky noisy observation)
```

Map: `objective.evaluate` / `evaluate_batch`, `objective.regret`;
`meta.objective.noise_std = 0.03`. Per-cell mean/median/std of regret in
`regret_curves.<method>[i].{mean_regret, median_regret, std_regret}`.

## 3. The three samplers

**Source:** the throughput <-> sample-efficiency axis.

* `random` -- uniform random (Bergstra & Bengio 2012 [`bergstra2012random`]);
  dumb, high-throughput. `tax = 2e-6 s`.
* `sobol` -- scrambled Sobol / QMC (Sobol' 1967 [`sobol1967distribution`];
  Owen scrambling [`owen1998scrambling`]); dumb, low-discrepancy.
  `tax = 3e-6 s`.
* `sequential` -- model-based: Sobol warm-up then contracting-Gaussian
  exploitation of the best basin, standing in for TPE / CMA-ES / ASHA
  ([`bergstra2011tpe`], [`hansen2016cmaes`], [`li2020asha`]); smart,
  sample-efficient. `tax = 6e-3 s`.

Map: `samplers.UniformRandom`, `ScrambledSobol`, `SequentialModel`;
`meta.ask_tell_tax_s = {random: 2e-6, sobol: 3e-6, sequential: 6e-3}`.

## 4. The ask/tell tax and the timing model

**Source:** every method spends its wall-clock budget on deciding where to
sample (its ask/tell tax) and on evaluating the sample (the eval cost). Over a
fixed budget `B` the number of evaluations a method affords is exactly:

```
n_evals(m, eval_cost_s) = floor( B / (tax_m + eval_cost_s) )
throughput(m, eval_cost_s) = 1 / (tax_m + eval_cost_s)      (evals per second)
```

with `B = 150 s`. This single formula is the whole timing model: no real clock
is read. The tax ratio between smart and dumb is fixed
(`tax_sequential / tax_random = 6e-3 / 2e-6 = 3000`), but its *significance* is
set by the eval cost it is divided against.

Map: `run_all.affordable_evals`, `run_all.throughput_table`;
`meta.wall_clock_budget_s = 150.0`, `meta.timing_model.formula`;
`throughput.per_method.<method>.{ask_tell_tax_s, throughput_at_cheap_eval,
throughput_at_expensive_eval, evals_at_cheap_eval, evals_at_expensive_eval}`.

Identity the paper leans on: `throughput = evals / B` (floor slack aside), so
the throughput and eval-count columns are the same fact read two ways.

## 5. The crossover eval-cost

**Source:** below some eval cost the best dumb sampler has lower mean regret
(dumb wins); above it the smart sampler does (smart wins). The crossover is the
eval cost where the sign of the regret gap flips, interpolated in
`log10(eval_cost)` between the bracketing grid points.

```
gap(i) = mean_regret_sequential(i) - min(mean_regret_random(i),
                                          mean_regret_sobol(i))
crossover: gap(lo) > 0 (dumb win) and gap(hi) <= 0 (smart win)
frac = gap(lo) / (gap(lo) - gap(hi))
log10(crossover) = log10(ec_lo) + frac * (log10(ec_hi) - log10(ec_lo))
```

Map: `run_all.find_crossover`; `crossover.{found, crossover_eval_cost_s,
grid_lo_idx, grid_hi_idx, grid_lo_eval_cost_s, grid_hi_eval_cost_s}`. Measured
value: `crossover_eval_cost_s = 0.1217...` s/eval, bracketed by grid points
`0.10` and `0.1468` s/eval.

## 6. The regime inversion (cheap vs expensive snapshot)

**Source:** the grid endpoints, the two ends of the story.

```
cheap  (eval_cost = 1e-4 s): mean regret random 0.0083 < sobol 0.0112 < sequential 0.0535   (dumb wins)
expensive (eval_cost = 1e0 s): sequential 0.104 < sobol 0.230 < random 0.284               (smart wins)
```

The ordering of the smart sampler relative to the best dumb sampler inverts
monotonically across the grid; that inversion is the whole result.

Map: `regret_snapshot.{cheap_eval_cost_s, expensive_eval_cost_s, cheap,
expensive}`; per-cost detail in `regret_curves.<method>`.

---

## Verification notes

- Sections 1-4 are the definitions coded in `objective.py` / `samplers.py` /
  `run_all.py`; the numbers in Sections 4-6 are produced by
  `scripts/run_all.py` from seed 0 and are the ONLY source of numbers in
  `paper/main.tex`.
- The timing model (Section 4) is modeled, not measured. The measured
  `perf_counter` sanity check in `meta.measured_timing_sanity` is recorded for
  plausibility only and is explicitly non-load-bearing.
