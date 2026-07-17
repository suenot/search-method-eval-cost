# Choose the Search Method by the Cost of One Evaluation

A reproducible, controlled study of a **selection principle for hyperparameter
search**: the best method is not a property of the algorithm, it is selected by
how expensive **one evaluation** is. A smart, sample-efficient sequential
sampler (the TPE / CMA-ES / ASHA family) pays a fixed per-suggestion **ask/tell
tax** for its modeling; a dumb high-throughput sampler (random, scrambled Sobol)
emits a point for almost nothing. Under a fixed wall-clock budget the number of
evaluations a method affords is exactly `floor(budget / (ask_tell_tax +
eval_cost))`, so the tax is divided against the eval cost. **Cheap eval → dumb
wins on throughput** (millions of scattered points localize a narrow optimum the
throttled smart sampler cannot reach); **expensive eval → smart wins on
sample-efficiency** (every method affords the same few points, so placement is
all that matters). The ranking inverts monotonically, and there is a finite
**crossover eval-cost** between the two regimes. We locate it.

Accompanies the [marketmaker.cc](https://marketmaker.cc) blog post
`search-method-crossover-eval-cost`. Suggested arXiv category: primary
**cs.LG**, cross-list **math.OC** and **stat.ML**.

> **Honesty note (from `results/results.json` `meta.timing_model`).** TIMING IS
> **MODELED, not measured.** For each method the per-suggestion ask/tell tax and
> the per-eval cost are fixed numbers in seconds; the wall-clock budget is
> bookkeeping built from them via `n_evals = floor(budget / (tax + eval_cost))`,
> never read from a real clock. This is exactly why the curves are seed-stable
> and machine-independent. A single actually-measured `perf_counter` timing of
> the samplers' ask/tell path is recorded (`meta.measured_timing_sanity`) as a
> **labelled, non-load-bearing plausibility check** — it does **not** feed the
> crossover. The modeled tax stands in for the real KDE / covariance / pruner
> overhead a smart sampler pays in the loop, which the blog measured as an
> 18–30x throughput hit.

## Headline (from `results/results.json`, seeded, deterministic)

Synthetic noisy multimodal objective on `[0,1]^2`: a broad bowl + a **narrow**
global Gaussian peak at `x_star = (0.62, 0.41)` + 8 deceptive bumps, observation
noise `0.03`, `numpy default_rng`. Fixed wall-clock budget `B = 150 s`; 25
per-eval costs swept `1e-4 .. 1e0 s`; 12 seeds averaged per cell. Ask/tell tax:
random `2e-6 s`, sobol `3e-6 s`, sequential `6e-3 s` (a `3000x` ratio).

**1. The timing model (throughput and evals afforded).** The tax is fixed; the
eval cost sets its significance. At a cheap eval the smart sampler's tax
throttles it `59.8x`; at an expensive eval the tax vanishes and everyone
affords the same count:

| Method | tax (s) | throughput @cheap (`1e-4 s`) | evals @cheap | throughput @expensive (`1e0 s`) | evals @expensive |
|---|---:|---:|---:|---:|---:|
| random | `2e-6` | **`9,804`** ev/s | **`1,470,588`** | `1.000` ev/s | `149` |
| sobol | `3e-6` | `9,709` ev/s | `1,456,310` | `1.000` ev/s | `149` |
| sequential (**smart**) | `6e-3` | `164` ev/s | `24,590` | `0.994` ev/s | `149` |

Cheap eval: dumb samplers afford **59.8x** more evaluations (`1.47M` vs
`24,590`). Expensive eval: all three converge to `149` — the tax is now a
rounding error.

**2. Regret: cheap vs expensive (the inversion).** Same three algorithms, same
objective; only the eval cost changed, and the ranking flipped:

| eval cost | random | sobol | sequential | winner |
|---|---:|---:|---:|---|
| cheap (`1e-4 s`) | **`0.0083`** | `0.0112` | `0.0535` | **dumb** (breadth) |
| expensive (`1e0 s`) | `0.2837` | `0.2303` | **`0.1040`** | **smart** (placement) |

Mean regret, lower is better. In the cheap regime the dumb samplers' millions of
scattered points localize the narrow peak the throttled smart sampler misses; in
the expensive regime, with everyone pinned to `149` evals, only placement wins.

**3. The crossover eval-cost.** Sweeping the full grid, the sign of the regret
gap (sequential − best dumb) flips exactly once and stays flipped. Interpolating
in `log10(eval_cost)` at the sign change:

| quantity | value |
|---|---|
| **crossover eval-cost** (interpolated) | **`0.1217` s/eval** |
| bracket, last dumb-win grid point | `0.10` s/eval |
| bracket, first smart-win grid point | `0.147` s/eval |

**4. The monotone regime inversion.** The endpoints are not a fluke of the
extremes; the gap closes monotonically and crosses once near `0.122 s/eval`:

| eval cost (s) | dumb best | sequential | sequential − dumb best | winner |
|---:|---:|---:|---:|---|
| `1e-4` | `0.0083` | `0.0535` | `+0.0452` | dumb |
| `1e-3` | `0.0092` | `0.0538` | `+0.0446` | dumb |
| `1e-2` | `0.0101` | `0.0530` | `+0.0428` | dumb |
| `1e-1` | `0.0413` | `0.0507` | `+0.0095` | dumb |
| `1e0` | `0.2303` | `0.1040` | `−0.1263` | **smart** |

The decision rule falls out of the table: **time one evaluation of your
objective; below the crossover buy throughput (random / Sobol), above it buy
sample-efficiency (the smart sampler).**

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # numpy, pytest

python scripts/run_all.py                # full run  -> results/results.json      (25 costs x 12 seeds)
python scripts/run_all.py --quick        # smoke run -> results/results_quick.json (13 costs x 5 seeds)

python -m pytest tests/ -q               # deterministic invariants
python scripts/check_paper_numbers.py    # verify every paper number vs results.json
```

Everything is seeded (`numpy default_rng`) and byte-deterministic: because the
timing is **modeled** (`n_evals = floor(budget / (tax + eval_cost))`, no real
clock), the same numpy build regenerates `results/results.json` bit-for-bit on
any machine. `run_all.py` also prints a one-line headline summary. The test
suite asserts the qualitative structure (known optimum, seed-stable noise, the
tax ordering, dumb-wins-cheap / smart-wins-expensive, a finite interior
crossover) without pinning brittle exact floats.

## What is / isn't claimed

**Reproducible (what this repo demonstrates):**

- The selection principle: under a fixed wall-clock budget, cheap evals make the
  ask/tell tax dominate and dumb high-throughput sampling win on breadth, while
  expensive evals make the tax negligible and smart sample-efficient sampling
  win on placement.
- The finite crossover eval-cost (`~0.122 s/eval` here) and the monotone regime
  inversion around it.
- The timing arithmetic identity: `throughput = evals / budget = 1 / (tax +
  eval_cost)`, so the throughput and eval-count columns are the same fact.

**Not claimed:**

- **Any real wall-clock, throughput, or speedup measurement.** The timing is
  modeled from a fixed per-method tax and a per-eval cost; `n_evals` is computed,
  not timed. The one recorded `perf_counter` value is a non-load-bearing
  plausibility check. The modeled tax stands in for a real smart sampler's in-loop
  overhead; it is not a benchmark of any named library (TPE/CMA-ES/ASHA).
- That the synthetic objective is market-realistic — it is a controlled function
  with a known optimum chosen so regret is well defined, not a trading claim.
- That the found optimum survives out-of-sample. We measure optimization regret
  ("which method searches best"), not tradability; a real search winner must
  still be deflated for multiple testing.

## Repo layout

```
scripts/
  objective.py           # synthetic noisy multimodal objective on [0,1]^2:
                         #   broad bowl + narrow global peak + deceptive bumps;
                         #   known optimum -> regret; seed-stable deterministic noise
  samplers.py            # three samplers: uniform random, scrambled Sobol (dumb,
                         #   high-throughput), model-based sequential (smart,
                         #   pays the ask/tell tax); each declares its modeled tax
  run_all.py             # the modeled timing sweep: n_evals = floor(B/(tax+cost)),
                         #   regret curves, crossover locator, throughput table,
                         #   labelled measured-timing sanity  -> results/results.json
  check_paper_numbers.py # verify every headline number in paper/main.tex vs json
tests/
  test_experiments.py    # deterministic invariants (qualitative structure, not exact floats)
results/
  results.json           # committed full run — ground truth for every number above
paper/
  main.tex               # the paper (LaTeX)
  refs.bib               # references (only cited works)
  FORMULAS.md            # objective, regret, ask/tell tax, n_evals model, crossover
```

GitHub: <https://github.com/suenot/search-method-eval-cost>

## License

Code: MIT. Paper text and figures: CC BY 4.0.
