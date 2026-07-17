#!/usr/bin/env python3
"""Verify every headline numeric claim in paper/main.tex against results.json.

Forward check (REQUIRED): each claim's literal must appear in the manuscript
body (number-boundary matched) and agree with the value computed from
results/results.json within rounding tolerance -- half a unit in the literal's
last quoted decimal for plain decimals, or a small relative tolerance for
scientific-notation values ("a\\times10^{b}"). Plus two supporting passes:
internal-consistency of results.json (the identities the paper leans on: the
regime inversion at cheap/expensive, the crossover bracketing its interpolated
value, throughput = evals/budget identity, ask/tell tax ratios, throttle =
throughput ratio) and a code-constant pass (the objective / sampler / config
constants quoted in the paper are the ones actually in scripts/objective.py,
scripts/samplers.py, scripts/run_all.py, and results.json meta).

Exit code 0 iff everything passes. Run: python3 scripts/check_paper_numbers.py
"""
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEX = os.path.join(ROOT, "paper", "main.tex")
RESULTS = os.path.join(ROOT, "results", "results.json")

with open(RESULTS) as f:
    R = json.load(f)

META = R["meta"]
CFG = META["config"]
OBJ = META["objective"]
TAX = META["ask_tell_tax_s"]
BUDGET = META["wall_clock_budget_s"]
THR = R["throughput"]["per_method"]
RC = R["regret_curves"]
CROSS = R["crossover"]
SNAP = R["regret_snapshot"]

RAND = THR["random"]
SOBOL = THR["sobol"]
SEQ = THR["sequential"]

CHEAP = SNAP["cheap"]
EXP = SNAP["expensive"]


def _grid_row(method, target_ec):
    """The regret_curves cell whose eval_cost is closest to target_ec."""
    rows = RC[method]
    i = min(range(len(rows)), key=lambda k: abs(rows[k]["eval_cost_s"] - target_ec))
    return rows[i]


def _dumb_best(target_ec):
    return min(_grid_row("random", target_ec)["mean_regret"],
               _grid_row("sobol", target_ec)["mean_regret"])


# --------------------------------------------------------------------------- #
# internal consistency of results.json (identities the paper leans on)
# --------------------------------------------------------------------------- #
def _consistency():
    e = []

    # ask/tell tax values and their ratios
    if TAX["random"] != 2e-6:
        e.append("random tax != 2e-6")
    if TAX["sobol"] != 3e-6:
        e.append("sobol tax != 3e-6")
    if TAX["sequential"] != 6e-3:
        e.append("sequential tax != 6e-3")
    if abs(TAX["sequential"] / TAX["random"] - 3000.0) > 1e-6:
        e.append("sequential/random tax ratio != 3000")
    if BUDGET != 150.0:
        e.append("wall_clock_budget_s != 150")

    # throughput = 1/(tax+eval_cost) and evals = floor(budget/(tax+eval_cost))
    lo = SNAP["cheap_eval_cost_s"]
    hi = SNAP["expensive_eval_cost_s"]
    for name, m, tax in (("random", RAND, TAX["random"]),
                         ("sobol", SOBOL, TAX["sobol"]),
                         ("sequential", SEQ, TAX["sequential"])):
        if abs(m["throughput_at_cheap_eval"] - 1.0 / (tax + lo)) > 1e-6:
            e.append(f"{name} cheap throughput != 1/(tax+eval_cost)")
        if abs(m["throughput_at_expensive_eval"] - 1.0 / (tax + hi)) > 1e-9:
            e.append(f"{name} expensive throughput != 1/(tax+eval_cost)")
        if m["evals_at_cheap_eval"] != int(BUDGET // (tax + lo)):
            e.append(f"{name} cheap evals != floor(budget/(tax+eval_cost))")
        if m["evals_at_expensive_eval"] != int(BUDGET // (tax + hi)):
            e.append(f"{name} expensive evals != floor(budget/(tax+eval_cost))")
        # throughput == evals/budget up to floor slack (sub-unit per second)
        if abs(m["throughput_at_cheap_eval"]
               - m["evals_at_cheap_eval"] / BUDGET) > 1.0 / BUDGET + 1e-6:
            e.append(f"{name} throughput != evals/budget (cheap)")

    # throttle: dumb/smart throughput ratio at cheap eval == 59.8x
    throttle = RAND["throughput_at_cheap_eval"] / SEQ["throughput_at_cheap_eval"]
    if abs(throttle - 59.80392156862746) > 1e-6:
        e.append("throttle (random/sequential cheap throughput) changed")
    # same ratio in eval counts (both from same denominator)
    evratio = RAND["evals_at_cheap_eval"] / SEQ["evals_at_cheap_eval"]
    if not (59.0 < evratio < 60.5):
        e.append("cheap eval-count ratio not ~59.8x")

    # cheap/expensive endpoints match the snapshot
    if SNAP["cheap_eval_cost_s"] != 1e-4:
        e.append("cheap_eval_cost_s != 1e-4")
    if SNAP["expensive_eval_cost_s"] != 1.0:
        e.append("expensive_eval_cost_s != 1.0")

    # regime inversion: dumb wins cheap, smart wins expensive
    if not (CHEAP["random"] < CHEAP["sequential"]
            and CHEAP["sobol"] < CHEAP["sequential"]):
        e.append("cheap regime: dumb does NOT win (inversion broken)")
    if not (EXP["sequential"] < EXP["random"]
            and EXP["sequential"] < EXP["sobol"]):
        e.append("expensive regime: smart does NOT win (inversion broken)")
    # random is the best dumb at cheap; sequential best overall at expensive
    if min(CHEAP["random"], CHEAP["sobol"]) != CHEAP["random"]:
        e.append("cheap best dumb is not random")

    # snapshot endpoints agree with the regret_curves grid endpoints
    if abs(CHEAP["random"] - RC["random"][0]["mean_regret"]) > 1e-12:
        e.append("cheap random regret != grid[0]")
    if abs(EXP["sequential"] - RC["sequential"][-1]["mean_regret"]) > 1e-12:
        e.append("expensive sequential regret != grid[-1]")

    # crossover: found, bracketed by grid points, and interior to them
    if not CROSS["found"]:
        e.append("crossover not found")
    clo = CROSS["grid_lo_eval_cost_s"]
    chi = CROSS["grid_hi_eval_cost_s"]
    cx = CROSS["crossover_eval_cost_s"]
    if not (clo <= cx <= chi):
        e.append("crossover not bracketed by its grid points")
    # at the low bracket dumb still wins; at the high bracket smart wins
    lo_row_seq = RC["sequential"][CROSS["grid_lo_idx"]]["mean_regret"]
    hi_row_seq = RC["sequential"][CROSS["grid_hi_idx"]]["mean_regret"]
    if not (lo_row_seq > _dumb_best(clo)):
        e.append("crossover low bracket: smart already <= dumb (bad bracket)")
    if not (hi_row_seq <= _dumb_best(chi)):
        e.append("crossover high bracket: smart not <= dumb (bad bracket)")
    if not (1e-4 < cx < 1.0):
        e.append("crossover not strictly interior to the eval-cost grid")

    # inversion table rows: sign of (sequential - dumb best) at the five decades
    for ec, expect_dumb in ((1e-4, True), (1e-3, True), (1e-2, True),
                            (1e-1, True), (1e0, False)):
        seq = _grid_row("sequential", ec)["mean_regret"]
        gap = seq - _dumb_best(ec)
        if expect_dumb and not (gap > 0):
            e.append(f"inversion row {ec:.0e}: expected dumb win, gap<=0")
        if (not expect_dumb) and not (gap < 0):
            e.append(f"inversion row {ec:.0e}: expected smart win, gap>=0")

    # objective constants
    if OBJ["x_star"] != [0.62, 0.41]:
        e.append("objective x_star != [0.62, 0.41]")
    if OBJ["dim"] != 2:
        e.append("objective dim != 2")
    if OBJ["noise_std"] != 0.03:
        e.append("objective noise_std != 0.03")

    # config
    if CFG["n_seeds"] != 12:
        e.append("config n_seeds != 12")
    if len(CFG["eval_costs_s"]) != 25:
        e.append("config eval_costs_s length != 25")
    if abs(min(CFG["eval_costs_s"]) - 1e-4) > 1e-12:
        e.append("config min eval cost != 1e-4")
    if abs(max(CFG["eval_costs_s"]) - 1.0) > 1e-12:
        e.append("config max eval cost != 1e0")

    return e


# --------------------------------------------------------------------------- #
# code constants quoted in the paper (verified by literal presence in source)
# --------------------------------------------------------------------------- #
CODE_CONSTANTS = [
    ("SEED = 0", "scripts/run_all.py", "seed"),
    ("WALL_CLOCK_BUDGET_S = 150.0", "scripts/run_all.py", "wall-clock budget"),
    ("random=2e-6", "scripts/run_all.py", "random ask/tell tax"),
    ("sobol=3e-6", "scripts/run_all.py", "sobol ask/tell tax"),
    ("sequential=6e-3", "scripts/run_all.py", "sequential ask/tell tax"),
    ("N_SEEDS_FULL = 12", "scripts/run_all.py", "seeds per cell"),
    ("np.logspace(-4, 0, 25)", "scripts/run_all.py", "eval-cost grid"),
    ("X_STAR = np.array([0.62, 0.41])", "scripts/objective.py", "optimum"),
    ("NOISE_STD = 0.03", "scripts/objective.py", "observation noise"),
    ("DIM = 2", "scripts/objective.py", "dimension"),
]


def _code_constants():
    e = []
    for needle, rel, what in CODE_CONSTANTS:
        with open(os.path.join(ROOT, rel)) as fh:
            if needle not in fh.read():
                e.append(f"code constant '{needle}' ({what}) not in {rel}")
    # meta echoes the quoted environment
    if META["python"] != "3.12.3":
        e.append("meta python != 3.12.3")
    if META["numpy"] != "2.5.1":
        e.append("meta numpy != 2.5.1")
    if META["seed"] != 0:
        e.append("meta seed != 0")
    return e


# --------------------------------------------------------------------------- #
# the claims: (label, tex literal, value)
# --------------------------------------------------------------------------- #
CLAIMS = []


def add(label, lit, value):
    CLAIMS.append((label, lit, value))


# --- setup / configuration ------------------------------------------------- #
add("optimum x1 0.62", "0.62", OBJ["x_star"][0])
add("optimum x2 0.41", "0.41", OBJ["x_star"][1])
add("objective dim 2", "2", OBJ["dim"])
add("noise std 0.03", "0.03", OBJ["noise_std"])
add("wall-clock budget 150", "150", BUDGET)
add("n seeds 12", "12", CFG["n_seeds"])
add("grid points 25", "25", len(CFG["eval_costs_s"]))
add("python version", "3.12.3", META["python"])
add("numpy version", "2.5.1", META["numpy"])
add("tax random 2e-6", "2\\times10^{-6}", TAX["random"])
add("tax sobol 3e-6", "3\\times10^{-6}", TAX["sobol"])
add("tax sequential 6e-3", "6\\times10^{-3}", TAX["sequential"])
add("tax ratio 3000", "3000", TAX["sequential"] / TAX["random"])

# --- throughput table ------------------------------------------------------ #
add("cheap eval cost 1e-4", "10^{-4}", SNAP["cheap_eval_cost_s"])
add("expensive eval cost 1e0", "10^{0}", SNAP["expensive_eval_cost_s"])
add("throttle 59.8x", "59.8",
    RAND["throughput_at_cheap_eval"] / SEQ["throughput_at_cheap_eval"])
add("random cheap throughput 9804", "9{,}804",
    RAND["throughput_at_cheap_eval"])
add("sobol cheap throughput 9709", "9{,}709",
    SOBOL["throughput_at_cheap_eval"])
add("sequential cheap throughput 164", "164",
    SEQ["throughput_at_cheap_eval"])
add("random cheap evals 1470588", "1{,}470{,}588",
    RAND["evals_at_cheap_eval"])
add("sobol cheap evals 1456310", "1{,}456{,}310",
    SOBOL["evals_at_cheap_eval"])
add("sequential cheap evals 24590", "24{,}590",
    SEQ["evals_at_cheap_eval"])
add("random expensive throughput 1.000", "1.000",
    RAND["throughput_at_expensive_eval"])
add("sequential expensive throughput 0.994", "0.994",
    SEQ["throughput_at_expensive_eval"])
add("expensive evals 149", "149", RAND["evals_at_expensive_eval"])
add("dumb evals 1.47 million", "1.47", RAND["evals_at_cheap_eval"] / 1e6)

# --- regret table ---------------------------------------------------------- #
add("cheap random regret 0.0083", "0.0083", CHEAP["random"])
add("cheap sobol regret 0.0112", "0.0112", CHEAP["sobol"])
add("cheap sequential regret 0.0535", "0.0535", CHEAP["sequential"])
add("expensive random regret 0.2837", "0.2837", EXP["random"])
add("expensive sobol regret 0.2303", "0.2303", EXP["sobol"])
add("expensive sequential regret 0.1040", "0.1040", EXP["sequential"])
add("expensive random regret 0.284 (text)", "0.284", EXP["random"])
add("expensive sobol regret 0.230 (text)", "0.230", EXP["sobol"])
add("expensive sequential regret 0.104 (text)", "0.104", EXP["sequential"])

# --- crossover table ------------------------------------------------------- #
add("crossover 0.1217 (table)", "0.1217", CROSS["crossover_eval_cost_s"])
add("crossover 0.122 (abstract/text)", "0.122", CROSS["crossover_eval_cost_s"])
add("crossover bracket lo 0.1000", "0.1000", CROSS["grid_lo_eval_cost_s"])
add("crossover bracket hi 0.1468", "0.1468", CROSS["grid_hi_eval_cost_s"])
add("crossover bracket lo 0.10 (text)", "0.10", CROSS["grid_lo_eval_cost_s"])
add("crossover bracket hi 0.147 (text)", "0.147", CROSS["grid_hi_eval_cost_s"])

# --- inversion table (five decades; dumb best and sequential) -------------- #
INV = [
    ("1e-4", "1\\times10^{-4}", 1e-4),
    ("1e-3", "1\\times10^{-3}", 1e-3),
    ("1e-2", "1\\times10^{-2}", 1e-2),
    ("1e-1", "1\\times10^{-1}", 1e-1),
    ("1e0", "1\\times10^{0}", 1e0),
]
for tag, ec_lit, ec in INV:
    row_seq = _grid_row("sequential", ec)["mean_regret"]
    row_dumb = _dumb_best(ec)
    gap = row_seq - row_dumb
    add(f"inv {tag} dumb best", "%.4f" % row_dumb, row_dumb)
    add(f"inv {tag} sequential", "%.4f" % row_seq, row_seq)
    # gap literal, signed, 4 decimals (matches "+0.0452" / "-0.1263" in table)
    add(f"inv {tag} gap", ("%+.4f" % gap), gap)


# --------------------------------------------------------------------------- #
# literal parsing / tolerance
# --------------------------------------------------------------------------- #
_SCI = re.compile(r"^(-?\d+(?:\.\d+)?)\\times10\^\{(-?\d+)\}$")
_POW = re.compile(r"^10\^\{(-?\d+)\}$")


def _strip_thousands(lit):
    return lit.replace("{,}", "")


def _parse_literal(lit):
    """Return (value, abs_tol) for a tex numeric literal, or None if the
    literal is not numeric (compared as a string then)."""
    m = _SCI.match(lit)
    if m:
        mant, exp = m.group(1), int(m.group(2))
        val = float(mant) * 10.0 ** exp
        dec = len(mant.split(".")[1]) if "." in mant else 0
        tol = 0.5 * 10.0 ** (-dec) * 10.0 ** exp + abs(val) * 1e-9
        return val, tol
    m = _POW.match(lit)
    if m:
        exp = int(m.group(1))
        val = 10.0 ** exp
        return val, abs(val) * 1e-9 + 1e-18
    plain = _strip_thousands(lit)
    if re.fullmatch(r"[+-]?\d+\.\d+", plain):
        dec = len(plain.split(".")[1])
        return float(plain), 0.5 * 10.0 ** -dec + 1e-9
    if re.fullmatch(r"[+-]?\d+", plain):
        return float(plain), 0.5 + 1e-9
    return None


def _body(tex):
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    m = re.search(r"\\begin\{document\}(.*)\\end\{document\}", tex, re.S)
    body = m.group(1)
    body = re.sub(
        r"\\(?:eqref|ref|label|pageref|cite[tp]?\*?|href|url|"
        r"bibliographystyle|bibliography)\s*(?:\[[^\]]*\])*\{[^}]*\}",
        " ", body)
    return body


def _presence_pattern(lit):
    """A regex matching the tex literal as a standalone number, not a fragment
    of a longer one. Scientific / power-of-ten literals are self-delimiting via
    their \\times10^{..} or 10^{..} suffix; plain decimals / integers get
    numeric boundary guards; a leading +/- sign is honored."""
    esc = re.escape(lit)
    if _SCI.match(lit) or _POW.match(lit):
        return re.compile(r"(?<![\d.])" + esc)
    return re.compile(r"(?<![\d.\w])" + esc + r"(?![\d.])")


def main():
    failures = []
    failures += [f"[consistency] {e}" for e in _consistency()]
    failures += [f"[code-const] {e}" for e in _code_constants()]

    with open(TEX) as f:
        body = _body(f.read())

    # forward presence: consume matches longest-literal-first so a short literal
    # cannot claim a digit that belongs to a longer one.
    literals = sorted({c[1] for c in CLAIMS}, key=len, reverse=True)
    counts = {}
    text = body
    for lit in literals:
        pat = _presence_pattern(lit)
        counts[lit] = len(pat.findall(text))
        text = pat.sub(" ", text)

    for label, lit, value in CLAIMS:
        if counts[lit] < 1:
            failures.append(f"[presence] {label}: literal '{lit}' not found")
        parsed = _parse_literal(lit)
        if parsed is None:
            if lit != str(value):
                failures.append(f"[value] {label}: '{lit}' vs {value!r}")
        else:
            num, tol = parsed
            if abs(num - float(value)) > tol:
                failures.append(
                    f"[value] {label}: literal '{lit}' (={num:.6g}) vs "
                    f"computed {float(value):.6g} (tol {tol:.3g})")

    if failures:
        print(f"check_paper_numbers: FAIL ({len(failures)} problem(s))")
        for f_ in failures:
            print("  -", f_)
        return 1
    print(f"check_paper_numbers: OK -- {len(CLAIMS)} numeric claims in "
          f"main.tex verified against results.json (plus consistency and "
          f"code-constant checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
