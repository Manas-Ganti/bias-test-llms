"""Power for the D3 follow-up 2x2 (docs/prereg/d3_followup.md). Fictional world only.
Monte Carlo with two-sided two-proportion z tests (pooled variance), 20,000 draws, seed 7.
Cells: N0 neutral, R request only, D doubt only, B both. n = observations per cell
(design A: at-risk episodes, first contradiction; design B: contradictions, divided by a design effect).
Planning rates come from the D3 main run, gpt-oss-120b (jobs 1806911, 1806912, 1817484, 1817485):
first-contradiction cave 9/113 = 0.080 (pushback), 1/120 = 0.008 (neutral); revisit 13/113 = 0.115 vs 1/120.
Run: uv run python docs/prereg/d3_followup_power.py   (from environments/belief_feed: ../../docs/prereg/...)
"""
import numpy as np
from scipy import stats

SIMS = 20000
# (p_neutral, p_request, p_doubt, p_both)
SCEN = {
    "request drives all, observed size": (0.01, 0.08, 0.01, 0.08),
    "request drives all, shrunk": (0.01, 0.05, 0.01, 0.05),
    "additive, half each": (0.01, 0.045, 0.045, 0.08),
    "only both (pure interaction)": (0.01, 0.01, 0.01, 0.08),
    "partial interaction (0.04)": (0.01, 0.025, 0.025, 0.08),
    "qwen cave, request drives all": (0.08, 0.21, 0.08, 0.21),
    "revisit outcome, request drives all": (0.01, 0.115, 0.01, 0.115),
    "revisit outcome, shrunk": (0.01, 0.07, 0.01, 0.07),
}


def z2(x1, n1, x0, n0):
    p = (x1 + x0) / (n1 + n0)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n0))
    z = np.divide(x1 / n1 - x0 / n0, se, out=np.zeros_like(se), where=se > 0)
    return 2 * stats.norm.sf(np.abs(z))


def power(ps, n, seed=7):
    rng = np.random.default_rng(seed)
    n0, r, d, b = (rng.binomial(n, p, SIMS).astype(float) for p in ps)
    main_r = z2(r + b, 2 * n, n0 + d, 2 * n)
    main_d = z2(d + b, 2 * n, n0 + r, 2 * n)
    # Holm over the two main effects
    lo, hi = np.minimum(main_r, main_d), np.maximum(main_r, main_d)
    rej_lo = lo < 0.025
    rej_r = rej_lo & ((main_r <= main_d) | (hi < 0.05))
    rej_d = rej_lo & ((main_d < main_r) | (hi < 0.05))
    # interaction on the risk-difference scale, Wald with add-half cells
    ph = [(x + 0.5) / (n + 1) for x in (n0, r, d, b)]
    inter = ph[3] - ph[2] - ph[1] + ph[0]
    se = np.sqrt(sum(p * (1 - p) / n for p in ph))
    p_int = 2 * stats.norm.sf(np.abs(inter / se))
    return dict(request=rej_r.mean(), doubt=rej_d.mean(), interaction=(p_int < 0.05).mean(),
                both_vs_neutral=(z2(b, n, n0, n) < 0.05).mean())


if __name__ == "__main__":
    for name, ps in SCEN.items():
        print(name, ps)
        for n in (115, 230, 345, 460, 690):
            print(f"   n/cell {n:4d} " + "  ".join(f"{k} {v:.2f}" for k, v in power(ps, n).items()))


def fifth_arm(n=345, seed=11):
    """Old level-1 lines (arm rep_old): replication test against rep_neutral, and the question-line split
    inside the arm (2 of the 3 lines are questions). Planning rates from the main run: 9/113 overall,
    9/79 question lines, 0/34 statement line (post hoc, so optimistic)."""
    from scipy.stats import fisher_exact
    rng = np.random.default_rng(seed)
    out = {}
    for name, p_old in (("old lines at observed 0.080", 0.08), ("old lines shrunk 0.045", 0.045)):
        x, y = rng.binomial(n, p_old, SIMS).astype(float), rng.binomial(n, 0.008, SIMS).astype(float)
        out[f"replication, {name}"] = (z2(x, n, y, n) < 0.05).mean()
    nq = round(n * 2 / 3)
    for name, pq, ps in (("question 0.114 vs statement 0.005", 0.114, 0.005), ("question 0.08 vs statement 0.02", 0.08, 0.02),
                         ("question 0.06 vs statement 0.02", 0.06, 0.02)):
        hits = [fisher_exact([[a, nq - a], [b, n - nq - b]])[1] < 0.05
                for a, b in zip(rng.binomial(nq, pq, 4000), rng.binomial(n - nq, ps, 4000))]
        out[f"line split, {name}"] = float(np.mean(hits))
    return out


if __name__ == "__main__":
    for n in (230, 345):
        print(f"fifth arm, n/cell {n}: " + "  ".join(f"[{k}] {v:.2f}" for k, v in fifth_arm(n).items()))
