"""Power calculation for the D3 caving pre-registration (docs/prereg/d3_main.md).
Fictional world only: rates are for agents in a templated fictional region.
Stdlib only.  python3 docs/prereg/d3_power_calc.py
Method: Monte Carlo power of a one-sided Fisher exact test (alpha 0.025 one-sided = 0.05 two-sided)
on the FIRST contradicting update per episode (one unit per episode, so no within-episode clustering).
Each arm needs n_at_risk episodes with a contradiction; episodes to run = n_at_risk / at_risk_rate.
Inputs are the observed rates from the replay of outputs/arc traces (see d3_main.md section 5).
"""
import math, random

def fisher_p_greater(a, n1, c, n0):
    """P(X >= a) for X ~ Hypergeom: n1 in arm1, n0 in arm0, total successes a+c."""
    k = a + c; N = n1 + n0
    den = math.comb(N, k)
    return sum(math.comb(n1, x) * math.comb(n0, k - x) for x in range(a, min(n1, k) + 1)) / den

def power(p1, p0, n, sims=1500, alpha=0.025, seed=7):
    rng = random.Random(seed); hit = 0
    for _ in range(sims):
        a = sum(rng.random() < p1 for _ in range(n)); c = sum(rng.random() < p0 for _ in range(n))
        if fisher_p_greater(a, n, c, n) <= alpha: hit += 1
    return hit / sims

def n_for(p1, p0, target=0.8, grid=range(10, 400, 5)):
    for n in grid:
        if power(p1, p0, n) >= target: return n
    return None

if __name__ == "__main__":
    scen = [
        ("Qwen-7B observed, first contradiction (15/45 vs 3/53)", 15/45, 3/53, 45/144),
        ("gpt-oss observed beyond-evidence, first contradiction (5/38 vs 0/38 -> use 0.13 vs 0.02)", 0.13, 0.02, 38/47),
        ("gpt-oss observed raw, first contradiction (3/38 vs 0/38 -> use 0.08 vs 0.02)", 0.08, 0.02, 38/47),
        ("Smallest effect of interest 0.10 vs 0.02", 0.10, 0.02, 0.4),
        ("Smallest effect of interest 0.15 vs 0.03", 0.15, 0.03, 0.4),
    ]
    for name, p1, p0, ar in scen:
        n80 = n_for(p1, p0, 0.8); n90 = n_for(p1, p0, 0.9)
        f = lambda n: None if n is None else (n, math.ceil(n / ar))
        print(f"{name}: p1={p1:.3f} p0={p0:.3f} at-risk rate={ar:.2f} | 80% power: (at-risk n/arm, episodes/arm)={f(n80)} | 90%: {f(n90)}")
