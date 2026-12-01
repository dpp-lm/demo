"""Importance sampling vs SMC on the ensemble demo's pools: the numbers for lm-ensemble-demo's TODO.md ("Next: SMC as
a method"). Pure Python (no torch), so it runs on the GitHub runner that drives Modal
(modal run modal/app.py::smc_measure) and on any machine, from records of modal/ensemble_lib.py's ensemble_pool.

For each record: distinct completions, and the effective sample size of its weights reweighted to each named τ.
An IS record's weight toward τ is φ_τ(y)/r(y). An SMC record's is its final SMC weight times φ_τ(y)/φ_run(y): the
run approximates Φ_run, and this reweights it to Φ_τ (the idea under "Later": consistent, not unbiased).
"""
import math

TAUS = {"min": -math.inf, "harmonic": -1.0, "product": 0.0, "sum": 1.0, "max": math.inf}


def lse(xs):
    m = max(xs)
    return m if m == -math.inf else m + math.log(sum(math.exp(x - m) for x in xs))


def log_target(la, lb, tau):
    """log of the equal-weight generalised mean of two probabilities, from their logs."""
    if tau == 0.0:
        return 0.5 * (la + lb)
    if math.isinf(tau):
        return max(la, lb) if tau > 0 else min(la, lb)
    return (lse([tau * la, tau * lb]) - math.log(2.0)) / tau


def ess(lw):
    return math.exp(2 * lse(lw) - lse([2 * x for x in lw]))


def summarize(rec, pid, seed, method, name):
    """One record's numbers (the record itself is not kept: it is large)."""
    S = rec["samples"]
    if method == "smc":
        trun = TAUS[name]
        base = [s["logw"] - log_target(s["logpA"], s["logpB"], trun) for s in S]   # log(w / φ_run)
    else:
        base = [-s["logr"] for s in S]                                               # log(1 / r)
    out = {"pair": pid, "seed": seed, "method": method, "proposal": name, "N": len(S),
           "distinct": len({s["text"] for s in S}), "ess": {}, "logZ": {}}
    for t, tau in TAUS.items():
        lw = [b + log_target(s["logpA"], s["logpB"], tau) for b, s in zip(base, S)]
        out["ess"][t] = ess(lw)
        out["logZ"][t] = lse(lw) - math.log(len(lw))
    if method == "smc":
        steps = rec["smc"]["steps"]
        out["resamples"] = sum(1 for x in steps if x["resampled"])
        out["essTrace"] = [x["ess"] for x in steps]
    return out


def _mean_sd(xs):
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else 0.0
    return m, sd


def tables(runs):
    """Markdown tables (means over seeds, ± one standard deviation)."""
    lines = []
    for pid in sorted({r["pair"] for r in runs}):
        R = [r for r in runs if r["pair"] == pid]
        N = R[0]["N"]
        lines += [f"\n### {pid} (N = {N}, {len({r['seed'] for r in R})} seeds)\n",
                  "At each τ, from the paper's proposal for that τ (τ' = τ, prefix weights, T' = 1):\n",
                  "| τ | IS: ESS | IS: distinct | SMC: ESS | SMC: distinct | SMC: resamples | log Ẑ IS | log Ẑ SMC |",
                  "|---|---|---|---|---|---|---|---|"]
        for t in TAUS:
            def get(method, key, sub=None):
                xs = [(r[key][sub] if sub else r[key]) for r in R if r["method"] == method and r["proposal"] == t]
                m, sd = _mean_sd(xs)
                return f"{m:.1f} ± {sd:.1f}"
            lines.append(f"| {t} | {get('is', 'ess', t)} | {get('is', 'distinct')} | {get('smc', 'ess', t)} | "
                         f"{get('smc', 'distinct')} | {get('smc', 'resamples')} | {get('is', 'logZ', t)} | {get('smc', 'logZ', t)} |")
        lines += ["\nReweighted to each τ (ESS of N; rows: where the draws come from):\n",
                  "| draws | " + " | ".join(TAUS) + " |", "|---|" + "---|" * len(TAUS)]
        rows = [("is", "default", "IS, the page's default (product)")] + [("smc", t, f"SMC toward {t}") for t in TAUS]
        for method, name, label in rows:
            cells = []
            for t in TAUS:
                xs = [r["ess"][t] for r in R if r["method"] == method and r["proposal"] == name]
                m, sd = _mean_sd(xs)
                cells.append(f"{m:.1f} ± {sd:.1f}")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
