"""Robustness of the main monthly estimates.

1. Post length: posts get much longer from 2023 Q2 (AI drafting) and again from
   2025 Q3 (new posting flow). Hold length deciles x half-year fixed, so the
   feasibility gradient cannot come from longer posts scoring differently.
2. Before the posting-flow change only (to June 2025).
3. Bootstrap SEs: resample posts within each month (the sampling design), refit.
   The PPML SEs elsewhere are model SEs scaled by Pearson dispersion on cells.

    python freelancer/robustness.py [--reps 200]
"""

import argparse
import warnings

from pathlib import Path

import numpy as np
import pandas as pd

from analyze_contract import es, monthly, table
from sample_projects import drop_partial_line

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
D = "data/freelancer/"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    a = ap.parse_args()

    x = monthly()
    p = pd.read_json(D + "monthly/projects.jsonl", lines=True)[["id", "description"]]
    x = x.merge(p, on="id")
    x["len_g"] = pd.qcut(np.log(x.description.str.len()), 10, labels=False)
    x["hourly"] = (x.type == "hourly").astype(int)
    sw = x[x.set == "software"].copy()
    hum = sw[sw.ai_drafted == 1]
    pre = sw[sw.month < "2025-07"]

    print("== 1-2. Feasibility gradient: length controls, before the posting-flow change ==")
    table({
        "feasibility": es(sw, "feasibility"),
        "feasibility | length": es(sw, "feasibility", ["len_g"]),
        "feasibility | length, effort": es(sw, "feasibility", ["len_g", "effort_n"]),
        "feasibility | length, human-drafted": es(hum, "feasibility", ["len_g"]),
        "feasibility, to June 2025": es(pre, "feasibility"),
        "contractibility | feasibility, effort, length": es(sw, "contr", ["feasibility", "effort_n", "len_g"]),
    })

    specs = {
        "feasibility": lambda d: es(d, "feasibility"),
        "feasibility | effort": lambda d: es(d, "feasibility", ["effort_n"]),
        "feasibility, human-drafted": lambda d: es(d[d.ai_drafted == 1], "feasibility"),
        "effort | feasibility": lambda d: es(d, "effort_n", ["feasibility"]),
        "contractibility | feasibility, effort": lambda d: es(d, "contr", ["feasibility", "effort_n"]),
        "hourly | feasibility, effort": lambda d: es(d, "hourly", ["feasibility", "effort_n"]),
    }
    point = {k: f(sw) for k, f in specs.items()}
    # resumable: each draw is appended to bootstrap_draws.csv; draw r uses seed r, so a restart repeats nothing
    draws_f = Path(D + "monthly/bootstrap_draws.csv")
    drop_partial_line(draws_f)
    done = set(pd.read_csv(draws_f).rep) if draws_f.exists() else set()
    groups = [g.index.values for _, g in sw.groupby("month")]
    for r in range(a.reps):
        if r in done:
            continue
        rng = np.random.default_rng(r)
        b = sw.loc[np.concatenate([rng.choice(g, len(g)) for g in groups])]
        rows = pd.concat({k: f(b).coef for k, f in specs.items()}, names=["spec", "half"]).rename("coef") \
            .reset_index().assign(rep=r)
        rows.to_csv(draws_f, mode="a", header=not draws_f.exists(), index=False)
        print(f"  bootstrap draw {r + 1}/{a.reps}", flush=True)
    if not a.reps:
        return
    dr = pd.read_csv(draws_f)
    # a few draws leave a contractibility level nearly empty in some half-year and blow up; half the 16-84
    # percentile range is the SE robust to those
    q = dr.groupby(["spec", "half"]).coef
    bs = q.agg(["std", "count"]).assign(robust=(q.quantile(0.84) - q.quantile(0.16)) / 2)
    print(f"\n== 3. Model SE vs. bootstrap SE ({dr.rep.nunique()} draws, posts resampled within month) ==")
    out = pd.concat(point, names=["spec", "half"]).join(bs).reset_index() \
        .rename(columns={"se": "model_se", "std": "boot_se", "robust": "boot_se_robust", "count": "draws_ok"})
    out["ratio"] = out.boot_se_robust / out.model_se
    print(out.round(3).to_string(index=False))
    out.to_csv(D + "monthly/bootstrap_se.csv", index=False)


if __name__ == "__main__":
    main()
