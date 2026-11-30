"""Feasibility gradient on the monthly sample, text-only scores.

Estimated software posts (visible posts x the month's IDs per draw) on
feasibility x half-year cells, PPML, one coefficient per feasibility point and
half-year, reference 2023 (after ChatGPT, before coding agents). Software =
the model's task type from the text, without `other` (mostly "Project for X"
invites early on, long posts later) and `non_software`. SEs are model SEs
scaled by the Pearson dispersion.

    python freelancer/analyze_monthly.py
"""

import json
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
D = "data/freelancer/monthly/"
REF = ["2023a", "2023b", "2023q1", "2023q2", "2023q3", "2023q4"]

p = pd.read_json(D + "projects.jsonl", lines=True)
s = pd.read_json(D + "scores_text.jsonl", lines=True).drop_duplicates("id")
cov = pd.DataFrame(json.load(open(D + "coverage.json"))).set_index("month")
p["w"] = p.month.map((cov.id_hi - cov.id_lo) / cov.ids_drawn)
x = s.drop(columns=["month"]).merge(p[["id", "month", "w", "type", "budget_max_usd", "n_files"]], on="id")
scored = x.groupby("month").size() / p[p.description.notna()].groupby("month").size()
x["w"] = x.w / x.month.map(scored)  # posts that failed to score: reweight the month
x["year"] = x.month.str[:4].astype(int)
x["half"] = x.month.str[:4] + np.where(x.month.str[5:7].astype(int) <= 6, "a", "b")
x["quarter"] = x.month.str[:4] + "q" + ((x.month.str[5:7].astype(int) - 1) // 3 + 1).astype(str)
print(f"{len(x):,} of {p.description.notna().sum():,} posts scored ({scored.min():.1%} to {scored.max():.1%} by month)\n")

print("== Task type shares by year (estimated posts) ==")
print(pd.crosstab(x.task_type, x.year, values=x.w, aggfunc="sum", normalize="columns").round(3).to_string(), "\n")

sw = x[~x.task_type.isin(["non_software", "other"])].copy()
print(f"== {len(sw):,} software posts: means by year ==")
print(sw.groupby("year")[["feasibility", "completeness", "completeness_share", "ai_drafted"]].mean().round(2).T
      .to_string(), "\n")

sw["Fg"] = pd.cut(sw.feasibility, [0, 2, 3, 5], labels=["F1-2", "F3", "F4-5"])
v = sw.pivot_table(index="Fg", columns="year", values="w", aggfunc="sum", observed=False)
print("== Estimated software posts by feasibility, 2023 = 100 ==")
print((v.div(v[2023], axis=0) * 100).round(0).to_string(), "\n")


def es(d, by=None, period="half"):
    """Feasibility x period coefficients; `by` adds cell fixed effects for that column."""
    d = d.rename(columns={"half": "_half", period: "half"}) if period != "half" else d
    if by:  # tiny groups (design_to_code among human-drafted posts) leave empty cells PPML cannot fit
        d = d[d.groupby(by)[by].transform("size") >= 200]
    keys = ([by] if by else []) + ["feasibility", "half"]
    c = d.groupby(keys).w.sum().unstack(fill_value=0).stack().rename("N").reset_index()
    if by:
        c = c[(c.groupby([by, "feasibility"]).N.transform("sum") > 0) & (c.groupby([by, "half"]).N.transform("sum") > 0)]
    hs = [h for h in sorted(c.half.unique()) if h not in REF]
    for h in hs:
        c[f"F_{h}"] = c.feasibility * (c.half == h)
    fe = f"C({by}):C(feasibility) + C({by}):C(half)" if by else "C(feasibility) + C(half)"
    m = smf.glm(f"N ~ {fe} + " + " + ".join(f"F_{h}" for h in hs), c, family=sm.families.Poisson()).fit()
    disp = np.sqrt(m.pearson_chi2 / m.df_resid)
    return pd.DataFrame({"coef": m.params.filter(like="F_"), "se": m.bse.filter(like="F_") * disp}) \
        .rename(index=lambda k: k[2:])


rows = {
    "all software": es(sw),
    "within task type": es(sw, by="task_type"),
    "human-drafted (ai_drafted = 1)": es(sw[sw.ai_drafted == 1]),
    "human-drafted, within task type": es(sw[sw.ai_drafted == 1], by="task_type"),
    "fixed-price only": es(sw[sw.type == "fixed"]),
}
print("== PPML per feasibility point, half-years, ref 2023 (SE) ==")
t = pd.DataFrame({k: v.coef.round(2).astype(str) + " (" + v.se.round(2).astype(str) + ")" for k, v in rows.items()}).T
print(t.to_string())
out = pd.concat(rows, names=["spec", "half"]).reset_index()
out.to_csv(D + "es_monthly.csv", index=False)
print(f"\nwrote {D}es_monthly.csv\n")

# timing and placebo: quarters (to place the gradient against agent releases), and non-software posts, where
# coding agents should not matter (feasibility there mostly means "could a chatbot do it")
ns = x[x.task_type == "non_software"]
rows = {
    "software, quarterly": es(sw, period="quarter"),
    "placebo: non-software, half-years": es(ns),
    "placebo: non-software, quarterly": es(ns, period="quarter"),
}
print("== Timing and placebo, PPML per feasibility point, ref 2023 (SE) ==")
for k, v in rows.items():
    print(k)
    print((v.coef.round(2).astype(str) + " (" + v.se.round(2).astype(str) + ")").to_frame().T.to_string(), "\n")
pd.concat(rows, names=["spec", "period"]).reset_index().to_csv(D + "es_timing_placebo.csv", index=False)
