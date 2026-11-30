"""Exposure from the Anthropic Economic Index request categories.

Posts are classified into Index categories (classify_aei.py); a category's
exposure is its published usage measure (aei_measures.py), not an LLM's view of
the post. Run after analyze.py, which writes analysis_posts.jsonl.

    python freelancer/analyze_aei.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from aei_measures import attach

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 60)

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/freelancer")
ap.add_argument("--lit", default="data/exposure_lit")
ap.add_argument("--min-posts", type=int, default=12, help="posts (all years) a category needs to enter the panel")
a = ap.parse_args()
data = Path(a.data)


def jl(f):
    return pd.read_json(data / f, lines=True)


sw = jl("analysis_posts.jsonl")
s1 = jl("aei_stage1.jsonl")[["id", "aug_top", "feb_mid"]].drop_duplicates("id")
s2 = jl("aei_stage2.jsonl")[["id", "aug_leaf"]].drop_duplicates("id")
d = sw.merge(s1, on="id").merge(s2, on="id", how="left")
d.loc[d.aug_top == "NONE", "aug_leaf"] = "NONE"
d = attach(d, json.load(open(data / "aei_codes.json")), a.lit)
print(f"{len(d):,} of {len(sw):,} software posts classified "
      f"({d.aug_leaf.notna().sum():,} with a leaf)\n")

print("== 0. Does the classification drift by year? ==")
print(d.groupby("year").agg(
    n=("id", "size"), aug_none=("aug_top", lambda x: (x == "NONE").mean()),
    feb_none=("feb_mid", lambda x: (x == "NONE").mean()),
    aug_auto=("aug_leaf_auto", "mean"), feb_auto=("feb_auto", "mean"), feb_success=("feb_success", "mean"),
    feb_autonomy=("feb_ai_autonomy", "mean"), feb_speedup=("feb_speedup", "mean"),
    feasibility=("feasibility", "mean")).round(3), "\n")

M = {"aug_leaf_auto": "automation share, Aug 2025 leaf", "aug_mid_auto": "automation share, Aug 2025 middle",
     "feb_auto": "automation share, Feb 2026", "feb_success": "task success, Feb 2026",
     "feb_ai_autonomy": "AI autonomy, Feb 2026", "feb_speedup": "speed-up, Feb 2026"}
print("== 1. Do the Index measures agree with our post-level feasibility score? ==")
print("   correlation across posts (posts with a category):")
print(d[["feasibility", "completeness", *M]].corr().loc[["feasibility", "completeness"], list(M)].round(2), "\n")
# Category level: our mean feasibility in June 2023 against the Index measure
for cat, ms in [("aug_mid_name", ["aug_mid_auto"]),
                ("feb_mid_name", ["feb_auto", "feb_success", "feb_ai_autonomy", "feb_speedup"])]:
    g = d.groupby(cat).agg(F=("feasibility", "mean"), n=("id", "size"), **{m: (m, "first") for m in ms})
    g = g[g.n >= a.min_posts]
    print(f"   across {len(g)} {cat} categories with >= {a.min_posts} posts: corr(mean feasibility, measure) =",
          {m: round(g.F.corr(g[m]), 2) for m in ms})
print()

print("== 2. Largest categories (Feb 2026 middle level): estimated posts by year, June 2023 = 100 ==")
v = d.pivot_table(index="feb_mid_name", columns="year", values="w", aggfunc="sum").fillna(0)
n = d.groupby("feb_mid_name").size()
top = n[n >= 40].index
t = (v.loc[top].div(v.loc[top, 2023], axis=0) * 100).round(0)
t = t.join(d.groupby("feb_mid_name")[["feb_auto", "feb_success", "feb_ai_autonomy", "feb_speedup", "feasibility"]]
           .first().assign(feasibility=d.groupby("feb_mid_name").feasibility.mean()).round(2)).join(n.rename("posts"))
print(t.sort_values("feb_auto").to_string(), "\n")


def panel(cat, measure):
    """PPML of estimated posts on category FE + year FE + measure(std) x year."""
    x = d.dropna(subset=[cat, measure])
    x = x[x[cat] != "NONE"]
    keep = x.groupby(cat).size()
    keep = keep[keep >= a.min_posts].index
    if len(keep) < 5:
        return None, len(keep)
    cells = x[x[cat].isin(keep)].groupby([cat, "year"]).w.sum().unstack(fill_value=0).stack().rename("N")
    p = cells.reset_index().merge(x.groupby(cat)[measure].first().reset_index(), on=cat).rename(columns={cat: "cat"})
    p["E"] = (p[measure] - p[measure].mean()) / p[measure].std()
    for t in (2024, 2025, 2026):
        p[f"E_x_{t}"] = p.E * (p.year == t)
    m = smf.glm("N ~ C(cat) + C(year) + E_x_2024 + E_x_2025 + E_x_2026", p,
                family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(p.cat)[0]})
    r = m.summary2().tables[1].filter(like="E_x", axis=0).iloc[:, [0, 1, 3]]
    r.columns = ["coef", "se", "p"]
    r.index = [int(i[-4:]) for i in r.index]
    return r, len(keep)


print("== 3. PPML on category x year cells: exposure (std across categories) x year ==")
print("   SEs clustered by category; 2024 is the placebo year\n")
d["F_2023"] = d.feb_mid_name.map(d[d.year == 2023].groupby("feb_mid_name").feasibility.mean())
rows = []
for cat, measure, label in [("aug_leaf_name", "aug_leaf_auto", M["aug_leaf_auto"]),
                            ("aug_mid_name", "aug_mid_auto", M["aug_mid_auto"]),
                            ("feb_mid_name", "feb_auto", M["feb_auto"]),
                            ("feb_mid_name", "feb_success", M["feb_success"]),
                            ("feb_mid_name", "feb_ai_autonomy", M["feb_ai_autonomy"]),
                            ("feb_mid_name", "feb_speedup", M["feb_speedup"]),
                            ("feb_mid_name", "F_2023", "our feasibility (June 2023 mean), same categories")]:
    r, k = panel(cat, measure)
    print(f"   {label}  ({k} categories)")
    if r is None:
        print("   too few categories\n")
        continue
    print("   " + r.round(3).to_string().replace("\n", "\n   "), "\n")
    rows += [{"measure": measure, "categories": k, "year": y, **r.loc[y].to_dict()} for y in r.index]
pd.DataFrame(rows).to_csv(data / "es_aei.csv", index=False)
d.to_json(data / "analysis_posts_aei.jsonl", orient="records", lines=True)
