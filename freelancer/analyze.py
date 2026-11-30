"""Run the planned design on the sample: does demand fall more for posts an
agent could do, and more still when the post also specifies the job?

Exposure is measured before the shock: task-type feasibility from June 2023
posts. Post-level feasibility is also used, since its mean does not drift by
year; post-level completeness does drift (AI-drafted posts), so it enters only
as a within-year rank. June 2024 is a placebo year: Cursor's agent mode, Claude
Code and Codex all arrive later.

    python freelancer/analyze.py [--scores scores_all.jsonl]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/freelancer")
ap.add_argument("--scores", default="scores_all.jsonl")
ap.add_argument("--min-cell", type=int, default=15, help="June 2023 posts a task type needs to enter section 2")
a = ap.parse_args()
data = Path(a.data)

posts = pd.read_json(data / "projects.jsonl", lines=True).set_index("id")
cov = pd.DataFrame(json.load(open(data / "coverage.json"))).set_index("month")
w = (cov.id_hi - cov.id_lo) / cov.ids_drawn  # created posts represented by one drawn ID
s = pd.read_json(data / a.scores, lines=True).set_index("id").drop(columns="month")
d = posts.join(s, how="inner")
d["w"] = d.month.map(w)
d["year"] = d.month.str[:4].astype(int)
print(f"{len(d):,} scored posts of {len(posts):,} sampled\n")

sw = d[~d.task_type.isin(["non_software"])].copy()
sw["log_budget"] = np.log(sw.budget_max_usd.clip(lower=5))
sw["hourly"] = (sw.type == "hourly").astype(int)
sw["log_bids"] = np.log1p(sw.bid_count)
# Within-year completeness rank, which removes the drift. The 1-5 score has many
# ties, so break them with the share of decisions settled, then a seeded jitter;
# otherwise a median split falls at a different point each year.
jit = np.random.default_rng(0).uniform(0, 1e-3, len(sw))
sw["comp_rank"] = (sw.completeness + sw.completeness_share.fillna(0) + jit).groupby(sw.year).rank(pct=True)
sw["F_hi"] = sw.feasibility >= 4
sw["C_hi"] = sw.comp_rank > 0.5

print("== Do the scores drift by year? (software tasks) ==")
print(sw.groupby("year").agg(n=("w", "size"), feasibility=("feasibility", "mean"),
                             completeness=("completeness", "mean"), ai_drafted=("ai_drafted", "mean"),
                             hourly=("hourly", "mean"), est_posts=("w", "sum")).round(2), "\n")

print("== 1. Volume by post-level feasibility (estimated posts created, June 2023 = 100) ==")
vol = sw.pivot_table(index="feasibility", columns="year", values="w", aggfunc="sum")
print((vol.div(vol[2023], axis=0) * 100).round(0), "\n")
print("   grouped:")
volg = sw.assign(F=np.where(sw.F_hi, "F 4-5", np.where(sw.feasibility == 3, "F 3", "F 1-2"))) \
    .pivot_table(index="F", columns="year", values="w", aggfunc="sum")
print((volg.div(volg[2023], axis=0) * 100).round(0), "\n")
volg.div(volg[2023], axis=0).mul(100).to_csv(data / "vol_by_feasibility.csv")
vp = vol.fillna(0).stack().rename("N").reset_index()
for t in (2024, 2025, 2026):
    vp[f"F_x_{t}"] = vp.feasibility * (vp.year == t)
m1 = smf.glm("N ~ C(feasibility) + C(year) + F_x_2024 + F_x_2025 + F_x_2026", vp,
             family=sm.families.Poisson()).fit(cov_type="HC1")
print("   PPML on the 5 x 4 feasibility-by-year cells: feasibility (1-5) x year")
print(m1.summary2().tables[1].filter(like="F_x", axis=0).iloc[:, [0, 1, 3]].round(3),
      "\n   (5 cells: treat the SEs as illustrative)\n")
# Agent-doable jobs are also small ones. Compare within budget bands (cutoffs
# fixed at June 2023 terciles) by giving each band its own year effects.
cuts = sw[sw.year == 2023].budget_max_usd.quantile([1 / 3, 2 / 3]).values
sw["band"] = np.digitize(sw.budget_max_usd.fillna(0), cuts)
vb = sw.groupby(["feasibility", "band", "year"]).w.sum().unstack(fill_value=0).stack().rename("N").reset_index()
for t in (2024, 2025, 2026):
    vb[f"F_x_{t}"] = vb.feasibility * (vb.year == t)
m1b = smf.glm("N ~ C(feasibility):C(band) + C(band):C(year) + F_x_2024 + F_x_2025 + F_x_2026", vb,
              family=sm.families.Poisson()).fit(cov_type="HC1")
print(f"   same, within budget bands (cutoffs ${cuts[0]:.0f}, ${cuts[1]:.0f}; band x year FE)")
print(m1b.summary2().tables[1].filter(like="F_x", axis=0).iloc[:, [0, 1, 3]].round(3), "\n")

print("== 2. Volume by task type, exposure = June 2023 mean feasibility ==")
Fk = sw[sw.year == 2023].groupby("task_type").feasibility.mean().rename("F_2023")
cells = sw.groupby(["task_type", "year"]).w.sum().unstack()
tab = cells.join(Fk)
tab["chg_2026_vs_23_24"] = np.log(tab[2026] / ((tab[2023] + tab[2024]) / 2))
print(tab.sort_values("F_2023").round(2), "\n")
cells = cells.fillna(0)
keep = sw[sw.year == 2023].task_type.value_counts()
keep = keep[keep >= a.min_cell].index.intersection(Fk.index)
panel = cells.loc[keep].stack().rename("N").reset_index().merge(Fk.reset_index())
panel["F_std"] = (panel.F_2023 - panel.F_2023.mean()) / panel.F_2023.std()
for t in (2024, 2025, 2026):
    panel[f"F_x_{t}"] = panel.F_std * (panel.year == t)
inter = " + ".join(f"F_x_{t}" for t in (2024, 2025, 2026))
m = smf.glm(f"N ~ C(task_type) + C(year) + {inter}", panel,
            family=sm.families.Poisson()).fit(cov_type="HC1")
print("   Poisson (PPML) of estimated posts on task-type FE + year FE + F_2023(std) x year")
print(m.summary2().tables[1].filter(like="F_x", axis=0).iloc[:, [0, 1, 3]].round(3),
      f"\n   ({len(keep)} task types with >= {a.min_cell} posts in June 2023; 2024 is the placebo)\n")
es = m.summary2().tables[1].filter(like="F_x", axis=0).iloc[:, :2]
es.columns = ["coef", "se"]
es.index = [int(i[-4:]) for i in es.index]
es.to_csv(data / "es_tasktype.csv")

print("== 3. Post-level outcomes: feasibility x year, task-type and year FE ==")
for t in (2024, 2025, 2026):
    sw[f"F_x_{t}"] = sw.feasibility * (sw.year == t)
for y in ["log_budget", "hourly", "log_bids"]:
    m = smf.ols(f"{y} ~ C(task_type) + C(year) + feasibility + F_x_2024 + F_x_2025 + F_x_2026",
                sw.dropna(subset=[y])).fit(cov_type="HC1")
    t = m.summary2().tables[1].loc[["feasibility", "F_x_2024", "F_x_2025", "F_x_2026"]].iloc[:, [0, 1, 3]]
    print(f"  {y}  (n = {int(m.nobs)})")
    print(t.round(3).to_string(), "\n")

print("== 4. Mechanism: feasibility x within-year completeness rank ==")
cell = sw.assign(cell=np.select([sw.F_hi & sw.C_hi, sw.F_hi & ~sw.C_hi, ~sw.F_hi & sw.C_hi],
                                ["F hi, C hi", "F hi, C lo", "F lo, C hi"], "F lo, C lo"))
v = cell.pivot_table(index="cell", columns="year", values="w", aggfunc="sum")
print("  estimated posts, June 2023 = 100 (C hi = top half of completeness within the year)")
print((v.div(v[2023], axis=0) * 100).round(0))
print("  posts in sample:", cell.groupby("cell").size().to_dict())
v.div(v[2023], axis=0).mul(100).to_csv(data / "vol_by_cell.csv")

# Triple difference on feasibility (1-5) x completeness quintile x year cells
sw["Cq"] = np.ceil(sw.comp_rank * 5).clip(1, 5)
c = sw.groupby(["feasibility", "Cq", "year"]).w.sum().unstack(fill_value=0).stack().rename("N").reset_index()
c["Fc"], c["Cc"] = c.feasibility - 3, c.Cq - 3
for t in (2024, 2025, 2026):
    c[f"F_x_{t}"] = c.Fc * (c.year == t)
    c[f"C_x_{t}"] = c.Cc * (c.year == t)
    c[f"FC_x_{t}"] = c.Fc * c.Cc * (c.year == t)
terms = " + ".join(f"{k}_x_{t}" for k in ("F", "C", "FC") for t in (2024, 2025, 2026))
m = smf.glm(f"N ~ C(feasibility):C(Cq) + C(year) + {terms}", c,
            family=sm.families.Poisson()).fit(cov_type="HC1")
print("\n  PPML, feasibility x completeness-quintile x year cells (both centred at 3)")
print("  prediction: FC_x_2026 < 0, i.e. the feasibility gradient is steeper for complete specs")
print(m.summary2().tables[1].filter(regex="_x_", axis=0).iloc[:, [0, 1, 3]].round(3))

print("\n  check: human-drafted posts only (ai_drafted == 1), raw completeness >= 3")
h = sw[sw.ai_drafted == 1].assign(C_raw=lambda x: x.completeness >= 3)
hv = h.assign(cell=np.where(h.F_hi, "F hi", "F lo") + np.where(h.C_raw, ", C hi", ", C lo")) \
    .pivot_table(index="cell", columns="year", values="w", aggfunc="sum")
print((hv.div(hv[2023], axis=0) * 100).round(0))
print("  posts:", h.groupby("year").size().to_dict())

print("\n  hourly share by cell and year")
print(cell.pivot_table(index="cell", columns="year", values="hourly", aggfunc="mean").round(2))
m = smf.ols("hourly ~ C(task_type) + C(year) + F_hi*C_hi", sw).fit(cov_type="HC1")
print("\n  hourly ~ F_hi x C_hi + task type FE + year FE (pooled years)")
print(m.summary2().tables[1].filter(regex="F_hi|C_hi", axis=0).iloc[:, [0, 1, 3]].round(3))

sw.rename_axis("id").reset_index().to_json(data / "analysis_posts.jsonl", orient="records", lines=True)


# The SEs above treat cells as independent draws. The noise is really in which
# posts were sampled, so bootstrap posts within each month and refit.
def key_coefs(df):
    out = {}
    v = df.groupby(["feasibility", "year"]).w.sum().unstack(fill_value=0).stack().rename("N").reset_index()
    for t in (2024, 2025, 2026):
        v[f"F_x_{t}"] = v.feasibility * (v.year == t)
    f = smf.glm("N ~ C(feasibility) + C(year) + F_x_2024 + F_x_2025 + F_x_2026", v,
                family=sm.families.Poisson()).fit()
    out |= {f"vol F x {t}": f.params[f"F_x_{t}"] for t in (2024, 2025, 2026)}
    c = df.groupby(["feasibility", "Cq", "year"]).w.sum().unstack(fill_value=0).stack().rename("N").reset_index()
    c["Fc"], c["Cc"] = c.feasibility - 3, c.Cq - 3
    for t in (2024, 2025, 2026):
        c[f"F_x_{t}"], c[f"C_x_{t}"] = c.Fc * (c.year == t), c.Cc * (c.year == t)
        c[f"FC_x_{t}"] = c.Fc * c.Cc * (c.year == t)
    terms = " + ".join(f"{k}_x_{t}" for k in ("F", "C", "FC") for t in (2024, 2025, 2026))
    g = smf.glm(f"N ~ C(feasibility):C(Cq) + C(year) + {terms}", c, family=sm.families.Poisson()).fit()
    out |= {f"vol FxC x {t}": g.params[f"FC_x_{t}"] for t in (2024, 2025, 2026)}
    return out


rng = np.random.default_rng(1)
point = key_coefs(sw)
draws = []
for _ in range(200):
    b = pd.concat(x.iloc[rng.integers(0, len(x), len(x))] for _, x in sw.groupby("year"))
    draws.append(key_coefs(b))
draws = pd.DataFrame(draws)
print("\n== Bootstrap over posts (200 draws, resampled within month) ==")
boot = pd.DataFrame({"coef": pd.Series(point), "boot_se": draws.std(),
                     "ci_lo": draws.quantile(0.025), "ci_hi": draws.quantile(0.975)})
print(boot.round(3))
boot.to_csv(data / "boot.csv")
