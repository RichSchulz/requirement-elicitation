"""Freelancer panel: do South Asian freelancers move to less contractible work, or just do less?

Panel: 1,200 freelancers who bid on sampled software posts in June 2023, half
from South Asia (panel.json, fetch_freelancers.py). Since they were picked for
being active in mid-2023, 2023 is high for everyone by construction; compare
the two groups, not a group's level across years.

1. Volume: completed jobs (reviews received) per freelancer and year, from the
   review refetch. Poisson with freelancer fixed effects, year effects by group,
   ref 2023. 2026 runs to the pull date and is scaled to a full year.
2. Mix: the jobs' contractibility (freelancers/contract.jsonl, a sample of at most
   four jobs per freelancer and year, weighted back to all their jobs). Linear
   models with freelancer fixed effects, year effects by group, ref 2023.

    python freelancer/analyze_freelancers.py
"""

import json
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
D = "data/freelancer/"
SOUTH_ASIA = {"India", "Pakistan", "Bangladesh", "Sri Lanka", "Nepal"}
YEARS = list(range(2019, 2027))


def year_effects(m, prefix):
    ks = [k for k in m.params.index if k.startswith(prefix)]
    return pd.DataFrame({"coef": m.params[ks], "se": m.bse[ks]})


def main():
    panel = json.load(open(D + "freelancers/panel.json"))
    sa = {int(u): c in SOUTH_ASIA for u, c in panel["country_then"].items()}
    r = pd.read_json(D + "reviews/freelancers.jsonl", lines=True)
    r = r[(r.role == "freelancer") & r.to_user_id.isin(sa)].drop_duplicates("project_id")
    r["year"] = pd.to_datetime(r.time_submitted, unit="s").dt.year
    last = pd.to_datetime(r.time_submitted.max(), unit="s")
    scale26 = 12 / (last.month - 1 + last.day / 31)

    # 1. volume
    n = r[r.year.isin(YEARS)].groupby(["to_user_id", "year"]).size().unstack(fill_value=0) \
        .reindex(columns=YEARS, fill_value=0).reindex(list(sa), fill_value=0).stack().rename("n").reset_index()
    n["sa"] = n.to_user_id.map(sa).astype(int)
    n["n"] = n.n.astype(float)
    n.loc[n.year == 2026, "n"] *= scale26
    print(f"{len(sa):,} panel freelancers ({sum(sa.values())} South Asian); jobs to {last:%b %Y}, "
          f"2026 scaled by {scale26:.2f}\n")
    print("== Completed jobs per freelancer and year ==")
    print(n.pivot_table(index="sa", columns="year", values="n").round(2).rename(index={0: "other", 1: "South Asia"})
          .to_string(), "\n")
    n = n[n.groupby("to_user_id").n.transform("sum") > 0]
    for y in YEARS:
        if y != 2023:
            n[f"sa_{y}"] = n.sa * (n.year == y)
    m = smf.glm("n ~ C(to_user_id) + C(year) + " + " + ".join(f"sa_{y}" for y in YEARS if y != 2023), n,
                family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(n.to_user_id)[0]})
    print("== Poisson, freelancer FE: South Asia x year, ref 2023 (log points, SE) ==")
    e = year_effects(m, "sa_")
    print((e.coef.round(3).astype(str) + " (" + e.se.round(3).astype(str) + ")").to_string(), "\n")
    e.to_csv(D + "freelancers/volume_sa.csv")

    # 2. mix of jobs
    try:
        c = pd.read_json(D + "freelancers/contract.jsonl", lines=True).drop_duplicates("id")
        jobs = pd.read_json(D + "freelancers/jobs.jsonl", lines=True).drop_duplicates("id")
    except (FileNotFoundError, ValueError):
        print("no contract scores for panel jobs yet")
        return
    x = c.drop(columns=["month"]).merge(jobs[["id", "freelancer_id", "month"]], on="id")
    x = x[x.freelancer_id.isin(sa)]
    x["year"] = x.month.str[:4].astype(int)
    x["sa"] = x.freelancer_id.map(sa).astype(int)
    x["w"] = x.cell_n / x.groupby(["freelancer_id", "year"]).id.transform("size")
    x["software"] = (~x.task_type.isin(["non_software", "other"])).astype(int)
    x["low_c"] = (x.contractibility <= 2).astype(int)
    x["effort_n"] = x.effort.map({"under_4h": 1, "4_16h": 2, "16_80h": 3, "over_80h": 4})
    print(f"== Mix of jobs: {len(x):,} scored jobs of {x.freelancer_id.nunique():,} freelancers (weighted means) ==")
    cols = ["software", "contractibility", "low_c", "open_space", "effort_n"]
    print(x.groupby(["sa", "year"]).apply(lambda g: pd.Series(np.average(g[cols], weights=g.w, axis=0), cols))
          .round(3).unstack(0).to_string(), "\n")
    ys = sorted(x.year.unique())
    for y in ys:
        if y != 2023:
            x[f"sa_{y}"] = x.sa * (x.year == y)
    rows = {}
    for out in ["contractibility", "low_c", "open_space", "effort_n", "software"]:
        m = smf.wls(f"{out} ~ C(freelancer_id) + C(year) + " + " + ".join(f"sa_{y}" for y in ys if y != 2023), x,
                    weights=x.w).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(x.freelancer_id)[0]})
        e = year_effects(m, "sa_")
        rows[out] = e.coef.round(3).astype(str) + " (" + e.se.round(3).astype(str) + ")"
    print("== Freelancer FE: South Asia x year, ref 2023 (SE) ==")
    print(pd.DataFrame(rows).to_string(), "\n")


if __name__ == "__main__":
    main()
