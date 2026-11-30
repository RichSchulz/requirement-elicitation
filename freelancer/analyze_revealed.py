"""Contractibility as revealed by contracts rather than read from post text.

Post text changed in 2025 (longer, AI-written posts), which moves any text-based
measure. Two measures the client chooses or that happen after hiring:

- hourly: the client posts the job hourly rather than fixed-price, the usual
  sign that the work cannot be specified in advance.
- scope growth: on a fixed-price hire, the client ends up paying more than 5%
  above the accepted bid (paid_amount / bid_amount in the client's review),
  i.e. work was added after the contract was set.

1. Validation, client hires up to mid-2025: do the text measures (contractibility,
   feasibility, effort) predict hourly contracts and scope growth? Client and
   year fixed effects.
2. Monthly sample, software posts: PPML of hourly vs. fixed posts by half-year,
   holding feasibility and effort fixed (does hourly work hold up better?), and
   the feasibility gradient within fixed-price and within hourly posts.
3. Within client: the same clients' software hires, year effects (ref. 2023) for
   hourly and scope growth, with and without feasibility and effort fixed effects.

    python freelancer/analyze_revealed.py
"""

import warnings

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm

from analyze_contract import es, monthly, prep, table

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
D = "data/freelancer/"


def fe_ols(f, d, g="owner_id"):
    """OLS with fixed effects for g absorbed (within transformation), SEs clustered by g."""
    y, X = patsy.dmatrices(f, d, return_type="dataframe")
    grp = d.loc[y.index, g]
    X = X.drop(columns="Intercept")
    y, X = y - y.groupby(grp).transform("mean"), X - X.groupby(grp).transform("mean")
    X = X.loc[:, X.abs().sum() > 1e-9]
    return sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(grp)[0]})


def years(m):
    ks = [k for k in m.params.index if k.startswith("C(year")]
    return pd.DataFrame({"coef": m.params[ks], "se": m.bse[ks]}).rename(index=lambda s: s.split("T.")[1][:-1])


def client_hires():
    h = pd.read_json(D + "clients/projects.jsonl", lines=True).drop_duplicates("id")
    old = pd.read_json(D + "clients/scores_text.jsonl", lines=True).drop_duplicates("id")
    cc = pd.read_json(D + "clients/contract.jsonl", lines=True).drop_duplicates("id")
    r = pd.read_json(D + "reviews/clients.jsonl", lines=True)
    r = r[r.role == "freelancer"].drop_duplicates("project_id")
    c = prep(cc.drop(columns=["month"]).merge(h[["id", "owner_id", "month", "type"]], on="id")
             .merge(old[["id", "feasibility", "ai_drafted"]], on="id")
             .merge(r[["project_id", "bid_amount", "paid_amount"]].rename(columns={"project_id": "id"}), on="id",
                    how="left"))
    c["hourly"] = (c.type == "hourly").astype(int)
    ok = (c.type == "fixed") & (c.bid_amount > 0) & c.paid_amount.notna()
    c["growth"] = np.where(ok, (c.paid_amount > 1.05 * c.bid_amount).astype(float), np.nan)
    c["lratio"] = np.where(ok & (c.paid_amount > 0), np.log((c.paid_amount / c.bid_amount).clip(0.1, 20)), np.nan)
    return c


def main():
    c = client_hires()
    print(f"client panel: {len(c):,} scored software hires, {c.hourly.mean():.1%} hourly; "
          f"{c.growth.notna().sum():,} fixed-price with paid and bid, {c.growth.mean():.1%} with scope growth\n")

    print("== 1. Validation (hires to June 2025): text measures predict contract choices? client + year FE ==")
    v = c[c.month < "2025-07"]
    res = {}
    for y in ["hourly", "growth", "lratio"]:
        for lab, rhs in [("contractibility", "contractibility"),
                         ("+ feasibility, effort", "contractibility + feasibility + effort_n"),
                         ("open space", "open_space")]:
            d = v.dropna(subset=[y])
            m = fe_ols(f"{y} ~ {rhs} + C(year)", d)
            res[(y, lab)] = {k: f"{m.params[k]:+.3f} ({m.bse[k]:.3f})" for k in
                             ["contractibility", "feasibility", "effort_n", "open_space"] if k in m.params} \
                | {"mean": f"{d[y].mean():.3f}", "N": f"{int(m.nobs):,}"}
    print(pd.DataFrame(res).fillna("").to_string(), "\n")

    print("== 2. Monthly software posts: PPML, hourly vs. fixed by half-year, ref 2023 ==")
    x = monthly()
    sw = x[x.set == "software"].copy()
    sw["hourly"] = (sw.type == "hourly").astype(int)
    out = table({
        "hourly": es(sw, "hourly"),
        "hourly | feasibility": es(sw, "hourly", ["feasibility"]),
        "hourly | feasibility, effort": es(sw, "hourly", ["feasibility", "effort_n"]),
        "feasibility, fixed-price posts": es(sw[sw.hourly == 0], "feasibility"),
        "feasibility, hourly posts": es(sw[sw.hourly == 1], "feasibility"),
        "feasibility | effort, fixed-price": es(sw[sw.hourly == 0], "feasibility", ["effort_n"]),
        "feasibility | effort, hourly": es(sw[sw.hourly == 1], "feasibility", ["effort_n"]),
    })
    out.to_csv(D + "monthly/es_hourly.csv", index=False)

    print("== 2b. Hourly share by quarter, software vs. non-software posts (weighted, all monthly posts) ==")
    p = pd.read_json(D + "monthly/projects.jsonl", lines=True)
    tt = pd.read_json(D + "monthly/scores_text.jsonl", lines=True).drop_duplicates("id")[["id", "task_type"]]
    cov = pd.read_json(D + "monthly/coverage.json").set_index("month")
    p["w"] = p.month.map((cov.id_hi - cov.id_lo) / cov.ids_drawn)
    a = p.merge(tt, on="id")
    a = a[a.task_type != "other"]
    a["software"] = (a.task_type != "non_software").astype(int)
    a["hourly"] = (a.type == "hourly").astype(int)
    a["q"] = a.month.str[:4] + "q" + ((a.month.str[5:7].astype(int) - 1) // 3 + 1).astype(str)
    sh = a.groupby(["q", "software"]).apply(lambda g: np.average(g.hourly, weights=g.w)).unstack()
    sh.columns = ["not software", "software"]
    sh.to_csv(D + "monthly/hourly_share.csv")
    print(sh.round(3).T.to_string(), "\n")
    for cut in ["2024-01", "2025-07"]:
        a["post"] = (a.month >= cut).astype(int)
        m = sm.WLS.from_formula("hourly ~ software * post + C(q)", a, weights=a.w).fit(cov_type="HC1")
        print(f"software x (from {cut}): {m.params['software:post']:+.3f} ({m.bse['software:post']:.3f}), "
              f"software hourly share before {np.average(a.hourly[(a.software == 1) & (a.post == 0)], weights=a.w[(a.software == 1) & (a.post == 0)]):.3f}")
    print()

    both = c.groupby("owner_id").year.agg(lambda y: (y <= 2023).any() and (y >= 2024).any())
    w = c[c.owner_id.isin(both[both].index)]
    print(f"== 3. Within client: {len(w):,} software hires of {w.owner_id.nunique():,} clients, year effects, "
          f"ref 2023 ==")
    ctrl = " + C(feasibility) + C(effort_n)"
    rows = {}
    for y in ["hourly", "growth", "lratio"]:
        d = w.dropna(subset=[y])
        rows[y] = years(fe_ols(f"{y} ~ C(year, Treatment(2023))", d))
        rows[y + " | feasibility, effort"] = years(fe_ols(f"{y} ~ C(year, Treatment(2023))" + ctrl, d))
    out = table(rows)
    out.to_csv(D + "clients/client_revealed.csv", index=False)


if __name__ == "__main__":
    main()
