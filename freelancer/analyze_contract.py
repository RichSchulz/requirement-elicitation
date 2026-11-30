"""Does the decline in software posts load on contractibility, holding feasibility and size fixed?

Inputs: monthly/contract.jsonl and clients/contract.jsonl (score_contract.py),
monthly/scores_text.jsonl and clients/scores_text.jsonl (score_exposure.py, for
feasibility and the AI-drafted flag). Runs on whatever is scored so far.

1. Monthly sample, software posts: estimated posts on cells of contractibility
   x feasibility x effort x half-year, PPML, one coefficient per contractibility
   point and half-year (ref. 2023). Specs add feasibility x half-year and effort
   x half-year fixed effects, so contractibility has to explain what feasibility
   and size do not. The same for the other measures (open space, spec ex ante,
   verifiable).
2. Placebo: non-software posts of the monthly sample, same test.
3. Within client: contractibility of the same client's software hires, year
   effects with client fixed effects, with and without feasibility and effort
   fixed effects.

    python freelancer/analyze_contract.py      # tables to stdout, CSVs to monthly/ and clients/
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
REF = ["2023a", "2023b"]
EFFORT = {"under_4h": 1, "4_16h": 2, "16_80h": 3, "over_80h": 4}
ITER = {"one": 1, "two_three": 2, "four_plus": 3}


def monthly():
    """Scored monthly posts with sampling weights (estimated posts each one stands for)."""
    p = pd.read_json(D + "monthly/projects.jsonl", lines=True)
    cov = pd.DataFrame(json.load(open(D + "monthly/coverage.json"))).set_index("month")
    p["w"] = p.month.map((cov.id_hi - cov.id_lo) / cov.ids_drawn)
    old = pd.read_json(D + "monthly/scores_text.jsonl", lines=True).drop_duplicates("id")
    c = pd.read_json(D + "monthly/contract.jsonl", lines=True).drop_duplicates("id")
    x = c.drop(columns=["month"]).merge(p[["id", "month", "w", "type"]], on="id") \
        .merge(old[["id", "feasibility", "completeness", "ai_drafted", "task_type"]], on="id", suffixes=("", "_old"))
    # each set stands for its whole stratum in the month: software posts, or the month's non-software posts
    n_sw = p.merge(old.drop(columns=["month"]), on="id").query("task_type not in ['non_software', 'other']").groupby("month").size()
    n_ns = x[x.set == "placebo"].groupby("month").placebo_n_month.first()
    got = x.groupby(["set", "month"]).size()
    want = pd.concat({"software": n_sw, "placebo": n_ns}, names=["set", "month"])
    x = x.merge((want / got).rename("scale").reset_index(), on=["set", "month"])
    x["w"] = x.w * x.scale
    return prep(x)


def prep(x):
    x["effort_n"] = x.effort.map(EFFORT)
    x["iter_n"] = x.iterations.map(ITER)
    x["year"] = x.month.str[:4].astype(int)
    x["half"] = x.month.str[:4] + np.where(x.month.str[5:7].astype(int) <= 6, "a", "b")
    x["open_g"] = pd.cut(x.open_space, [-1, 3, 7, 100], labels=[1, 2, 3]).astype(int)  # 3 = most left open
    x["contr"] = x.contractibility
    return x


def es(d, k, controls=(), min_half=None):
    """PPML of estimated posts on k x controls x half cells; slope of k per half-year, ref 2023."""
    if min_half:
        d = d[d.half >= min_half]
    keys = [k, *controls]
    grid = pd.MultiIndex.from_product([sorted(d[c].unique()) for c in keys] + [sorted(d.half.unique())],
                                      names=keys + ["half"])
    c = d.groupby(keys + ["half"]).w.sum().reindex(grid, fill_value=0).rename("N").reset_index()
    cell = c.groupby(keys).N.transform("sum") > 0
    c = c[cell]
    for f in controls:  # a control level that is empty in some half-year cannot be fitted
        c = c[c.groupby([f, "half"]).N.transform("sum") > 0]
    hs = [h for h in sorted(c.half.unique()) if h not in REF]
    for h in hs:
        c[f"K_{h}"] = c[k] * (c.half == h)
    fe = " + ".join([f"C({k})" + "".join(f":C({f})" for f in controls)] +
                    [f"C({f}):C(half)" for f in controls] + ([] if controls else ["C(half)"]))
    try:
        m = smf.glm(f"N ~ {fe} + " + " + ".join(f"K_{h}" for h in hs), c, family=sm.families.Poisson()).fit()
    except ValueError as e:  # too few posts for the cells (a pilot); report, don't stop
        print(f"  {k} | {', '.join(controls)}: {e}")
        return pd.DataFrame({"coef": np.nan, "se": np.nan}, index=hs)
    disp = np.sqrt(m.pearson_chi2 / m.df_resid)
    return pd.DataFrame({"coef": m.params.filter(like="K_"), "se": m.bse.filter(like="K_") * disp}) \
        .rename(index=lambda s: s[2:])


def table(rows):
    t = pd.DataFrame({k: v.coef.round(3).astype(str) + " (" + v.se.round(3).astype(str) + ")"
                      for k, v in rows.items()}).T
    print(t.to_string(), "\n")
    return pd.concat(rows, names=["spec", "half"]).reset_index()


def within_client(y, d, fe=""):
    m = smf.ols(f"{y} ~ C(year, Treatment(2023)) + C(owner_id){fe}", d).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d.owner_id)[0]})
    ks = [k for k in m.params.index if k.startswith("C(year")]
    return pd.DataFrame({"coef": m.params[ks], "se": m.bse[ks]}).rename(index=lambda s: s.split("T.")[1][:-1])


def main():
    x = monthly()
    sw, pl = x[x.set == "software"].copy(), x[x.set == "placebo"].copy()
    print(f"monthly: {len(sw):,} software and {len(pl):,} placebo posts scored\n")

    print("== Software posts: weighted means by year ==")
    cols = ["contractibility", "spec_ex_ante", "verifiable", "iter_n", "open_space", "settled_share", "effort_n",
            "feasibility"]
    print(sw.groupby("year").apply(lambda g: pd.Series(np.average(g[cols], weights=g.w, axis=0), cols))
          .round(2).T.to_string(), "\n")
    print("== Correlations (software posts) ==")
    print(sw[cols + ["completeness"]].corr().round(2).to_string(), "\n")

    print("== Software posts per month by contractibility, 2023 = 100 ==")
    sw["Cg"] = pd.cut(sw.contr, [0, 2, 3, 5], labels=["C1-2", "C3", "C4-5"])
    v = sw.pivot_table(index="Cg", columns="year", values="w", aggfunc="sum", observed=False)
    v = v.div(sw.groupby("year").month.nunique(), axis=1)
    print((v.div(v[2023], axis=0) * 100).round(0).to_string(), "\n")

    print("== PPML per contractibility point, software posts, ref 2023 (SE) ==")
    hum = sw[sw.ai_drafted == 1]
    out = table({
        "C": es(sw, "contr"),
        "C | feasibility": es(sw, "contr", ["feasibility"]),
        "C | effort": es(sw, "contr", ["effort_n"]),
        "C | feasibility, effort": es(sw, "contr", ["feasibility", "effort_n"]),
        "C | feasibility, effort, human-drafted": es(hum, "contr", ["feasibility", "effort_n"]),
        "feasibility": es(sw, "feasibility"),
        "feasibility | C, effort": es(sw, "feasibility", ["contr", "effort_n"]),
    })
    out.to_csv(D + "monthly/es_contract.csv", index=False)

    print("== PPML, other measures, holding feasibility and effort fixed ==")
    table({
        "open space group (3 = most open)": es(sw, "open_g", ["feasibility", "effort_n"]),
        "spec ex ante": es(sw, "spec_ex_ante", ["feasibility", "effort_n"]),
        "verifiable": es(sw, "verifiable", ["feasibility", "effort_n"]),
        "iterations": es(sw, "iter_n", ["feasibility", "effort_n"]),
    }).to_csv(D + "monthly/es_contract_measures.csv", index=False)

    if len(pl) > 500:
        print("== Placebo: non-software posts, PPML per contractibility point ==")
        table({
            "placebo C": es(pl, "contr"),
            "placebo C | effort": es(pl, "contr", ["effort_n"]),
        }).to_csv(D + "monthly/es_contract_placebo.csv", index=False)

    try:
        h = pd.read_json(D + "clients/projects.jsonl", lines=True).drop_duplicates("id")
        cc = pd.read_json(D + "clients/contract.jsonl", lines=True).drop_duplicates("id")
    except (FileNotFoundError, ValueError):
        return
    old = pd.read_json(D + "clients/scores_text.jsonl", lines=True).drop_duplicates("id")
    c = prep(cc.drop(columns=["month"]).merge(h[["id", "owner_id", "month"]], on="id")
             .merge(old[["id", "feasibility", "ai_drafted"]], on="id"))
    both = c.groupby("owner_id").year.agg(lambda y: (y <= 2023).any() and (y >= 2024).any())
    c = c[c.owner_id.isin(both[both].index)]
    print(f"== Within client: {len(c):,} software hires of {c.owner_id.nunique():,} clients, year effects, "
          f"ref 2023 ==")
    out = table({
        "contractibility": within_client("contr", c),
        "contractibility | feasibility, effort": within_client("contr", c, " + C(feasibility) + C(effort_n)"),
        "open space": within_client("open_space", c),
        "open space | feasibility, effort": within_client("open_space", c, " + C(feasibility) + C(effort_n)"),
        "effort": within_client("effort_n", c),
        "feasibility": within_client("feasibility", c),
    })
    out.to_csv(D + "clients/client_contract.csv", index=False)


if __name__ == "__main__":
    main()
