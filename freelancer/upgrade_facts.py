"""Hiring and payment on software posts with the Recruiter upgrade and on direct-hire posts.

Recruiter: Freelancer staff help the client write the brief and shortlist bidders (fetch_upgrades.py).
Same one sample as paper/figure.py: software posts, January 2022 to June 2026.

    python freelancer/upgrade_facts.py
"""

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
D = "data/freelancer/monthly/"
SOFTWARE = {"Websites, IT & Software", "Mobile Phones & Computing"}


def main():
    p = pd.read_json(D + "projects.jsonl", lines=True)
    p = p[p.categories.apply(lambda c: bool(SOFTWARE & set(c or []))) & p.month.between("2022-01", "2026-06")]
    u = pd.read_json(D + "upgrades.jsonl", lines=True).drop_duplicates("id")
    u["recruiter"] = u.upgrades.apply(lambda l: "recruiter" in l)
    p = p.drop_duplicates("id").merge(u, on="id")
    p["year"] = p.month.str[:4]
    p["bud"] = pd.qcut(np.log1p(p.budget_max_usd.fillna(0)).rank(method="first"), 10, labels=False)
    p["grp"] = np.select([p.hireme, p.recruiter], ["direct hire", "recruiter"], "open post")
    print(f"{len(p):,} software posts with flags")
    print("share by year:\n", p.groupby("year")[["recruiter", "hireme"]].mean().round(3).T.to_string())
    print("median budget, USD:", p.groupby("grp").budget_max_usd.median().to_dict())

    b = pd.read_json(D + "bids.jsonl", lines=True)
    done = {int(l) for l in open(D + "bids_done.txt") if l.strip()}
    bp = p[p.id.isin(done)]
    b = b[b.project_id.isin(bp.id) & (b.retracted != True)]
    g = b.groupby("project_id").award_status
    st = pd.DataFrame({"hired": g.agg(lambda s: (s == "awarded").any()),
                       "offer": g.agg(lambda s: s.isin(["awarded", "revoked", "rejected", "canceled"]).any()),
                       "bids": g.size()})
    h = bp.merge(st, left_on="id", right_index=True, how="left").fillna({"hired": False, "offer": False, "bids": 0})
    print("\nposts in the bid sample:\n", h.groupby("grp").agg(posts=("id", "size"), hired=("hired", "mean"),
                                                                offer=("offer", "mean"),
                                                                median_bids=("bids", "median")).round(3).to_string())
    o = h[~h.hireme].assign(hired=lambda d: d.hired.astype(float), rec=lambda d: d.recruiter.astype(float))
    m = smf.ols("hired ~ rec + C(bud) + C(year) + C(type)", o).fit(cov_type="HC1")
    print(f"open posts, recruiter vs. not, budget decile, year, type fixed: hired {m.params.rec:+.3f} ({m.bse.rec:.3f})")

    rev = pd.read_json(D + "reviews.jsonl", lines=True).drop_duplicates("id")
    j = rev.merge(p[["id", "type", "grp", "recruiter", "hireme", "bud", "year"]].rename(columns={"id": "project_id"}),
                  on="project_id")
    j = j[(j.type == "fixed") & (j.bid_amount > 0) & j.paid_amount.notna()]
    r = j.paid_amount / j.bid_amount
    j["cls"] = pd.cut(r, [-1, 0.001, 0.95, 1.05, 2, np.inf], labels=["nothing", "less", "agreed", "more<=2x", "more>2x"])
    j["agreed"] = r.between(0.95, 1.05).astype(float)
    j["short"] = (r < 0.95).astype(float)
    j["incomplete"] = (j.review_project_status != "complete").astype(float)
    print("\nreviewed fixed-price jobs, paid vs. agreed bid:")
    print(pd.crosstab(j.grp, j.cls, normalize="index").round(3).assign(jobs=j.grp.value_counts()).to_string())
    print("marked incomplete:", j.groupby("grp").incomplete.mean().round(3).to_dict())
    o = j[~j.hireme].assign(rec=lambda d: d.recruiter.astype(float))
    for y in ["agreed", "short", "incomplete"]:
        m = smf.ols(f"{y} ~ rec + C(bud) + C(year)", o).fit(cov_type="cluster", cov_kwds={"groups": o.project_id})
        print(f"  {y}, recruiter vs. open post, budget decile and year fixed: {m.params.rec:+.3f} ({m.bse.rec:.3f})")


if __name__ == "__main__":
    main()
