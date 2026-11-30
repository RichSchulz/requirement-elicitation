"""Specification incompleteness (open_space) and Recruiter mechanism checks for Section 2 and Appendix A.

Self-contained script using Freelancer.com data in data/freelancer/:
  - monthly/projects.jsonl, monthly/scores_text.jsonl, monthly/contract.jsonl,
    monthly/contract_retest.jsonl, monthly/bids.jsonl, monthly/bids_done.txt,
    monthly/reviews.jsonl, monthly/upgrades.jsonl
  - clients/projects.jsonl, clients/scores_text.jsonl, clients/contract.jsonl,
    reviews/clients.jsonl

Writes fig_open_space.pdf next to this file and prints all statistics and regression
tables reported in Section 2 and Appendix A of main.tex.

    python3 paper/open_space.py
"""

import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

HERE = Path(__file__).parent
D = HERE.parent / "data/freelancer"
if not D.exists():
    D = HERE.parent.parent / "PunjabJobs/data/freelancer"

CUT = "2025-07"  # before mid-2025 platform-assisted AI drafting changed post texts
EFFORT = {"under_4h": 1, "4_16h": 2, "16_80h": 3, "over_80h": 4}
BINS = [-1, 5, 9, 100]
BIN_LABELS = ["Low\n(0–5)", "Medium\n(6–9)", "High\n(10+)"]
BIN_PLAIN = ["Low (0-5)", "Medium (6-9)", "High (10+)"]

GROUPS = [
    ("integrations & payments", r"integrat|\bapi\b|payment|gateway|third.party|sync|login|auth|sign.?in"),
    ("look & design", r"design|visual|look|style|colou?r|theme|layout|brand|\bui\b|\bux\b|logo|font"),
    ("platform & tech", r"platform|cms|stack|framework|language|version|technolog|hosting|server|domain|android|\bios\b|"
                        r"device|wordpress|shopify|database|browser"),
    ("content & data", r"content|copy|text|image|photo|data|field|product|catalog|record|input|source"),
    ("delivery & acceptance", r"accept|done|test|deliver|handover|document|support|maintenance|training|format|"
                              r"timeline|milestone"),
    ("scope & features", r""),
]


def classify_decision(text):
    for name, pat in GROUPS:
        if re.search(pat, text, re.I):
            return name
    return "scope & features"


def fe_ols(formula, df, group_col):
    """OLS absorbing fixed effects for group_col, SEs clustered by group_col."""
    y, X = patsy.dmatrices(formula, df, return_type="dataframe")
    grp = df.loc[y.index, group_col]
    X = X.drop(columns="Intercept")
    y = y - y.groupby(grp).transform("mean")
    X = X - X.groupby(grp).transform("mean")
    X = X.loc[:, X.abs().sum() > 1e-9]
    return sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(grp)[0]})


def load_monthly_scored():
    p = pd.read_json(D / "monthly/projects.jsonl", lines=True).drop_duplicates("id")
    old = pd.read_json(D / "monthly/scores_text.jsonl", lines=True).drop_duplicates("id")
    c = pd.read_json(D / "monthly/contract.jsonl", lines=True).drop_duplicates("id")
    sw = (
        c[c.set == "software"]
        .drop(columns=["month"])
        .merge(p[["id", "month", "type", "budget_max_usd", "description"]], on="id")
        .merge(old[["id", "feasibility", "completeness", "ai_drafted", "task_type"]], on="id", suffixes=("", "_old"))
    )
    sw = sw[sw.month < CUT].copy()
    sw["tt"] = sw["task_type_old"]
    sw["effort_n"] = sw["effort"].map(EFFORT)
    sw["half"] = sw.month.str[:4] + np.where(sw.month.str[5:7].astype(int) <= 6, "a", "b")
    sw["bud"] = pd.qcut(np.log1p(sw.budget_max_usd.fillna(0)).rank(method="first"), 10, labels=False)
    sw["log_len"] = np.log1p(sw.description.fillna("").str.len())
    sw["bin"] = pd.cut(sw.open_space, BINS, labels=BIN_PLAIN)
    return sw


def load_client_panel():
    h = pd.read_json(D / "clients/projects.jsonl", lines=True).drop_duplicates("id")
    old = pd.read_json(D / "clients/scores_text.jsonl", lines=True).drop_duplicates("id")
    cc = pd.read_json(D / "clients/contract.jsonl", lines=True).drop_duplicates("id")
    r = pd.read_json(D / "reviews/clients.jsonl", lines=True)
    r = r[r.role == "freelancer"].drop_duplicates("project_id")
    r["incomplete"] = (r.review_project_status != "complete").astype(float)
    c = (
        cc.drop(columns=["month"])
        .merge(h[["id", "owner_id", "month", "type", "description"]], on="id")
        .merge(old[["id", "feasibility", "ai_drafted"]], on="id")
        .merge(
            r[["project_id", "bid_amount", "paid_amount", "incomplete"]].rename(columns={"project_id": "id"}),
            on="id",
            how="left",
        )
    )
    c = c[c.month < CUT].copy()
    c["effort_n"] = c["effort"].map(EFFORT)
    c["year"] = c.month.str[:4].astype(int)
    c["log_len"] = np.log1p(c.description.fillna("").str.len())
    c["bin"] = pd.cut(c.open_space, BINS, labels=BIN_PLAIN)
    ok = (c.type == "fixed") & (c.bid_amount > 0) & c.paid_amount.notna()
    c["fixed_ok"] = ok
    ratio = c.paid_amount / c.bid_amount
    c["short"] = np.where(ok, (ratio < 0.95).astype(float), np.nan)
    c["agreed"] = np.where(ok, ratio.between(0.95, 1.05).astype(float), np.nan)
    c["more"] = np.where(ok, (ratio > 1.05).astype(float), np.nan)
    return c


def main():
    sw = load_monthly_scored()
    retest = pd.read_json(D / "monthly/contract_retest.jsonl", lines=True).drop_duplicates("id")
    rt = sw[["id", "open_space"]].merge(retest[["id", "open_space"]], on="id", suffixes=("_1", "_2"))
    # also check full retest including post-cut posts
    c_all = pd.read_json(D / "monthly/contract.jsonl", lines=True).drop_duplicates("id")
    rt_all = c_all[c_all.set == "software"][["id", "open_space"]].merge(
        retest[["id", "open_space"]], on="id", suffixes=("_1", "_2")
    )

    print("=" * 90)
    print("1. MONTHLY SCORED SOFTWARE POSTS (Jan 2022 - Jun 2025)")
    print(f"Posts: {len(sw):,}; open_space mean={sw.open_space.mean():.2f}, SD={sw.open_space.std():.2f}, "
          f"median={sw.open_space.median():.1f}, IQR=[{sw.open_space.quantile(0.25):.0f}, {sw.open_space.quantile(0.75):.0f}]")
    print(f"Retest reliability: all software N={len(rt_all)} r={rt_all.open_space_1.corr(rt_all.open_space_2):.3f}; "
          f"pre-Jul 2025 N={len(rt)} r={rt.open_space_1.corr(rt.open_space_2):.3f}")
    print("Bin counts:", sw.bin.value_counts().reindex(BIN_PLAIN).to_dict())

    # 2. Hire rate on monthly bid subsample
    bids = pd.read_json(D / "monthly/bids.jsonl", lines=True)
    done = {int(l) for l in open(D / "monthly/bids_done.txt") if l.strip()}
    bids = bids[bids.project_id.isin(done) & (bids.retracted != True)]
    aw = bids.groupby("project_id").award_status.agg(lambda s: (s == "awarded").any()).astype(float).rename("hired")
    h = sw[sw.id.isin(done)].merge(aw.rename_axis("id").reset_index(), on="id", how="left").fillna({"hired": 0.0})

    hire_by_bin = h.groupby("bin").hired.agg(["count", "mean"]).reindex(BIN_PLAIN)
    print("\n" + "=" * 90)
    print(f"2. HIRE RATE BY SPECIFICATION INCOMPLETENESS (monthly bid sample, N={len(h):,})")
    print(hire_by_bin.round(3).to_string())

    k_med, k_hi = "C(bin)[T.Medium (6-9)]", "C(bin)[T.High (10+)]"
    m_h0 = smf.ols("hired ~ C(bin)", h).fit(cov_type="HC1")
    m_h1 = smf.ols("hired ~ C(bin) + C(tt) + C(effort_n) + C(bud) + C(half)", h).fit(cov_type="HC1")
    m_h2 = smf.ols("hired ~ C(bin) + C(spec_ex_ante) + log_len + C(tt) + C(effort_n) + C(bud) + C(half)", h).fit(cov_type="HC1")
    m_hlin0 = smf.ols("hired ~ open_space", h).fit(cov_type="HC1")
    m_hlin1 = smf.ols("hired ~ open_space + C(tt) + C(effort_n) + C(bud) + C(half)", h).fit(cov_type="HC1")
    m_hlin2 = smf.ols("hired ~ open_space + C(spec_ex_ante) + log_len + C(tt) + C(effort_n) + C(bud) + C(half)", h).fit(cov_type="HC1")
    print(f"  Raw bins:     Med={m_h0.params[k_med]:+.3f} ({m_h0.bse[k_med]:.3f}), "
          f"High={m_h0.params[k_hi]:+.3f} ({m_h0.bse[k_hi]:.3f}), R2={m_h0.rsquared:.3f}")
    print(f"  + controls:   Med={m_h1.params[k_med]:+.3f} ({m_h1.bse[k_med]:.3f}), "
          f"High={m_h1.params[k_hi]:+.3f} ({m_h1.bse[k_hi]:.3f}), R2={m_h1.rsquared:.3f}")
    print(f"  + spec + len: Med={m_h2.params[k_med]:+.3f} ({m_h2.bse[k_med]:.3f}), "
          f"High={m_h2.params[k_hi]:+.3f} ({m_h2.bse[k_hi]:.3f}), R2={m_h2.rsquared:.3f}")
    print(f"  Linear raw:   {m_hlin0.params['open_space']:+.4f} ({m_hlin0.bse['open_space']:.4f})")
    print(f"  Linear ctrl:  {m_hlin1.params['open_space']:+.4f} ({m_hlin1.bse['open_space']:.4f})")
    print(f"  Linear +s+l:  {m_hlin2.params['open_space']:+.4f} ({m_hlin2.bse['open_space']:.4f})")

    # 3. Ex-post contracting failure in client panel
    c = load_client_panel()
    cf = c[c.fixed_ok].copy()
    print("\n" + "=" * 90)
    print(f"3. CLIENT-PANEL FIXED-PRICE SOFTWARE HIRES (2019 - Jun 2025, N={len(cf):,}, "
          f"{cf.owner_id.nunique():,} clients)")
    cp_by_bin = cf.groupby("bin")[["short", "incomplete", "agreed", "more"]].mean().reindex(BIN_PLAIN)
    cp_by_bin["n"] = cf.groupby("bin").size().reindex(BIN_PLAIN)
    print(cp_by_bin.round(3).to_string())

    for y in ["short", "incomplete", "agreed"]:
        d = cf.dropna(subset=[y])
        m0 = smf.ols(f"{y} ~ C(bin)", d).fit(cov_type="cluster", cov_kwds={"groups": d.owner_id})
        m1 = fe_ols(f"{y} ~ C(bin) + C(task_type) + C(effort_n) + C(year)", d, "owner_id")
        m2 = fe_ols(f"{y} ~ C(bin) + C(spec_ex_ante) + log_len + C(task_type) + C(effort_n) + C(year)", d, "owner_id")
        ml1 = fe_ols(f"{y} ~ open_space + C(task_type) + C(effort_n) + C(year)", d, "owner_id")
        ml2 = fe_ols(f"{y} ~ open_space + C(spec_ex_ante) + log_len + C(task_type) + C(effort_n) + C(year)", d, "owner_id")
        print(f"  {y:10s} raw:           Med={m0.params[k_med]:+.3f} ({m0.bse[k_med]:.3f}), "
              f"High={m0.params[k_hi]:+.3f} ({m0.bse[k_hi]:.3f}), N={int(m0.nobs):,}")
        print(f"  {y:10s} client FE:     Med={m1.params[k_med]:+.3f} ({m1.bse[k_med]:.3f}), "
              f"High={m1.params[k_hi]:+.3f} ({m1.bse[k_hi]:.3f}) | "
              f"linear={ml1.params['open_space']:+.4f} ({ml1.bse['open_space']:.4f}), N={int(ml1.nobs):,}")
        print(f"  {y:10s} + spec + len:  Med={m2.params[k_med]:+.3f} ({m2.bse[k_med]:.3f}), "
              f"High={m2.params[k_hi]:+.3f} ({m2.bse[k_hi]:.3f}) | "
              f"linear={ml2.params['open_space']:+.4f} ({ml2.bse['open_space']:.4f}), N={int(ml2.nobs):,}")

    # 4. What posts leave open, overall and by task type
    rows = []
    for _, row in sw.iterrows():
        for dec in row.decisions:
            is_open = dec["settled"] != "yes" and dec["inferable"] == "no" and dec.get("options") != "one"
            rows.append({
                "id": row.id,
                "tt": row.tt,
                "group": classify_decision(dec["decision"]),
                "open": is_open,
                "high": dec["cost_if_wrong"] == "high",
            })
    dd = pd.DataFrame(rows)
    per_post = dd.groupby(["id", "tt", "group"]).open.any().unstack(fill_value=False)
    keep = ["new_website", "new_web_app", "new_mobile_app", "modify_existing", "integration_api", "scraping_automation"]
    cols = ["scope & features", "platform & tech", "content & data", "look & design",
            "integrations & payments", "delivery & acceptance"]
    tab4 = per_post.groupby("tt")[cols].mean().loc[keep].round(3)
    tab4.insert(0, "posts", per_post.groupby("tt").size().loc[keep])
    print("\n" + "=" * 90)
    print("4. SHARE OF POSTS LEAVING AT LEAST ONE DECISION OPEN (SCORE DEF), OVERALL AND BY TASK TYPE")
    print(f"Open decisions per post as in the score (not settled, not inferable, more than one option): "
          f"{sw.n_open.mean():.2f}; with high rework cost: {sw.n_open_high.mean():.2f}")
    print("Overall share across all scored posts:", per_post[cols].mean().round(3).to_dict())
    print(tab4.to_string())

    # 5. Figure: fig_open_space.pdf (matching fig_contracts.pdf aesthetic)
    plt.rcParams.update({"font.family": "serif", "font.size": 8.5})
    BLUE, GREY, DARK = "#2b5797", "#c9c9c9", "#6b6b6b"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.25), gridspec_kw={"width_ratios": [1, 1.15]})

    # Panel (a): Hire rate by open_space bin
    hv = hire_by_bin["mean"].values * 100
    x1 = np.arange(3)
    b1 = a1.bar(x1, hv, color=[GREY, DARK, BLUE], width=0.58)
    for bar, val in zip(b1, hv):
        a1.text(bar.get_x() + bar.get_width() / 2, val + 1.3, f"{val:.0f}%", ha="center", va="bottom")
    a1.set_xticks(x1, BIN_LABELS)
    a1.set_xlabel("Post incompleteness score")
    a1.set_title("(a) Posts ending in a hire", fontsize=8.5)
    a1.set_ylim(0, hv.max() * 1.24)

    # Panel (b): Paid less than agreed & Marked incomplete (client panel fixed-price)
    x2 = np.arange(3)
    sv = cp_by_bin["short"].values * 100
    iv = cp_by_bin["incomplete"].values * 100
    w = 0.34
    bb1 = a2.bar(x2 - w / 2 - 0.01, sv, width=w, color=BLUE, label="Paid less than agreed")
    bb2 = a2.bar(x2 + w / 2 + 0.01, iv, width=w, color=GREY, label="Marked incomplete")
    for bar, val in zip(bb1, sv):
        a2.text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.2)
    for bar, val in zip(bb2, iv):
        a2.text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.2)
    a2.set_xticks(x2, BIN_LABELS)
    a2.set_xlabel("Post incompleteness score")
    a2.set_title("(b) Ex-post failure on fixed-price hires", fontsize=8.5)
    a2.legend(frameon=False, loc="upper left", fontsize=7.5)
    a2.set_ylim(0, max(sv.max(), iv.max()) * 1.42)

    for ax in (a1, a2):
        ax.set_yticks([])
        for s in ["top", "right", "left"]:
            ax.spines[s].set_visible(False)

    fig.tight_layout(pad=0.3, w_pad=2.2)
    fig.savefig(HERE / "fig_open_space.pdf")
    print(f"\nWrote {HERE / 'fig_open_space.pdf'}")


if __name__ == "__main__":
    main()
