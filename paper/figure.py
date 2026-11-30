"""Figure 1 and the numbers in "Patterns in freelance software work", from Freelancer.com public records only.

One sample: the random monthly sample of posts in the platform's software categories, January 2022 to June 2026
(later posts have had little time to be hired and reviewed). For 150 random posts a month (any category) we
have every bid; for every sampled software post, the client's review of each job hired on it, which records the
accepted bid, the amount paid and whether the job was completed. No coding of the post text.

Data come from sample_projects.py, fetch_bids.py, fetch_post_reviews.py, fetch_upgrades.py and
fetch_bidder_reviews.py on the freelancer-exposure branch and sit in the gitignored
data/freelancer/monthly/.

    python paper/figure.py      # prints the numbers, writes fig_contracts.pdf next to this file
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).parent
D = HERE.parent / "data/freelancer/monthly"
SOFTWARE = {"Websites, IT & Software", "Mobile Phones & Computing"}
FIRST, LAST = "2022-01", "2026-06"

posts = pd.read_json(D / "projects.jsonl", lines=True)
posts = posts[posts.categories.apply(lambda c: bool(SOFTWARE & set(c or [])))
              & posts.month.between(FIRST, LAST)].drop_duplicates("id")
print(f"software posts {FIRST} to {LAST}: {len(posts):,}")

# posts with every bid: the 150-a-month bid sample, software posts only
bids = pd.read_json(D / "bids.jsonl", lines=True)
with_bids = {int(l) for l in open(D / "bids_done.txt") if l.strip()}
bp = posts[posts.id.isin(with_bids)]
bids = bids[bids.project_id.isin(bp.id) & (bids.retracted != True)]

# 1. does a post end in a hire?
g = bids.groupby("project_id").award_status
st = pd.DataFrame({"hired": g.agg(lambda s: (s == "awarded").any()),
                   "offer": g.agg(lambda s: s.isin(["awarded", "revoked", "rejected", "canceled"]).any())})
h = bp.merge(st, left_on="id", right_index=True, how="left").fillna({"hired": False, "offer": False})
print(f"posts with bids: {len(h):,}; hired {h.hired.mean():.3f}; offer not taken up {(h.offer & ~h.hired).mean():.3f}")

# where the developers are (8% of bidders show no country)
print(f"bids: {len(bids):,}; from India {(bids.country_code == 'in').mean():.3f}")
won = bids[bids.award_status == "awarded"]
print(f"winning bids: {len(won):,}; from India {(won.country_code == 'in').mean():.3f}; "
      f"country missing {won.country_code.isna().mean():.3f}")

# 2. paid vs. agreed bid: reviewed jobs hired on fixed-price software posts
rev = pd.read_json(D / "reviews.jsonl", lines=True).drop_duplicates("id")
j = rev.merge(posts[["id", "type", "title", "month"]].rename(columns={"id": "project_id"}), on="project_id")
j = j[(j.type == "fixed") & (j.bid_amount > 0) & j.paid_amount.notna()]
CLASSES = ["Nothing", "Less", "As agreed\n(\u00b15%)", "More,\nup to 2\u00d7", "More\nthan 2\u00d7"]
cls = lambda d: pd.cut(d.paid_amount / d.bid_amount, [-1, 0.001, 0.95, 1.05, 2, np.inf], labels=CLASSES)
j["cls"] = cls(j)
pay = j.cls.value_counts(normalize=True).reindex(CLASSES)
inc = j.groupby("cls").review_project_status.apply(lambda s: (s != "complete").mean())
print(f"reviewed fixed-price jobs: {len(j):,} on {j.project_id.nunique():,} posts by {j.from_user_id.nunique():,} clients")
print("paid / agreed bid:", pay.round(3).to_dict())
print("marked incomplete:", inc.round(3).to_dict())
plain = j[~j.title.str.match(r"(?i)^project for ") & ~j.title.str.contains(r" -- \d+$")]
print("  without direct-hire and repeat posts:", cls(plain).value_counts(normalize=True).reindex(CLASSES).round(3).to_dict())

# 2b. posts with the Recruiter upgrade (Freelancer staff help write the brief; fetch_upgrades.py) vs. other open
# posts, direct-hire posts left out; budget decile and year fixed, plus contract type for hiring
up = pd.read_json(D / "upgrades.jsonl", lines=True).drop_duplicates("id")
up["rec"] = up.upgrades.apply(lambda l: "recruiter" in l).astype(float)
pf = posts.merge(up[["id", "rec", "hireme"]], on="id")
pf["year"] = pf.month.str[:4]
pf = pf[~pf.hireme].copy()
pf["bud"] = pd.qcut(np.log1p(pf.budget_max_usd.fillna(0)).rank(method="first"), 10, labels=False)  # deciles of open posts, as in recruiter_ratings.py
print(f"recruiter: {pf.rec.mean():.3f} of open software posts ({len(pf):,})")
ho = h[["id", "hired"]].merge(pf, on="id").assign(hired=lambda d: d.hired.astype(float))
m = smf.ols("hired ~ rec + C(bud) + C(year) + C(type)", ho).fit(cov_type="HC1")
print(f"  hired: open posts {ho[ho.rec == 0].hired.mean():.3f}; recruiter {m.params.rec:+.3f} ({m.bse.rec:.3f})")
jo = j.merge(pf[["id", "rec", "bud", "year"]].rename(columns={"id": "project_id"}), on="project_id")
r = jo.paid_amount / jo.bid_amount
jo = jo.assign(agreed=r.between(0.95, 1.05).astype(float),
               incomplete=(jo.review_project_status != "complete").astype(float))
for y in ["agreed", "incomplete"]:
    m = smf.ols(f"{y} ~ rec + C(bud) + C(year)", jo).fit(cov_type="cluster", cov_kwds={"groups": jo.project_id})
    print(f"  {y}: open posts {jo[jo.rec == 0][y].mean():.3f}; recruiter {m.params.rec:+.3f} ({m.bse.rec:.3f}); "
          f"{int(jo.rec.sum())} recruiter jobs")

# reviews the bidder held when bidding. bids.jsonl has the count on the day the bids
# were fetched, which is never zero for anyone reviewed for a job they won; fetch_bidder_reviews.py pulled each
# bidder's dated reviews (up to 100 at fetch) or the count before their bids (more than 100).
now = bids.groupby("bidder_id").reviews.transform("max").fillna(0)
hist = pd.read_json(D / "bidders/reviews.jsonl", lines=True).drop_duplicates("id")
times = hist.groupby("to_user_id").time_submitted.apply(np.sort)
cnt = pd.read_json(D / "bidders/counts.jsonl", lines=True)
first = cnt.sort_values("time").groupby("user_id")["count"].first()
exact = cnt.set_index(["user_id", "time"])["count"]
pulled = {int(l) for l in open(D / "bidders/done.txt") if l.strip()}


def held(u, t, n):
    if n == 0:
        return 0
    if u not in pulled:
        return np.nan
    if n <= 100:
        return np.searchsorted(times[u], t) if u in times.index else 0
    if first.get(u, 0) >= 100:  # 100+ before the first sampled bid, so at every later one too
        return 101
    return exact.get((u, t), np.nan)


w = bids.assign(held=[held(u, t, n) for u, t, n in zip(bids.bidder_id, bids.submitted, now)]).dropna(subset=["held"])

# 3. bid spread on the same post: experienced (50+ reviews at the bid) bidders from India, fixed-price posts, 5+ such bids
b = w[(w.amount > 0) & (w.country_code == "in") & (w.held >= 50)]
b = b[b.project_id.isin(bp[bp.type == "fixed"].id)]
spread = b.groupby("project_id").amount.agg(["size", "max", "min"])
spread = spread[spread["size"] >= 5]
print(f"bid spread, {len(spread):,} posts: median max/min {(spread['max'] / spread['min']).median():.1f}")

# 4. wins per 1,000 bids by reviews held when bidding
w["won"] = w.award_status.isin(["awarded", "revoked"])
w["exp"] = pd.cut(w.held, [-1, 0, 5, 20, 100, np.inf], labels=["0", "1\u20135", "6\u201320", "21\u2013100", "100+"])
w["india"] = np.where(w.country_code == "in", "Bidders from India", "Other bidders")
win = w.groupby(["exp", "india"]).won.mean().unstack() * 1000
print(f"wins per 1,000 bids ({len(w):,} bids on {w.project_id.nunique():,} posts):", win.round(1).to_dict())

plt.rcParams.update({"font.family": "serif", "font.size": 8.5})
BLUE, GREY, DARK = "#2b5797", "#c9c9c9", "#6b6b6b"
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.2), gridspec_kw={"width_ratios": [1, 1.1]})
v = pay.values * 100
bars = a1.bar(range(5), v, color=[DARK, DARK, GREY, DARK, DARK], width=0.7)
for bar, x in zip(bars, v):
    a1.text(bar.get_x() + bar.get_width() / 2, x + 1.5, f"{x:.0f}%", ha="center", va="bottom")
a1.set_xticks(range(5), CLASSES)
a1.set_title("(a) Amount paid vs. agreed bid,\nfixed-price software jobs", fontsize=8.5)
x = np.arange(len(win))
for k, (col, c) in enumerate([("Bidders from India", BLUE), ("Other bidders", GREY)]):
    bb = a2.bar(x + (k - 0.5) * 0.38, win[col], width=0.36, color=c, label=col)
    for bar, y in zip(bb, win[col]):
        a2.text(bar.get_x() + bar.get_width() / 2, y + 0.3, f"{y:.1f}", ha="center", va="bottom", fontsize=7.5)
a2.set_xticks(x, win.index)
a2.set_xlabel("Reviews held when bidding")
a2.set_title("(b) Winning bids per 1,000 bids", fontsize=8.5)
a2.legend(frameon=False, loc="upper left", fontsize=7.5)
for ax in (a1, a2):
    ax.set_yticks([])
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
a1.set_ylim(0, v.max() * 1.18)
a2.set_ylim(0, win.values.max() * 1.55)
fig.tight_layout(pad=0.3, w_pad=2)
fig.savefig(HERE / "fig_contracts.pdf")
