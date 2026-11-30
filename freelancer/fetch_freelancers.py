"""Follow a panel of freelancers over time: who they bid for, what they win, whether they leave.

The panel is the freelancers who bid on our sampled June 2023 software posts
(before coding agents), drawn at random within South Asia and the rest of the
world. For each freelancer:

- profile (one call per 100 users): current country, registration, hourly
  rate, closed or suspended account, lifetime reputation;
- reviews since --since: every completed job with its project's title, skills
  and budget (newest first, 100 per call);
- bids: one call per snapshot month (March, June, September and December) listing
  the projects they bid on that were posted that month, newest first, at most
  100. Where 100 come back, the share of the month they span gives an estimate
  of the full count. The bid search proper needs a login; `projects/` with
  `bidders[]` does not.

Freelancers are processed in random order, so a partial run is a smaller
random panel. Resumable: freelancers in freelancers_done.txt are skipped.

    python freelancer/fetch_freelancers.py --per-group 600 --pause 1.5
"""

import argparse
import datetime as dt
import json
import random
import urllib.error
from pathlib import Path

import sample_projects
from sample_projects import drop_partial_line, get, month_range, next_month, ts

USERS_API = "https://www.freelancer.com/api/users/0.1/"
SOUTH_ASIA = {"India", "Pakistan", "Bangladesh", "Sri Lanka", "Nepal"}
MAX_REVIEW_PAGES = 20  # agencies have thousands of reviews


def project_row(p):
    rate = (p.get("currency") or {}).get("exchange_rate") or 1.0
    budget = p.get("budget") or {}
    usd = lambda x: None if x is None else round(x * rate, 2)
    return {"id": p["id"], "time": p.get("time_submitted"), "title": (p.get("title") or "")[:200],
            "skills": [j.get("name") for j in p.get("jobs") or []], "type": p.get("type"),
            "budget_min_usd": usd(budget.get("minimum")), "budget_max_usd": usd(budget.get("maximum")),
            "bid_count": (p.get("bid_stats") or {}).get("bid_count")}


def profiles(ids):
    r = get("users/", {"users[]": ids, "country_details": "true", "reputation": "true", "jobs": "true",
                       "status": "true"}, api=USERS_API)
    out = []
    for u in (r.get("users") or {}).values():
        rep = u.get("reputation") or {}
        hist, last3 = rep.get("entire_history") or {}, rep.get("last3months") or {}
        cur = u.get("primary_currency") or {}
        out.append({
            "user_id": u["id"], "country": ((u.get("location") or {}).get("country") or {}).get("name"),
            "registered": u.get("registration_date"), "closed": u.get("closed"), "suspended": u.get("suspended"),
            "corporate": bool(u.get("corporate")), "role": u.get("chosen_role") or u.get("role"),
            "hourly_rate_usd": u.get("hourly_rate"),  # already USD, whatever the account currency
            "currency": cur.get("code"),
            "membership": (u.get("membership_package") or {}).get("name"),
            "portfolio_count": u.get("portfolio_count"),
            "profile_skills": [j.get("name") for j in u.get("jobs") or []],
            "reviews": hist.get("reviews"), "complete": hist.get("complete"),
            "incomplete": hist.get("incomplete"), "earnings_score": hist.get("earnings"),
            "rating": hist.get("overall"), "reviews_last3m": last3.get("reviews"),
        })
    return out


def reviews(uid, since):
    rows = []
    for page in range(MAX_REVIEW_PAGES):
        r = get("reviews/", {"to_users[]": [uid], "limit": 100, "offset": 100 * page, "project_details": "true",
                               "project_job_details": "true"})
        projs = r.get("projects") or {}
        revs = r.get("reviews") or []
        for v in revs:
            if v.get("role") != "freelancer" or v["time_submitted"] < since:
                continue
            p = projs.get(str(v["project_id"]))
            rows.append({"user_id": uid, "project_id": v["project_id"], "time": v["time_submitted"],
                         "rating": v.get("rating"), "status": v.get("review_project_status"),
                         "paid_amount": (v.get("rating_details") or {}).get("paid_amount"),
                         "project": project_row(p) if p else None})
        if len(revs) < 100 or min(v["time_submitted"] for v in revs) < since:
            return rows, page == MAX_REVIEW_PAGES - 1
    return rows, True


def bids_in(uid, month):
    lo, hi = ts(month), ts(next_month(month))
    ps = get("projects/", {"bidders[]": [uid], "limit": 100, "from_time": lo, "to_time": hi - 1,
                           "job_details": "true"})["projects"]
    rows = [project_row(p) for p in ps]
    n = len(rows)
    if n == 100:  # truncated: the 100 newest; scale by the share of the month they cover
        span = max(hi - min(r["time"] for r in rows), 1)
        est = round(100 * (hi - lo) / span)
    else:
        est = n
    return {"user_id": uid, "month": month, "n_returned": n, "n_est": est, "projects": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/freelancer")
    ap.add_argument("--per-group", type=int, default=600, help="freelancers from South Asia and from elsewhere")
    ap.add_argument("--panel-month", default="2023-06", help="the sampled month whose bidders form the panel")
    ap.add_argument("--from-month", default="2022-03")
    ap.add_argument("--to-month", default="2026-09")
    ap.add_argument("--every", type=int, default=3, help="months between bid snapshots")
    ap.add_argument("--since", default="2022-01", help="keep reviews from this month on")
    ap.add_argument("--pause", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    sample_projects.PAUSE = a.pause
    data = Path(a.data)
    out = data / "freelancers"
    out.mkdir(exist_ok=True)

    # panel: bidders on the sampled software posts of the panel month, with a known country
    scores = {json.loads(l)["id"]: json.loads(l)["task_type"] for l in open(data / "scores_all.jsonl")}
    month = {json.loads(l)["id"]: json.loads(l)["month"] for l in open(data / "projects.jsonl")}
    country = {}
    for l in open(data / "bids.jsonl"):
        b = json.loads(l)
        if month.get(b["project_id"]) == a.panel_month and scores.get(b["project_id"], "non_software") != "non_software" \
                and b["country"]:
            country[b["bidder_id"]] = b["country"]
    rng = random.Random(a.seed)
    sa = sorted(u for u, c in country.items() if c in SOUTH_ASIA)
    rest = sorted(u for u, c in country.items() if c not in SOUTH_ASIA)
    panel = rng.sample(sa, min(a.per_group, len(sa))) + rng.sample(rest, min(a.per_group, len(rest)))
    rng.shuffle(panel)
    (out / "panel.json").write_text(json.dumps({"panel_month": a.panel_month, "users": panel,
                                                "country_then": {str(u): country[u] for u in panel}}))
    print(f"panel: {len(panel)} freelancers ({len(sa)} South Asian and {len(rest)} other bidders available)",
          flush=True)

    prof_f = out / "profiles.jsonl"
    have = {json.loads(l)["user_id"] for l in open(prof_f)} if prof_f.exists() else set()
    need = [u for u in panel if u not in have]
    with open(prof_f, "a") as f:
        for i in range(0, len(need), 100):
            for row in profiles(need[i:i + 100]):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"profiles: {len(need)} fetched", flush=True)

    snaps = month_range(a.from_month, a.to_month)[::a.every]
    since = ts(a.since)
    done_f = out / "freelancers_done.txt"
    for f in (out / "reviews.jsonl", out / "bids.jsonl", done_f):  # after a hard stop
        drop_partial_line(f)
    done = set(map(int, done_f.read_text().split())) if done_f.exists() else set()
    todo = [u for u in panel if u not in done]
    print(f"{len(todo)} freelancers to follow ({len(done)} done), {len(snaps)} bid snapshots each", flush=True)
    with open(out / "reviews.jsonl", "a") as rv, open(out / "bids.jsonl", "a") as bd, open(done_f, "a") as dn:
        for n, uid in enumerate(todo, 1):
            try:
                rows, capped = reviews(uid, since)
                snap = [bids_in(uid, m) for m in snaps]
            except urllib.error.HTTPError as e:  # account gone or hidden: skip it, don't crash-loop
                print(f"  freelancer {uid}: HTTP {e.code}, skipped", flush=True)
                rows, capped, snap = [], False, []
            # write a freelancer only once complete, so a crash never leaves half a history
            for r in rows:
                rv.write(json.dumps(r | {"capped": capped}, ensure_ascii=False) + "\n")
            for s in snap:
                bd.write(json.dumps(s, ensure_ascii=False) + "\n")
            dn.write(f"{uid}\n")
            rv.flush(), bd.flush(), dn.flush()
            if n % 25 == 0:
                print(f"  {n}/{len(todo)}  {dt.datetime.now():%H:%M}", flush=True)


if __name__ == "__main__":
    main()
