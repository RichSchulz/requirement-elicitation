"""Every visible software post from January 2022 to June 2026, with its upgrades, and client reviews of the jobs hired
on them, Recruiter posts and their clients first.

The monthly sample (sample_projects.py) is 1.5% of posts: 175 reviewed Recruiter jobs, and only 4 clients seen
both with and without Recruiter. This pulls the whole population so Recruiter can be compared within client.

Without a login the API hides the client (`owner_id` is empty), but each post carries the client's country,
city, registration day and current reputation (reviews, completed and incomplete jobs, mean rating). Since all
of a client's posts are fetched within days, those together pick out one client almost always; `client` in the
output is that key. Clients who hired are also identified exactly by `from_user_id` in their reviews.

Stage 1, posts: every project ID in each month's range (bounds.json of the monthly sample), 100 per call, with
the full description and job, client and upgrade details. Software posts are kept; posts_done.txt records each
finished batch with the number of visible and software posts in it, so coverage is exact.

Stage 2, reviews: client reviews of the jobs hired on those posts (direct-hire posts left out), 50 posts per
call, in order of priority: (1) Recruiter posts, (2) other posts by clients with a Recruiter post, (3) with
--all, every other software post.

    python freelancer/fetch_full.py posts --pause 1.5
    python freelancer/fetch_full.py reviews --pause 1.5          # Recruiter posts and their clients
    python freelancer/fetch_full.py reviews --all --pause 1.5    # then everything else

Both stages resume where they stopped. Output: data/freelancer/full/{posts,reviews}.jsonl.
Expect ~80k calls for stage 1 (2-3 days), a few thousand for the targeted reviews, ~35k more for --all.
"""

import argparse
import json
import time
import urllib.error
from pathlib import Path

import sample_projects
from sample_projects import BATCH, drop_partial_line, get, month_range, next_month

SOFTWARE = {"Websites, IT & Software", "Mobile Phones & Computing"}
CHUNK = 50  # posts per reviews call


def post_row(p, month):
    owner = p.get("owner_info") or {}
    loc = owner.get("country") or {}
    rep = (owner.get("reputation") or {}).get("entire_history") or {}
    jobs = p.get("jobs") or []
    cur = p.get("currency") or {}
    budget = p.get("budget") or {}
    rate = cur.get("exchange_rate") or 1.0
    usd = lambda x: None if x is None else round(x * rate, 2)
    up = p.get("upgrades") or {}
    city = (owner.get("city") or "").strip().lower()
    return {
        "id": p["id"],
        "month": month,
        "time_submitted": p["time_submitted"],
        "title": p.get("title"),
        "description": p.get("description"),
        "type": p.get("type"),
        "budget_min_usd": usd(budget.get("minimum")),
        "budget_max_usd": usd(budget.get("maximum")),
        "currency": cur.get("code"),
        "bid_count": (p.get("bid_stats") or {}).get("bid_count"),
        "status": p.get("status"),
        "frontend_status": p.get("frontend_project_status"),
        "skills": [j.get("name") for j in jobs],
        "categories": sorted({(j.get("category") or {}).get("name") for j in jobs} - {None}),
        "upgrades": sorted(u for u, v in up.items() if v is True),
        "hireme": bool(p.get("hireme")),
        "local": bool(p.get("local")),
        "nonpublic": p.get("nonpublic"),
        "owner_country_code": loc.get("code"),
        "owner_city": city or None,
        "owner_registered": owner.get("registration_date"),
        "owner_reviews": rep.get("reviews"),
        "owner_complete": rep.get("complete"),
        "owner_incomplete": rep.get("incomplete"),
        "owner_rating": rep.get("overall"),
        "owner_clarity": (rep.get("category_ratings") or {}).get("clarity_spec"),
        "client": f"{loc.get('code')}|{city}|{owner.get('registration_date')}|{rep.get('reviews')}",
    }


def stage_posts(d, months, bounds):
    rows_f, done_f = d / "posts.jsonl", d / "posts_done.txt"
    drop_partial_line(rows_f)
    drop_partial_line(done_f)
    done = {int(l.split(",")[0]) for l in open(done_f)} if done_f.exists() else set()
    todo = [(m, s, min(s + BATCH, bounds[next_month(m)]))
            for m in months for s in range(bounds[m], bounds[next_month(m)], BATCH) if s not in done]
    print(f"stage 1: {len(done):,} batches done, {len(todo):,} to go", flush=True)
    t0 = time.time()
    with open(rows_f, "a") as f, open(done_f, "a") as dn:
        for n, (month, lo, hi) in enumerate(todo, 1):
            res = get("projects/", {"projects[]": list(range(lo, hi)), "job_details": "true",
                                    "owner_info": "true", "upgrade_details": "true",
                                    "full_description": "true"})
            ps = res["projects"]
            ps = list(ps.values()) if isinstance(ps, dict) else ps
            sw = [post_row(p, month) for p in ps]
            sw = [r for r in sw if SOFTWARE & set(r["categories"])]
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sw))
            f.flush()
            dn.write(f"{lo},{len(ps)},{len(sw)}\n")  # after the rows: a crash at worst repeats a batch
            dn.flush()
            if n % 200 == 0:
                left = (time.time() - t0) / n * (len(todo) - n) / 3600
                print(f"  {month}  {n:,}/{len(todo):,} batches  ~{left:.0f} h left  {time.strftime('%F %H:%M')}",
                      flush=True)
    print("stage 1 done", flush=True)


def reviews(ids):
    rows = []
    for page in range(20):
        r = get("reviews/", {"projects[]": ids, "limit": 100, "offset": 100 * page})
        revs = r.get("reviews") or []
        rows += [v | {"currency": (v.get("currency") or {}).get("code")} for v in revs if v.get("role") == "freelancer"]
        if len(revs) < 100:
            break
    return rows


def stage_reviews(d, everything):
    posts = {}
    for l in open(d / "posts.jsonl"):
        p = json.loads(l)
        if not p["hireme"]:
            posts[p["id"]] = p
    rec = {i for i, p in posts.items() if "recruiter" in p["upgrades"]}
    rec_clients = {posts[i]["client"] for i in rec}
    same = {i for i, p in posts.items() if p["client"] in rec_clients} - rec
    rest = set(posts) - rec - same
    rows_f, done_f = d / "reviews.jsonl", d / "reviews_done.txt"
    drop_partial_line(rows_f)
    drop_partial_line(done_f)
    done = set(map(int, done_f.read_text().split())) if done_f.exists() else set()
    tiers = [("Recruiter posts", rec), ("other posts by Recruiter clients", same)]
    if everything:
        tiers.append(("all other software posts", rest))
    print(f"stage 2: {len(posts):,} open software posts; {len(rec):,} Recruiter, by {len(rec_clients):,} clients; "
          f"{len(same):,} other posts by them; {len(rest):,} rest; {len(done):,} done", flush=True)
    with open(rows_f, "a") as f, open(done_f, "a") as dn:
        for name, ids in tiers:
            todo = sorted(ids - done)
            chunks = [todo[i:i + CHUNK] for i in range(0, len(todo), CHUNK)]
            print(f" {name}: {len(todo):,} posts, {len(chunks):,} calls", flush=True)
            for n, ch in enumerate(chunks, 1):
                while True:
                    try:
                        rows = reviews(ch)
                        break
                    except urllib.error.HTTPError as e:  # a 4xx for the whole chunk: log it and move on
                        print(f"  chunk at {ch[0]}: HTTP {e.code}, skipped", flush=True)
                        rows = []
                        break
                    except Exception as e:  # get() gave up after its own retries: keep waiting
                        print(f"  chunk at {ch[0]}: {e}; trying again in 10 min", flush=True)
                        time.sleep(600)
                f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
                f.flush()
                dn.write("".join(f"{i}\n" for i in ch))
                dn.flush()
                if n % 100 == 0:
                    print(f"  {n:,}/{len(chunks):,}  {time.strftime('%F %H:%M')}", flush=True)
    print("stage 2 done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["posts", "reviews"])
    ap.add_argument("--data", default="data/freelancer")
    ap.add_argument("--from-month", default="2022-01")
    ap.add_argument("--to-month", default="2026-06")
    ap.add_argument("--all", action="store_true", help="reviews: also every non-Recruiter client's posts")
    ap.add_argument("--pause", type=float, default=1.5)
    a = ap.parse_args()
    sample_projects.PAUSE = a.pause
    base = Path(a.data)
    d = base / "full"
    d.mkdir(parents=True, exist_ok=True)
    if a.stage == "posts":
        bounds = json.loads((base / "monthly/bounds.json").read_text())
        months = month_range(a.from_month, a.to_month)
        missing = [m for m in months + [next_month(months[-1])] if m not in bounds]
        if missing:
            raise SystemExit(f"no ID bounds for {missing}; run sample_projects.py for those months first")
        stage_posts(d, months, bounds)
    else:
        stage_reviews(d, a.all)


if __name__ == "__main__":
    main()
