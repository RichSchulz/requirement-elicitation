"""Draw a random sample of Freelancer.com projects posted in given months.

Project IDs are sequential, so a month is an ID range. We find the range by
bisection on `time_submitted`, draw IDs uniformly from it, and look them up in
batches. IDs that come back empty are deleted or private projects; the share
that resolves is written out per month, because it differs a lot by year.

The search endpoint (`projects/all`) is not used: it stops after ~1,800 results
and ignores `to_time`, so it cannot enumerate a month.

    python freelancer/sample_projects.py --months 2023-06 2026-06 --n-ids 4000
    python freelancer/sample_projects.py --from-month 2022-01 --to-month 2026-09 \
        --n-ids 2000 --pause 1.5 --out data/freelancer/monthly
"""

import argparse
import datetime as dt
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://www.freelancer.com/api/projects/0.1/"
BATCH = 100  # IDs per lookup; with detail fields the endpoint returns at most 100
PAUSE = 0.6  # seconds between calls; --pause overrides
FLOOR = None  # set from PAUSE on the first call


def get(path, params, api=API):
    url = api + path + "?" + urllib.parse.urlencode(params, doseq=True)
    req = urllib.request.Request(url, headers={"User-Agent": "punjabjobs-research"})
    global PAUSE, FLOOR
    FLOOR = FLOOR or PAUSE  # the pause asked for; after a 429 we creep back towards it
    for attempt in range(30):  # long pulls should wait out a rate limit, not die overnight
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                time.sleep(PAUSE)
                PAUSE = max(FLOOR, PAUSE * 0.98)
                return json.load(r)["result"]
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise
            if e.code == 429:  # slow down, and only creep back afterwards
                PAUSE = min(PAUSE * 1.5, 10)
            # rate limited or server trouble: honour Retry-After, else wait minutes, not seconds
            wait = int(e.headers.get("Retry-After") or 0) or min(60 * (attempt + 1), 900)
            print(f"  HTTP {e.code}; waiting {wait}s, then {PAUSE:.1f}s between calls", flush=True)
            time.sleep(wait)
        except Exception as e:  # timeouts, dropped connections
            wait = min(5 * 2**attempt, 900)
            print(f"  {e}; retrying in {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"giving up on {url[:120]}")


def drop_partial_line(path):
    """A hard stop can leave half a line; cut the file back to its last complete line."""
    if not path.exists() or path.stat().st_size == 0:
        return
    raw = path.read_bytes()
    if not raw.endswith(b"\n"):
        path.write_bytes(raw[:raw.rfind(b"\n") + 1])


def lookup(ids, details=False):
    params = {"projects[]": list(ids)}
    if details:
        params |= {"full_description": "true", "job_details": "true", "owner_info": "true"}
    res = get("projects/", params)
    ps = res["projects"]
    ps = list(ps.values()) if isinstance(ps, dict) else ps
    return ps, res.get("users") or {}


def time_at(pid):
    """Median submission time of visible projects in a window at `pid`."""
    for start in range(pid, pid + 4 * BATCH, BATCH):
        ps, _ = lookup(range(start, start + BATCH))
        times = sorted(p["time_submitted"] for p in ps)
        if times:
            return times[len(times) // 2]
    raise RuntimeError(f"no visible projects near id {pid}")


def first_id_after(t, lo=30_000_000, hi=None):
    """Smallest ID (to ~BATCH precision) whose projects were posted at or after t."""
    if hi is None:
        hi = get("projects/active/", {"limit": 1})["projects"][0]["id"]
    while hi - lo > BATCH:
        mid = (lo + hi) // 2
        if time_at(mid) < t:
            lo = mid
        else:
            hi = mid
    return hi


def boundaries(months, cache_f):
    """First ID of each month and of the month after the last, cached in bounds.json.

    Months are found in order, each search starting from the previous boundary
    and guessing the next one from the previous month's width, so a boundary
    takes a handful of lookups rather than a full bisection.
    """
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    edges = sorted(set(months) | {next_month(m) for m in months})
    prev = width = None
    for m in edges:
        if m not in cache:
            t, lo, hi = ts(m), prev or 30_000_000, None
            if prev and width:
                guess = prev + 2 * width
                try:
                    hi = guess if time_at(guess) >= t else None
                except RuntimeError:  # guess is past the newest project
                    hi = None
            cache[m] = first_id_after(t, lo, hi)
            cache_f.write_text(json.dumps(cache, indent=1, sort_keys=True))
            print(f"  {m} starts at id {cache[m]:,}", flush=True)
        if prev and m == next_month(edges[edges.index(m) - 1]):
            width = cache[m] - prev
        prev = cache[m]
    return cache


def month_range(first, last):
    out = [first]
    while out[-1] < last:
        out.append(next_month(out[-1]))
    return out


def ts(month):
    y, m = map(int, month.split("-"))
    return int(dt.datetime(y, m, 1, tzinfo=dt.UTC).timestamp())


def next_month(month):
    y, m = map(int, month.split("-"))
    return f"{y + m // 12}-{m % 12 + 1:02d}"


def flatten(p, users):
    owner = p.get("owner_info") or {}
    loc = owner.get("country") or {}
    jobs = p.get("jobs") or []
    cur = p.get("currency") or {}
    budget = p.get("budget") or {}
    bids = p.get("bid_stats") or {}
    rate = cur.get("exchange_rate") or 1.0
    usd = lambda x: None if x is None else round(x * rate, 2)
    return {
        "id": p["id"],
        "time_submitted": p["time_submitted"],
        "date": dt.datetime.fromtimestamp(p["time_submitted"], dt.UTC).date().isoformat(),
        "title": p.get("title"),
        "description": p.get("description"),
        "type": p.get("type"),  # fixed | hourly
        "budget_min_usd": usd(budget.get("minimum")),
        "budget_max_usd": usd(budget.get("maximum")),
        "currency": cur.get("code"),
        "bid_count": bids.get("bid_count"),
        "bid_avg_usd": usd(bids.get("bid_avg")),
        "status": p.get("status"),
        "language": p.get("language"),
        "n_files": len(p.get("files") or []) + len(p.get("attachments") or []),
        "skills": [j.get("name") for j in jobs],
        "categories": sorted({(j.get("category") or {}).get("name") for j in jobs} - {None}),
        "owner_country": loc.get("name"),
        "owner_country_code": loc.get("code"),
        "owner_registered": owner.get("registration_date"),
        "nonpublic": p.get("nonpublic"),
    }


def main():
    global PAUSE
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", nargs="+", default=["2023-06", "2024-06", "2025-06", "2026-06"])
    ap.add_argument("--from-month", help="sample every month from here to --to-month (overrides --months)")
    ap.add_argument("--to-month")
    ap.add_argument("--n-ids", type=int, default=4000, help="random IDs drawn per month")
    ap.add_argument("--seed", type=int, default=20261022)
    ap.add_argument("--pause", type=float, default=PAUSE, help="seconds between calls")
    ap.add_argument("--out", default="data/freelancer")
    ap.add_argument("--backfill-owners", action="store_true",
                    help="add client country to an existing projects.jsonl (no new sample)")
    a = ap.parse_args()
    PAUSE = a.pause

    out = Path(a.out)
    if a.backfill_owners:
        rows = [json.loads(l) for l in open(out / "projects.jsonl")]
        ids = [r["id"] for r in rows]
        got = {}
        for i in range(0, len(ids), BATCH):
            ps, _ = lookup(ids[i:i + BATCH], details=True)
            got |= {p["id"]: flatten(p, {}) for p in ps}
        with open(out / "projects.jsonl", "w") as f:
            for r in rows:
                g = got.get(r["id"], {})
                r |= {k: g.get(k) for k in ("owner_country", "owner_country_code", "owner_registered")}
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"client country for {sum(1 for r in rows if r.get('owner_country'))} of {len(rows)} posts")
        return

    # Resumable: a month is appended only once it is complete, and months already
    # in coverage.json are skipped. Each month has its own seed, so a rerun draws
    # the same IDs.
    out.mkdir(parents=True, exist_ok=True)
    months = month_range(a.from_month, a.to_month) if a.from_month else a.months
    cov_f = out / "coverage.json"
    coverage = json.loads(cov_f.read_text()) if cov_f.exists() else []
    done = {c["month"] for c in coverage}
    proj_f = out / "projects.jsonl"
    if proj_f.exists():  # a crash mid-write (e.g. disk full) leaves a month without coverage: drop it
        def complete(line):
            try:
                return json.loads(line)["month"] in done
            except json.JSONDecodeError:  # the line being written when it crashed
                return False

        lines = proj_f.read_text().splitlines(keepends=True)
        good = [l for l in lines if l.strip() and complete(l)]
        if len(good) < len(lines):
            tmp = proj_f.with_suffix(".tmp")
            tmp.write_text("".join(good))
            tmp.replace(proj_f)
            print(f"dropped {len(lines) - len(good)} rows from incomplete months", flush=True)
    todo = [m for m in months if m not in done]
    print(f"{len(todo)} months to sample ({len(done)} done)", flush=True)
    edge = boundaries(todo, out / "bounds.json") if todo else {}
    for month in todo:
        lo, hi = edge[month], edge[next_month(month)]
        rng = random.Random(f"{a.seed}-{month}")
        ids = sorted(rng.sample(range(lo, hi), min(a.n_ids, hi - lo)))
        rows = []
        for i in range(0, len(ids), BATCH):
            ps, users = lookup(ids[i:i + BATCH], details=True)
            rows += [flatten(p, users) | {"month": month} for p in ps]
        with open(out / "projects.jsonl", "a") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        n = len(rows)
        coverage.append({"month": month, "id_lo": lo, "id_hi": hi,
                         "ids_drawn": len(ids), "visible": n,
                         "visible_share": round(n / len(ids), 3),
                         "est_visible_posts": round((hi - lo) * n / len(ids))})
        cov_f.write_text(json.dumps(sorted(coverage, key=lambda c: c["month"]), indent=2))
        print(f"{month}: ids {lo:,}-{hi:,} ({hi - lo:,}); {n} of {len(ids)} visible ({n / len(ids):.0%})",
              flush=True)


if __name__ == "__main__":
    main()
