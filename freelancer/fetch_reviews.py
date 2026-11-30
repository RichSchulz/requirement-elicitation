"""Refetch reviews with everything the API returns: category ratings and review text.

fetch_clients.py and fetch_freelancers.py kept only the overall rating. Each
completed review also carries the client's ratings on communication, quality,
expertise, professionalism and hire-again, on-time and on-budget flags, and the
review text. This pulls them for both panels:

    clients:     reviews/?from_users[]=  (every freelancer the client reviewed)
    freelancers: reviews/?to_users[]=    (every review the freelancer received)

All dates, no project details: the hires' projects are already in
clients/projects.jsonl and freelancers/reviews.jsonl (join on project_id).
One row per review, the API's review object as is (currency reduced to its code).

    python freelancer/fetch_reviews.py --panel clients --pause 3
    python freelancer/fetch_reviews.py --panel freelancers --pause 3

Survives network loss and restarts: a user's rows are written only once all
their pages are in, then the user goes to reviews/<panel>_done.txt; a run picks
up after the last finished user. If the network stays down longer than get()'s
own retries (hours), the user is retried every ten minutes, indefinitely.
A truncated last line from a hard stop is dropped on resume; duplicates of the
user that was being written are dropped by review `id` when loading.
"""

import argparse
import json
import time
import urllib.error
from pathlib import Path

import sample_projects
from sample_projects import drop_partial_line, get

MAX_PAGES = {"clients": 10, "freelancers": 20}
SIDE = {"clients": "from_users[]", "freelancers": "to_users[]"}


def reviews(uid, panel):
    rows = []
    for page in range(MAX_PAGES[panel]):
        r = get("reviews/", {SIDE[panel]: [uid], "limit": 100, "offset": 100 * page})
        revs = r.get("reviews") or []
        for v in revs:
            if v.get("role") == "freelancer":  # client reviewing a freelancer, not the reverse
                rows.append(v | {"currency": (v.get("currency") or {}).get("code"), "panel_user": uid})
        if len(revs) < 100:
            return rows, False
    return rows, True


def users(data, panel):
    if panel == "clients":
        return [int(u) for u in (data / "clients" / "clients_done.txt").read_text().split()]
    return json.loads((data / "freelancers" / "panel.json").read_text())["users"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", choices=["clients", "freelancers"], required=True)
    ap.add_argument("--data", default="data/freelancer")
    ap.add_argument("--pause", type=float, default=3)
    ap.add_argument("--n", type=int, default=0, help="stop after this many users (testing)")
    a = ap.parse_args()
    sample_projects.PAUSE = a.pause
    data = Path(a.data)
    out = data / "reviews"
    out.mkdir(exist_ok=True)
    rows_f, done_f, err_f = (out / f"{a.panel}.jsonl", out / f"{a.panel}_done.txt", out / f"{a.panel}_errors.txt")
    drop_partial_line(rows_f)
    drop_partial_line(done_f)

    todo_all = users(data, a.panel)
    done = set(map(int, done_f.read_text().split())) if done_f.exists() else set()
    todo = [u for u in todo_all if u not in done][:a.n or None]
    print(f"{a.panel}: {len(todo_all):,} users, {len(done):,} done, {len(todo):,} to go", flush=True)

    with open(rows_f, "a") as f, open(done_f, "a") as dn:
        for n, uid in enumerate(todo, 1):
            while True:
                try:
                    rows, capped = reviews(uid, a.panel)
                    break
                except urllib.error.HTTPError as e:  # 4xx other than 429: this user is gone or hidden
                    with open(err_f, "a") as er:
                        er.write(f"{uid}\tHTTP {e.code}\n")
                    rows, capped = [], False
                    break
                except Exception as e:  # get() gave up after hours of retries: keep waiting
                    print(f"  user {uid}: {e}; trying again in 10 min", flush=True)
                    time.sleep(600)
            for r in rows:
                f.write(json.dumps(r | {"capped": capped}, ensure_ascii=False) + "\n")
            f.flush()
            dn.write(f"{uid}\n")
            dn.flush()
            if n % 100 == 0:
                print(f"  {n}/{len(todo)}  {time.strftime('%H:%M')}", flush=True)
    print(f"{a.panel}: done", flush=True)


if __name__ == "__main__":
    main()
