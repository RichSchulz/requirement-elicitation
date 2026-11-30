"""Follow clients over time: does the same client stop outsourcing the agent-doable work?

Without a login the API hides project owners (`owner_id` is empty, and
`projects/?owners[]=` returns 403). Reviews are public, though, and carry both
sides. So:

1. Clients: the reviews on our sampled posts from --from-month to --to-month
   (reviews/?projects[]=, 100 posts per call) give the clients who hired on
   them, any category.
2. History: the reviews each client gave (reviews/?from_users[]=) list every
   job they hired for and completed, with the project's full description,
   skills, budget and contract type, back years before the sample.

So the outcome is completed hires, not all posts: what a client still pays a
freelancer to do. Output goes to clients/projects.jsonl in the sample's format
(one row per hire, `month` = when the project was posted), so
score_exposure.py can score it:

    python freelancer/fetch_clients.py --pause 3
    python freelancer/score_exposure.py --data data/freelancer/clients --all --text-only \
        --model haiku --out scores_text.jsonl

Resumable: clients in clients_done.txt are skipped.
"""

import argparse
import json
import random
from pathlib import Path

import sample_projects
from sample_projects import BATCH, flatten, get, ts

MAX_PAGES = 10  # a few clients have hired thousands of times


def hires(client, since):
    rows = []
    for page in range(MAX_PAGES):
        r = get("reviews/", {"from_users[]": [client], "limit": 100, "offset": 100 * page,
                             "project_details": "true", "project_job_details": "true",
                             "project_full_description": "true"})
        projs, revs = r.get("projects") or {}, r.get("reviews") or []
        for v in revs:
            p = projs.get(str(v["project_id"]))
            if v.get("role") != "freelancer" or not p or p.get("time_submitted", 0) < since:
                continue
            rows.append(flatten(p, {}) | {
                "owner_id": client, "freelancer_id": v["to_user_id"], "review_time": v["time_submitted"],
                "rating": v.get("rating"), "review_status": v.get("review_project_status"),
                "paid_amount": (v.get("rating_details") or {}).get("paid_amount")})
        if len(revs) < 100:
            return rows, False
    return rows, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/freelancer")
    ap.add_argument("--from-month", default="2022-01")
    ap.add_argument("--to-month", default="2023-12")
    ap.add_argument("--n", type=int, default=0, help="clients to follow (0 = all found)")
    ap.add_argument("--since", default="2019-01", help="keep hires on projects posted from this month on")
    ap.add_argument("--pause", type=float, default=3)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    sample_projects.PAUSE = a.pause
    data = Path(a.data)
    out = data / "clients"
    out.mkdir(exist_ok=True)

    posts = [json.loads(l) for l in open(data / "monthly" / "projects.jsonl")]
    pre = [p["id"] for p in posts if a.from_month <= p["month"] <= a.to_month]
    cl_f = out / "clients.json"  # sampled post -> clients who hired on it; [] if none
    hired = {int(k): v for k, v in json.loads(cl_f.read_text()).items()} if cl_f.exists() else {}
    need = [i for i in pre if i not in hired]
    for i in range(0, len(need), BATCH):
        chunk = need[i:i + BATCH]
        r = get("reviews/", {"projects[]": chunk, "limit": 100})
        hired |= {j: [] for j in chunk}
        for v in r.get("reviews") or []:
            if v.get("role") == "freelancer" and v["project_id"] in hired:
                hired[v["project_id"]] = sorted(set(hired[v["project_id"]]) | {v["from_user_id"]})
        cl_f.write_text(json.dumps(hired))
    clients = sorted({c for i in pre for c in hired.get(i, [])})
    rng = random.Random(a.seed)
    panel = rng.sample(clients, a.n) if a.n and a.n < len(clients) else clients
    rng.shuffle(panel)
    print(f"{len(pre):,} sampled posts in {a.from_month} to {a.to_month}; "
          f"{sum(1 for i in pre if hired.get(i))} hired a reviewed freelancer; following {len(panel):,} clients",
          flush=True)

    since = ts(a.since)
    done_f = out / "clients_done.txt"
    done = set(map(int, done_f.read_text().split())) if done_f.exists() else set()
    todo = [c for c in panel if c not in done]
    with open(out / "projects.jsonl", "a") as f, open(done_f, "a") as dn:
        for n, c in enumerate(todo, 1):
            rows, capped = hires(c, since)
            for r in rows:
                f.write(json.dumps(r | {"month": r["date"][:7], "capped": capped}, ensure_ascii=False) + "\n")
            dn.write(f"{c}\n")
            f.flush(), dn.flush()
            if n % 100 == 0:
                print(f"  {n}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
