"""Replicate Demirci, Hannane & Zhu (Management Science 2025) on our sample.

Their method: build a network of skill tags that co-occur in posts, find
communities with Louvain, assign each post to the community sharing most of its
tags, drop rare clusters (< 0.12% of posts), then label clusters
automation-prone (writing, software/app/web, engineering), manual-intensive
(data and office, video, audio) or image-generating (graphic design, 3D) from
their top tags (their Table C2). Two-way fixed-effects DiD on cluster x period
counts: ChatGPT from December 2022 (treated: automation-prone), image AI from
July 2022 (treated: image-generating); control: manual-intensive.

Differences from the paper: monthly sampled posts (estimated counts) instead of
every post by week and country, so cells are cluster x month; PPML alongside
their log specification. Freelancer auto-tags posts from 2026, so the network
is built on posts before --network-until and the cluster shares are checked by
year.

    python freelancer/demirci.py --data data/freelancer/monthly
"""

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 120)

# Their Table C2: most frequent tags per cluster, used to label our clusters
ANCHORS = {
    "3D Modelling": ["3D Modelling", "3D Rendering", "AutoCAD", "3D Animation", "Building Architecture",
                     "CAD/CAM", "3ds Max", "Interior Design", "3D Design", "Solidworks"],
    "Audio Services": ["Audio Services", "Audio Production", "Voice Talent", "Music", "Sound Design",
                       "Voice Artist", "Voice Over", "Audio Editing"],
    "Data and Office Management": ["Data Entry", "Excel", "Data Processing", "Web Search", "Web Scraping",
                                   "Copy Typing", "Virtual Assistant", "Word", "PDF", "Visual Basic"],
    "Engineering": ["Electrical Engineering", "Electronics", "Engineering", "Microcontroller",
                    "Matlab and Mathematica", "Arduino", "Mathematics", "PCB Layout", "Circuit Design",
                    "C Programming"],
    "Graphic Design": ["Graphic Design", "Photoshop", "Logo Design", "Illustrator", "Photoshop Design",
                       "Illustration"],
    "Software, App and Web Development": ["PHP", "HTML", "Website Design", "JavaScript", "Software Architecture",
                                          "Mobile App Development", "MySQL", "WordPress", "Android", "CSS"],
    "Video Services": ["Video Services", "Video Editing", "After Effects", "Video Production", "Animation",
                       "Videography", "2D Animation", "YouTube"],
    "Writing": ["Article Writing", "Content Writing", "Research Writing", "Copywriting", "Article Rewriting",
                "Ghostwriting", "Report Writing", "Technical Writing", "Research", "Blog"],
}
TYPE = {"Writing": "automation", "Software, App and Web Development": "automation", "Engineering": "automation",
        "Data and Office Management": "manual", "Video Services": "manual", "Audio Services": "manual",
        "Graphic Design": "image", "3D Modelling": "image"}
AIOE = {"Data and Office Management": 0.172, "Audio Services": 0.338, "Video Services": 0.657,
        "Software, App and Web Development": 0.882, "Engineering": 0.901, "Writing": 1.170}  # their Table C3

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/freelancer/monthly")
ap.add_argument("--network-until", default="2025-01", help="build the tag network on posts before this month")
ap.add_argument("--min-skill", type=int, default=10, help="posts a tag needs to enter the network")
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()
data = Path(a.data)

posts = pd.read_json(data / "projects.jsonl", lines=True)
cov = pd.DataFrame(json.load(open(data / "coverage.json"))).set_index("month")
posts = posts[posts.month.isin(cov.index)].copy()  # skip a month a crashed sampler left half-written
posts["w"] = posts.month.map((cov.id_hi - cov.id_lo) / cov.ids_drawn)
posts["skills"] = posts.skills.map(lambda s: sorted(set(s or [])))
print(f"{len(posts):,} posts, {posts.month.nunique()} months ({posts.month.min()} to {posts.month.max()})\n")

# 1. Tag network and communities, on pre-period posts
pre = posts[posts.month < a.network_until]
cnt = Counter(s for ss in pre.skills for s in ss)
keep = {s for s, n in cnt.items() if n >= a.min_skill}
G = nx.Graph()
for ss in pre.skills:
    for u, v in combinations([s for s in ss if s in keep], 2):
        G.add_edge(u, v, weight=G.get_edge_data(u, v, {"weight": 0})["weight"] + 1)
comms = sorted(nx.community.louvain_communities(G, weight="weight", seed=a.seed), key=len, reverse=True)
skill_c = {s: k for k, c in enumerate(comms) for s in c}
print(f"tag network: {G.number_of_nodes()} tags, {G.number_of_edges()} edges, {len(comms)} communities\n")


def assign(ss):
    hits = Counter(skill_c[s] for s in ss if s in skill_c)
    if not hits:
        return -1
    best = max(hits.values())
    return min(k for k, n in hits.items() if n == best)  # ties: the larger community


posts["cluster"] = posts.skills.map(assign)
share = posts[posts.cluster >= 0].cluster.value_counts(normalize=True)
posts.loc[posts.cluster.map(share).fillna(0) < 0.0012, "cluster"] = -1

# 2. Label clusters from their top tags against the paper's Table C2
rows = []
for k in sorted(share[share >= 0.0012].index):
    top = [s for s, _ in Counter(s for ss in posts[posts.cluster == k].skills for s in ss
                                 if skill_c.get(s) == k).most_common(10)]
    overlap = {name: len(set(top) & set(anc)) for name, anc in ANCHORS.items()}
    name, best = max(overlap.items(), key=lambda kv: kv[1])
    rows.append({"cluster": k, "label": name if best >= 2 else "other", "overlap": best,
                 "posts": int((posts.cluster == k).sum()), "top_tags": ", ".join(top)})
cl = pd.DataFrame(rows).set_index("cluster")
cl["ctype"] = cl.label.map(TYPE).fillna("excluded")
print("== Clusters (label = the paper's cluster sharing most top tags; check by eye) ==")
print(cl.sort_values("posts", ascending=False).to_string(), "\n")
cl.to_csv(data / "demirci_clusters.csv")
posts = posts.join(cl[["label", "ctype"]], on="cluster")
posts["ctype"] = posts.ctype.fillna("excluded")

posts["year"] = posts.month.str[:4]
print("== Cluster shares by year (auto-tagging check) ==")
print(pd.crosstab(posts.year, posts.label.fillna("unassigned"), normalize="index").round(3).T.to_string(), "\n")
print("== Tags per post by year ==")
print(posts.groupby("year").skills.apply(lambda s: s.map(len).mean()).round(2).to_string(), "\n")


def did(treated, start, label, end=None):
    """Treated type vs manual-intensive; cells = cluster x month."""
    x = posts[posts.ctype.isin([treated, "manual"])]
    if end:
        x = x[x.month < end]
    if not (x.month < start).any() or not (x.month >= start).any():
        print(f"   {label}: no months on both sides of {start}; skipped\n")
        return
    c = x.groupby(["label", "month"]).w.sum().unstack(fill_value=0).stack().rename("N").reset_index()
    c["treat"] = (c.label.map(TYPE) == treated).astype(int)
    c["post"] = (c.month >= start).astype(int)
    c["TxPost"] = c.treat * c.post
    g = pd.factorize(c.label)[0]
    m_ppml = smf.glm("N ~ C(label) + C(month) + TxPost", c, family=sm.families.Poisson()) \
        .fit(cov_type="cluster", cov_kwds={"groups": g})
    m_log = smf.ols("np.log(N + 1) ~ C(label) + C(month) + TxPost", c) \
        .fit(cov_type="cluster", cov_kwds={"groups": g})
    print(f"   {label}: {c.label.nunique()} clusters, {c.month.nunique()} months")
    for nm, m in [("PPML", m_ppml), ("log(N+1), their spec", m_log)]:
        b, se = m.params["TxPost"], m.bse["TxPost"]
        print(f"     {nm:22s} {b:+.3f} (SE {se:.3f})  = {100 * (np.exp(b) - 1):+.1f}%")
    # event study by quarter relative to the start month, quarter -1 omitted
    mi = pd.PeriodIndex(c.month, freq="M")
    c["q"] = ((mi - pd.Period(start, "M")).map(lambda d: d.n) // 3).astype(int)
    qs = sorted(set(c.q) - {-1})
    for q in qs:
        c[f"Tq_{q + 100}"] = c.treat * (c.q == q)
    m = smf.glm("N ~ C(label) + C(month) + " + " + ".join(f"Tq_{q + 100}" for q in qs), c,
                family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": g})
    es = pd.DataFrame({"q": qs, "coef": [m.params[f"Tq_{q + 100}"] for q in qs],
                       "se": [m.bse[f"Tq_{q + 100}"] for q in qs]})
    es.to_csv(data / f"demirci_es_{treated}_{start}.csv", index=False)
    print("     event study (PPML, quarters from start; -1 omitted):")
    print("     " + es.round(3).to_string(index=False).replace("\n", "\n     "), "\n")


print("== DiD, treated vs manual-intensive clusters (SEs clustered by cluster; few clusters, so treat as rough) ==")
did("automation", "2022-12", "ChatGPT, their window (to July 2023)", end="2023-08")
did("image", "2022-07", "Image AI, their window (to July 2023)", end="2023-08")
did("automation", "2022-12", "ChatGPT, whole sample")
print("   AIOE by cluster (their Table C3):", AIOE)
