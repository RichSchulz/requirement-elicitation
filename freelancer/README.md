# Freelancer.com: can we measure agent exposure of job posts?

A feasibility check for a writing-sample paper on agentic coding and the demand
for outsourced software work. Example data only: one random sample per June,
2023 to 2026. Output goes to `data/freelancer/` (gitignored).

```bash
python freelancer/sample_projects.py --months 2023-06 2024-06 2025-06 2026-06 --n-ids 4000
python freelancer/score_exposure.py --per-month 80 --retest 48   # uses `claude -p`
python freelancer/describe.py
python freelancer/score_exposure.py --all --model haiku --out scores_all.jsonl --workers 4  # rerun to fill failed calls
python freelancer/analyze.py      # writes vol_*.csv, es_tasktype.csv, boot.csv
python freelancer/figures.py      # fig_volume_by_feasibility.png, fig_event_study.png

# exposure from published usage data (see "Exposure from the literature")
python freelancer/classify_aei.py --workers 4      # rerun to fill failed calls
PYTHONPATH=freelancer python freelancer/analyze_aei.py
python freelancer/hand_coding.py make             # blind coding sheets; `score A.csv B.csv` afterwards
python freelancer/demirci.py --data data/freelancer/monthly

# panels of clients and freelancers, then bids on the monthly sample (one rate limit, so in turn)
python freelancer/fetch_clients.py --pause 3
python freelancer/fetch_freelancers.py --per-group 600 --pause 3
python freelancer/fetch_bids.py --data data/freelancer/monthly --all-posts --per-month 150 \
    --workers 1 --pause 3
# every monthly post, from title and description only
python freelancer/score_exposure.py --data data/freelancer/monthly --all --text-only \
    --model haiku --out scores_text.jsonl --workers 4
python freelancer/analyze_monthly.py   # feasibility x half-year, writes monthly/es_monthly.csv

# every month, slowly and resumably (rerun to continue; done months are skipped)
python freelancer/sample_projects.py --from-month 2022-01 --to-month 2026-09 \
    --n-ids 2000 --pause 1.5 --out data/freelancer/monthly
```

## Getting the posts

The public API (`/api/projects/0.1/`) needs no login for past projects. Each
project has its full description, skill tags, fixed or hourly, budget, currency,
bid count and status. `projects/{id}/bids/` also returns bids on closed
projects, without logging in.

**Use ID lookup, not search.** `projects/all` stops after about 1,800 results
and ignores `to_time`, so it cannot list a month. Project IDs are sequential,
so `sample_projects.py` finds a month's ID range by bisection on
`time_submitted` and draws IDs uniformly from it.

**Two counts per month.** The width of the ID range counts every project
created, deleted or not. The share of drawn IDs that resolve says how many are
still public. The two move differently, so record both (`coverage.json`).

**Skill tags changed in 2026.** Posts average about 7.5 skills in June 2026 and
4.6 before, apparently because the platform auto-tags them. Category trends
built from tags depend on the assignment rule (any-skill vs. modal skill flips
whether software looks less or more hit than design), so classify the category
from the post text instead. Many "Websites, IT & Software" posts are SEO or
marketing; the scorer's `task_type` separates them.

## Scoring exposure

`score_exposure.py` sends batches of 16 posts to `claude -p` with tools off and
a JSON schema. Both main scores describe the task and are judged against
today's agents, so a 2023 post and a 2026 post are measured by one standard:

- **feasibility** (1-5): with every question answered, could a non-programmer
  with a coding agent deliver it in a working day?
- **completeness** (1-5), and **completeness_share**: the model lists the 4-8
  decisions a builder must settle and marks each settled, partly, or not.
- **ai_drafted** (1-3): whether the post text itself looks AI-written. Post
  length doubles between 2023 and 2026, so completeness has to be read
  conditional on this.

`--retest` scores a subset again in different batches to measure how stable
the scores are. Before using the scores in a paper: hand-code a few hundred
posts, and check feasibility by running an agent on a sample of
self-contained posts.

Check Freelancer's API terms before a full pull.

## First results (22 Oct 2026 pull, seed 20261022)

- 16,000 IDs drawn, 7,100 visible posts. Created per June (ID-range width):
  128k (2023), 111k (2024), 98k (2025), 69k (2026). Visible share 39% to 48%.
- 320 software-tagged posts scored, 80 per June; 238 are actual software work.
- **Stable:** re-scored in new batches, feasibility r = 0.96, completeness
  r = 0.84, completeness_share r = 0.87, task type agrees 94% (n = 48). This is
  one model agreeing with itself, not validity.
- **Sensible ranking:** mean feasibility is highest for design-to-code (4.3),
  new websites (3.8) and bug fixes (3.6), lowest for mobile apps and consulting
  (2.0). High-feasibility posts have lower budgets ($50-132 vs. $175-250).
- **Two separate dimensions:** feasibility and completeness correlate at 0.33,
  and all four high/low cells have posts.
- **Contract form:** 5% of high-feasibility, high-completeness posts are hourly,
  vs. 16-22% in the other cells. In line with Bajari-Tadelis, but only 38 posts.
- **Problem:** mean completeness jumps from about 2.2 (2023-25) to 3.1 (2026),
  together with ai_drafted and post length. Among posts that look human-written
  it does not rise (few posts). Posts look more complete because AI writes
  them, so measure completeness on pre-period posts, or at the level of task
  type and skill, rather than post by post over time.

## The planned design on the full sample (all 7,099 posts, Haiku)

Haiku agrees with Sonnet on the 320 posts both scored (feasibility r = 0.85,
task-type means r = 0.99), so the full sample uses Haiku. About 1 in 5 headless
calls returned nothing on the first pass; a second run filled them.

3,918 posts are software work. Exposure is post-level feasibility, whose mean
does not drift before 2026, and task-type feasibility measured on June 2023
posts. Outcomes are estimated posts created per cell (visible posts x the
month's IDs per draw). June 2024 is the placebo year.

- **Volume.** Indexed to June 2023, agent-doable posts (feasibility 4-5) are at
  39 in June 2026, hard ones (1-2) at 76. PPML on feasibility x year cells:
  -0.26 per feasibility point in 2026 (bootstrap 95% CI -0.34 to -0.16);
  2024 +0.02 and 2025 -0.03, both with CIs that include zero. Within budget
  bands (band x year FE): -0.26. Task-type exposure from June 2023: -0.14 per
  SD in 2026 (p = 0.04), 2024 and 2025 near zero, 11 task types only.
- **Mechanism.** Completeness enters as a within-year rank, which removes the
  AI-drafting drift but assumes the true distribution of completeness is
  stable. Feasibility x completeness x year: -0.11 (2025) and -0.14 (2026), CIs
  exclude zero. **But 2024 is already -0.05 (CI -0.10 to 0.01): a possible
  pre-trend.** On human-drafted posts with raw completeness, agent-doable
  complete posts fall most (to 8), but only 207 such posts in 2026.
- **Bids.** Agent-doable posts get fewer bids from 2025 (-0.14 log points per
  feasibility point in 2026, p = 0.02).
- **Budget and contract form.** Budgets: no clear change. Hourly share rises
  slightly with feasibility (+0.035 per point in 2026), but 2024 and 2025 are
  similar, so there is no clear break.

Caveats: one June per year; cells assume deletion does not differ by
feasibility; the LLM scores are not yet validated against hand-coding or
against an agent actually building the job.

## Countries (clients and freelancers)

Client country comes from `owner_info` in the project lookup (6,779 of 7,172
posts). Freelancer country needs `projects/{id}/bids/` with user details, one
call per 100 bids; the bid's own `bidder_country` is empty. That endpoint
rate-limits (HTTP 429) after roughly 850 projects, so a full pull has to run
slowly or with an API key. `sample_projects.py` now looks up 100 IDs per call:
with detail fields the endpoint returns at most 100, which had dropped 72
posts (1%, mostly 2026).

First look (`countries.py`; 34,959 bids on 846 software posts: 413 from 2023,
134-154 from each later June):

- About 70% of bids come from South Asia, in every year and at every
  feasibility level. The South Asian share does not change on exposed posts
  (feasibility x 2026: -0.007, SE 0.015). Neither does the share from
  freelancers with no reviews.
- So the workers are not displaced by other workers. The jobs go, and since
  most bidders are South Asian, most of the lost work is theirs.
- Clients: the fall in agent-doable posts is similar for high-income and South
  Asian clients (difference in 2026: +0.02, SE 0.08). South Asian clients' share
  of software posts rises from 30% to 36%.
- 256 bids are marked awarded; 61% go to South Asian freelancers, with no trend.

## Exposure from the literature

The post-level feasibility score is an LLM's opinion of what agents can do,
which is the weakest point for a referee (e.g. Mouchel, Bouquet & Sheffi 2026
argue exposure should come "from evidence, not model priors"). So the LLM now
only classifies, and exposure comes from published data.

**Occupation and O\*NET task measures don't separate software jobs.** In
Eloundou et al.'s task labels, human raters mark 93% of software tasks exposed;
occupation means run 0.83-0.94. O\*NET task statements are generic ("Design,
build, or maintain Web sites"), so nearly all posts would map to two or three
tasks. Felten et al.'s AIOE is per occupation. Fine for software vs. other
work, useless within software.

**Anthropic Economic Index request categories do.** The Index clusters real
Claude traffic into a hierarchy of request categories, many of which are
freelance jobs ("Create complete websites or multi-page web projects with full
code", "Create and debug web scraping scripts"), and publishes usage measures
per category (`exposure_lit/`, CC-BY):

- August 2025 1P API: hierarchy 31 > 92 > 383 with descriptions; per category,
  the automation share (directive or feedback-loop conversations).
- February 2026 1P API: 80 middle-level categories, re-clustered (names do not
  match August); task success, AI autonomy (1-5), and speed-up, log(60 x hours a
  professional needs alone / minutes the user spent with Claude; units from the
  v4 appendix prompts).

`classify_aei.py` assigns each software post an August leaf (stage 1 picks the
top level, stage 2 a leaf inside it) and a February category. Skill tags are
left out of the prompt because of the 2026 auto-tagging. Caveats to state: the
Index measures are themselves Claude classifying conversations; they are
measured after agents arrived, so they are treated as fixed task traits (as
Eloundou's 2023 labels are); API users are not Freelancer clients.

**Validation.** `hand_coding.py make` draws 50 posts per June for two coders,
blind to year and labels (`hand_coding_rubric.md`): Index category, feasibility,
completeness, then a check of the model's leaf category. `score` reports
LLM-coder and coder-coder agreement by year.

**Anchor: Demirci, Hannane & Zhu (Management Science 2025).** Their "undisclosed"
platform's tags (Copy Typing, Article Rewriting, Video Services, English (US)
Translator) and 4.5 tags per post match Freelancer.com. `demirci.py` replicates
their Louvain tag clusters, labels them from their Table C2, and runs their
DiD (ChatGPT from December 2022; image AI from July 2022) on the monthly
sample. On the June sample alone the clusters already reproduce their table
(software, graphic design, writing, data and office, video, 3D, plus a
marketing cluster they exclude).

**Replication result (monthly sample, Jan 2022 to Feb 2024, 17,562 posts).**
Seven Louvain communities on 626 tags; six map onto their Table C2 with 6 to 10
of 10 top tags shared, the seventh is marketing (excluded, as in the paper).
Two differences: audio merges into video, and electrical engineering into 3D,
so there is no separate engineering cluster. Tags per post are stable (4.4 to
4.5), so tag-based clusters are fine before 2026 auto-tagging.

| | Ours: PPML | Ours: log(N+1), their spec | Paper |
|---|---|---|---|
| ChatGPT, automation-prone vs manual, to July 2023 | -14.9% (SE 0.07) | **-19.2%** (SE 0.11) | -21% |
| Image AI, image vs manual, to July 2023 | +1.7% | +0.9% | -17% |
| ChatGPT, to Feb 2024 | -16.3% | -19.8% | |

Pre-ChatGPT quarters are flat (+0.01 to +0.02) and the drop shows up in the
first quarter after release (-0.13), so the ChatGPT result replicates on
sampled data. The image AI result does not. Possible reasons: only six
pre-period months (our sample starts January 2022), graphic design and 3D
grew over 2022 relative to video (graphic design's share went from 0.14 to
0.17), and our image group also contains electrical engineering. With four
clusters the SEs are only rough.

**Full sample (all 57 months, Jan 2022 to Sep 2026, 47,609 posts).** On the
full sample the window estimate is -21.8% (log spec; PPML -14.1%), but the
pre-period is noisier (quarter -2: +0.10). Over the whole sample, PPML gives
-39% and the log spec -44%. Before reading anything into that:
**auto-tagging starts in July 2025, not 2026.** Tags per post are 4.6 every
month through June 2025, then 7.1 to 7.7. The event study gap widens steadily
before the break (-0.34 in quarter 3, about -0.4 through quarter 9, i.e. to
mid-2025), then falls faster from quarter 10 (-0.55 to -1.10), exactly when
the tagging changes. So the clean long-run estimate is about -30% to -35% by
mid-2025. From July 2025 on, tag-based clusters need a fix, e.g. assigning
posts from their text or using only the client's first tags. The software
share (0.47 in 2022, 0.29 in 2026) and video's rise (0.04 to 0.10) after
mid-2025 are partly tagging.

### First results with the Index categories (June sample, 3,961 software posts)

- Classification ran without failed calls. 12% of software posts fit no
  category (video, photo, design jobs the earlier task-type pass kept); that
  share is higher in June 2023 (19%) than later (10-12%), to be checked.
- **The Index measures do not predict where posts fell.** PPML on category x
  year cells, measure standardised, SEs clustered by category, 2026
  coefficient: automation share -0.01 (Aug leaf, 67 categories), +0.04 (Aug
  middle), +0.04 (Feb); task success +0.21 (p = 0.17); AI autonomy -0.10;
  speed-up +0.18 (p = 0.10, and already +0.11 in 2024); usage volume -0.11
  (p = 0.35).
- **Our feasibility score does, on the same categories:** June 2023 mean
  feasibility per February category, -0.17 (2025, p = 0.03) and -0.31 (2026,
  p = 0.001), 2024 -0.04.
- The two barely correlate: across categories, mean feasibility vs. automation
  share 0.24 (Aug middle), vs. Feb measures -0.26 to 0.08.
- Why the Index measures may miss it: they describe how Claude is used *given*
  that someone brings it the task (API automation share is about 0.83
  everywhere, SD 0.09), not whether a non-programmer can replace a hired
  freelancer with it. They are a usage measure, not a substitutability measure.
  Worth saying in the paper, and it makes the hand-coding and build test (which
  check feasibility directly) more important, not less.

## How freelancers adjust (panel, pull started 23 Oct 2026)

`fetch_freelancers.py` follows 1,200 freelancers who bid on our June 2023
software posts: 600 drawn from the 3,574 South Asian bidders, 600 from the
1,489 others. Per freelancer: the current profile; every review since January
2022 (completed jobs, with the project's title, skills, budget and type); and
the projects they bid on in each March, June, September and December from 2022
to 2026 (19 snapshots).

What the public API allows:

- The bid search (`bids/?bidders[]=`) needs a login (401). `projects/?bidders[]=`
  does not, and lists the projects a user bid on, newest first, filterable by
  posting time. It returns no bid amounts, and at most 100 per call. Where a
  snapshot hits 100 (agencies bid on up to ~1,000 a month), `n_est` scales
  by the share of the month the 100 cover. Checked against our sampled bids:
  every known bid is found in a narrow window.
- Closed or suspended accounts never show up as such (0 of 1,200), so exit
  has to be measured from activity: no bids, no new reviews.
- `hourly_rate` is in USD whatever the account currency (medians: $15 South
  Asia, $20 elsewhere). 18% of South Asian panel members are corporate
  accounts (agencies), vs 6% of the others.
- June 2023 is the month that defines the panel, so every panel member bid
  then: compare later snapshots with the other pre-period ones, not with June
  2023.

Outcomes this allows, by region and by how exposed a freelancer's 2022-23 bids
were: bidding activity and exit; where the bids go (exposure and category of
the projects bid on; titles and skills, with skills auto-tagged from July
2025); jobs won and the budget and type (hourly or fixed) of the work they
complete. After the panel, `fetch_bids.py --all-posts` pulls bids on 150
monthly posts per month in every category, with bid amounts and bidder
countries.

**Rate limit.** About 900 calls in 25 minutes at a 1.5 s pause, then HTTP 429
with no Retry-After (the same wall the first bid pull hit at ~850 projects).
`get()` now waits out a 429 (up to 15 minutes a try, 30 tries), multiplies the
pause by 1.5 after each one, and creeps back to the requested pause by 2% per
successful call. Pulls run at a 3 s pause, one at a time.

## Clients: what does the same client still outsource? (test for the contracts story)

The public API hides project owners (`owner_id` empty, `projects/?owners[]=`
403), so full posting histories are out. Reviews carry both sides, though.
`fetch_clients.py` takes the clients who hired on our sampled 2022-23 posts
(17% of posts lead to a reviewed hire; `reviews/?projects[]=`, 100 posts a call),
then every hire each client reviewed (`reviews/?from_users[]=`): project title,
full description, skills, budget, contract type, freelancer, back to 2019. The
outcome is completed hires, not posts: what the client still pays a freelancer
to do. With client fixed effects, AI-drafted posts and changes in who uses
the platform drop out. Scored text-only like the monthly sample, the
prediction to test is that from 2025 the same client's hires shift away from
well-specified, agent-doable work, with no shift in 2024, and towards hourly
contracts.

## Returns to communication: review ratings and text (pull started 25 Oct 2026)

Every completed review also carries the client's ratings on communication,
quality, expertise, professionalism and hire-again (1-5), on-time and on-budget
flags, and the review text. The first pulls kept only the overall rating, so
`fetch_reviews.py` refetches the reviews of both panels with everything the API
returns: about 3,300 calls for the 3,030 clients, about 1,500 for the 1,200
freelancers, 4-5 hours at a 3 s pause. Output goes to `reviews/clients.jsonl`
and `reviews/freelancers.jsonl` (join to the hires on `project_id`; dedupe on
`id`). Tests, in order:

1. Rehiring: does a hire's communication rating, net of its quality rating,
   predict the same client hiring the same freelancer again, and more so from
   2024? Needs only the client refetch.
2. Freelancer outcomes: do panel freelancers rated high on communication
   before 2024 keep more of their work afterwards?
3. Review text: does the share of reviews praising understanding the brief or
   communication, rather than the technical work, rise after 2024?

Expect inflated ratings (mostly 5 across the board), so the usable variation is
communication minus quality within a review.

`run_pulls.sh` runs the remaining pulls in sequence (the freelancer panel, the
two review refetches, then the monthly bid pull) under `caffeinate`. Each step
is resumable and restarts itself after five minutes if it dies; within a step,
`get()` already waits out network loss and rate limits. A hard stop can leave
half a line at the end of a `.jsonl`; the pullers cut it off on restart.

## Preliminary results (24 Oct 2026; half the monthly posts scored)

**Monthly posts, text-only scores** (23,089 of 47,609 scored, in random order;
weights rescaled by the scored share per month). The task type `other` has to
go: it falls from 43% of posts (2022) to 25% (2026) and its posts change
character, from "Project for X" invites (median 116 characters) to long posts
(970). On the 7,679 substantive software posts, PPML per feasibility point,
half-years, reference 2023 (SEs scaled for overdispersion):

| | 2022a | 2022b | 2024a | 2024b | 2025a | 2025b | 2026a | 2026b |
|---|---|---|---|---|---|---|---|---|
| all | -0.07 | -0.03 | -0.14 | -0.13 | -0.18 | -0.32 | -0.34 | -0.39 |
| within task type | -0.06 | -0.03 | -0.14 | -0.14 | -0.20 | -0.36 | -0.39 | -0.45 |
| human-drafted only (3,280) | -0.13 | -0.11 | -0.11 | -0.06 | -0.18 | -0.13 | -0.28 | -0.38 |

SEs 0.05-0.10. The gradient is there and steepens through 2026. In all posts
it starts in 2024, before coding agents. On human-drafted posts 2022 and 2024
look alike and 2023 is high, so part of the 2024 step may be AI-drafted posts
scoring lower. Mean completeness rises from 1.8 to 2.8 and ai_drafted from
1.05 to 1.92, as before.

**Clients** (63,951 reviewed hires by 3,030 clients, 2019-2026; no LLM scores
yet). The clients were selected for hiring in 2022-23, so hire counts peak then
by construction. Within client (client FE, 1,220 clients who hire before and
after 2024, ref 2023): the hourly share is about 0.04 below 2023 in *every*
other year (2019-22 and 2025-26 alike), so there is no post-agent shift towards
hourly contracts. Log budget +0.10 (SE 0.04) in 2025, otherwise flat. 2026 is
incomplete (reviews lag the hire). Next: score the hires (queued after the
monthly scoring) and test whether the same client's hires shift away from
high-feasibility, high-completeness work.

### Full monthly sample (25 Oct 2026; 47,606 of 47,609 posts scored)

`analyze_monthly.py`, 15,856 software posts (task type from the text, without
`other` and `non_software`), PPML per feasibility point, ref 2023:

| | 2022a | 2022b | 2024a | 2024b | 2025a | 2025b | 2026a | 2026b |
|---|---|---|---|---|---|---|---|---|
| all software | -0.09 | -0.02 | -0.10 | -0.13 | -0.19 | -0.29 | -0.35 | -0.43 |
| within task type | -0.07 | +0.01 | -0.12 | -0.15 | -0.19 | -0.32 | -0.40 | -0.47 |
| human-drafted | -0.15 | -0.09 | -0.06 | -0.07 | -0.15 | -0.17 | -0.32 | -0.40 |
| human-drafted, within task type | -0.12 | -0.05 | -0.08 | -0.12 | -0.17 | -0.22 | -0.36 | -0.47 |
| fixed-price only | -0.09 | -0.02 | -0.11 | -0.15 | -0.21 | -0.29 | -0.37 | -0.44 |

SEs 0.04-0.08 (human-drafted 0.03-0.16). Estimated posts, 2023 = 100: in 2026,
feasibility 4-5 at 27, 3 at 35, 1-2 at 62. Reading: 2023 is a high point for
agent-doable work (2022 is below it in every row), the gradient opens in 2024
by about as much as 2022 sat below 2023, then steepens from mid-2025 and
roughly doubles in 2026. On human-drafted posts 2024 sits at the 2022 level,
so the clear break is 2025-26. Not a clean pre-trend either way: the
paper should show the whole path and date the acceleration, not claim a
single break.

## Contractibility, timing, communication (scored 4-5 Nov 2026)

- `score_contract.py` scores open space (decisions left open, inferable or not, options, cost of a wrong
  guess) and task contractibility (spec ex ante, verifiable, iterations, overall 1-5) plus effort, with Haiku.
  Sets: monthly software posts (15,847) and a non-software placebo (3,986); client panel software hires
  (13,526); freelancer panel jobs (8,010, at most 4 per freelancer and year, texts from `fetch_job_texts.py`).
  `run_contract.sh` runs the chain, resumable. Test-retest on 300 posts: r = 0.83 for contractibility.
- `analyze_contract.py`: holding feasibility and effort fixed, more contractible posts *gain* from mid-2025, but
  the jump also shows in non-software posts and vanishes in human-drafted posts; median post length doubles in
  2025 Q3-Q4 (new posting flow, AI-written text). Read: no robust contractibility gradient beyond feasibility and
  size. The feasibility gradient survives holding contractibility and effort fixed, also in human-drafted posts;
  larger jobs gain relative to small ones from 2024.
- `analyze_monthly.py` (timing, placebo): the software feasibility gradient keeps steepening through 2025-26;
  non-software posts show a small, flat one (about -0.08 from 2024).
- `analyze_communication.py`: reviews mentioning communication rise (19% to 30% of first jobs, 2021-2025), but
  communication does not predict rehiring, before or after 2024, nor by contractibility.
- `analyze_freelancers.py`: South Asian freelancers' completed jobs fall less than others' (+0.43 log points
  relative, 2025); no difference in the contractibility of the jobs they do.
- `analyze_revealed.py` (contract choices instead of post text): the text contractibility score predicts hourly
  contracts in the expected direction but weakly (-0.8 pp per point, base 11%), and not scope growth (paid > 1.05 x
  bid), which tracks size. Hourly software posts fall less than fixed-price ones from mid-2025 (+0.16 to +0.30 log
  points), but not once feasibility and effort are held fixed, and the hourly share rises about as much in
  non-software posts (difference +0.5 pp, SE 1.0). Same clients: no shift to hourly or scope growth. The
  feasibility gradient shows within fixed-price and within hourly posts.
- `robustness.py` (6 Nov 2026): holding post-length deciles fixed roughly halves the software feasibility gradient
  (2026: -0.18 to -0.21 per point with effort, vs. -0.43 raw) and removes the 2024 part; up to June 2025 the
  estimates match the full sample. Bootstrap, 100 draws resampling posts within month: model SEs are about right
  or conservative (robust bootstrap SE / model SE 0.6-1.3); the plain bootstrap SD for contractibility is inflated
  by a few draws with near-empty cells. Pre-period: feasibility 2022a -0.09 (0.03), and -0.15 (0.03) among
  human-drafted posts, so the 2023 reference is not clean.

## Second try at contractibility (pre-specified 7 Nov 2026, before running)

The first round found no contractibility gradient beyond feasibility and size, but the text measure moves with
AI-written posts and the 2025 posting flow. Tests in `contract_tests.py`, all reported whatever they show:

1. **Interaction.** Substituting a freelancer with an agent needs a task an agent can do *and* a client who can
   say what they want. So the feasibility gradient should be steeper in contractible work. Feasibility | effort
   by half-year, separately for high- and low-contractibility posts, with contractibility measured before the
   text changed (cell means from 2022-23, below) and per post up to June 2025.
2. **Contractibility fixed before the change.** Each task cell (task type x effort) gets its 2022-23 mean, so
   later changes in how posts are written cannot move it. Two measures: the LLM contractibility score, and bid
   dispersion (SD of log bid amounts on fixed-price posts with 5+ bids: bidders disagree about cost when scope is
   unclear). PPML per SD of the cell measure, holding feasibility and effort fixed.
3. **Bid dispersion per post**, validated against the text score in 2022-23, then the same event study.
4. **Contracting outcomes of the hires that remain** (the bootcamp's list of contracting outcomes, as far as the
   platform shows them). If what clients still outsource is the hard-to-specify part, the same clients' software
   hires from 2025 should show more scope growth (paid > 1.05 x bid), more incomplete jobs, more reviews about
   understanding requirements, lower communication ratings, and more rehiring of the same freelancer (relational
   contracting). Client fixed effects, year effects, ref 2023, with and without feasibility and effort. On the
   monthly sample: the share of software posts that end in a hire, by cell contractibility.

Read as support if tests 1-2 show contractible work falling more from 2025b, at the 5% level, with both cell
measures pointing the same way, and test 4 moves in the predicted direction. Mixed or null results are reported
as such.

Results (`contract_tests.py`, 7 Nov 2026; `monthly/contract_tests.csv`). By the rule above: **not supported.**

1. Interaction: with cells split on 2022-23 bid agreement, the feasibility gradient is steeper in contractible
   cells, -0.23 (0.09) in 2025b, -0.22 (0.10) in 2026a, -0.29 (0.16) in 2026b, but the gap already runs at -0.1
   in 2022b-2025a. With cells split on the LLM score: -0.24 (0.16) in 2026b, near zero before. Per post up to
   June 2025: no sign.
2. Cell contractibility, holding feasibility and effort fixed: LLM score -0.09 to -0.12 per SD from 2025b, not
   significant; bid agreement zero. Without the effort control the LLM cell score falls from 2024 (-0.16 to
   -0.34), which is the size shift again (cells are task type x effort).
3. Bid dispersion does not track the text score in 2022-23 (-0.002, SE 0.009) and is flat over time. The two
   cell measures correlate -0.16, so they do not agree on which work is contractible.
4. Same clients' hires: no change from 2024 in scope growth, incomplete jobs, reviews about requirements,
   communication ratings or rehiring. Not in the pre-specified list: posts in high-contractibility cells end in a
   hire far more often (30% vs. 13%), and the gap widens from 2025b (+0.11, SE 0.04).

## Facts for the incomplete-contracting proposal (7 Nov 2026)

`proposal_facts.py` (posts to June 2025; CSVs in `proposal/`): software posts leaving more decisions open end in a
hire less often (40% vs. 16%, fewest vs. most open third; about 8 pp with task type, effort and feasibility
fixed); same clients' fixed-price hires are paid below the agreed bid more often (6% to 15%) and left incomplete
more often (4% to 10%); scope growth is unrelated. Bidders with no reviews win 1.3 (India) and 5.9 (elsewhere)
per 1,000 bids, against 8.4 and 13.8 with 1-5 reviews. Which decisions posts leave open, by task type.
