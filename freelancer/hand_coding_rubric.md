# Hand-coding rubric

You code freelance job posts from Freelancer.com. You see only the title and
the description, not the date or any machine labels. Code each post on its own,
without looking things up. About 2 minutes per post.

## Step 1: sheet.csv

**category_code.** The code (M01 to M92) from `categories.md` of the category
whose work is closest to what the post asks the freelancer to deliver. Judge the
main deliverable, not things the post mentions in passing. A WordPress site for
a restaurant is web development even if it also asks for a logo. Use NONE if no
category is reasonably close, e.g. video editing, photo retouching, data entry.

**feasibility_1_5.** Assume the client has answered every question a builder
would ask and provided any assets. How likely is it that a non-programmer, using
a current coding agent such as Claude Code, could deliver this to the client's
satisfaction in one working day?

- 1 = very unlikely: needs deep expertise, physical work, long iteration, or
  large scale
- 3 = maybe
- 5 = almost certainly

**completeness_1_5.** How fully the post specifies what to build: pages,
features, content, integrations, platform, look, data, scale, acceptance
criteria. Not price, deadline or who to hire.

- 1 = a one-line wish
- 3 = main features listed, many details open
- 5 = a builder could start without asking anything important

**notes.** Optional: anything unclear, or why a post was hard to code.

## Step 2: check.csv (only after finishing sheet.csv)

For each post you now see the category a model chose, with its description.
**fits_yes_partly_no**: does it describe the post's main deliverable?

## Rules

- Do not open `key.csv`.
- Code independently; do not compare with the other coder until both are done.
- Do not change sheet.csv after you open check.csv.
