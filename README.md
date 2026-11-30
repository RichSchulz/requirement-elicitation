# Where Do Incomplete Contracts Come From? Requirement Elicitation in Custom Software

**Author:** Richard Schulz  
**Latest version (PDF):** [https://richschulz.github.io/requirement-elicitation/paper/main.pdf](https://richschulz.github.io/requirement-elicitation/paper/main.pdf)

## Overview

Why are contracts incomplete? Some contingencies cannot be anticipated in advance, but initial contracts also leave out requirements that could have been specified up front. This repository contains the working paper and Freelancer.com empirical analysis studying *requirement elicitation* in custom software, alongside the theoretical model and experimental design for a planned field experiment in Punjab, India.

## Repository layout

- `paper/` — LaTeX source (`main.tex`), compiled PDF (`main.pdf`), figures, and replication scripts for the tables and figures in Section 2 (`open_space.py`, `figure.py`, `post_completeness.py`, `recruiter_ratings.py`).
- `freelancer/` — Data-collection, LLM scoring, and analysis scripts for the Freelancer.com job-post sample (raw scraped data live in gitignored `data/freelancer/`).

## Building the paper

```bash
cd paper
pdflatex main.tex && pdflatex main.tex
```
