# Detecting Critical Sentiment in Batik Workshop Reviews
## Analysis data and reproducibility checks

This archive contains the runnable analysis, an input schema, deterministic
tests using invented fixtures, and aggregate results. The baseline pipeline
runs without the parent TemaJelajah app, a model service, or an Internet
connection once its Python dependencies are installed.

### Reading the results

![Cumulative cases reached by rating and text rankings, with counts from a blinded audit](screening-audit.png)

- **Where the rating helps.** The 72 reviews below five stars contain 24 provisional cases. In 76 reads, starting with low ratings guarantees 24 and yields 24.1 on average. The combined text ranking reaches 23. Using text to break ties reaches 25 in this exploratory comparison.
- **Why the budget matters.** At 152 reads the combined text ranking reaches 31 cases, compared with 25.9 expected from ratings. These are illustrative reading budgets. No operator workload was measured.
- **What the labels mean.** The critical class combines 57 mixed reviews and one negative review. A blinded reader agreed on 29 of the 58 provisional cases. Two abstentions left 198 rated reviews. Sampling weights give a prevalence estimate of 3.96% and agreement of κ = 0.471. These labels remain provisional.

Rebuild the figure with Python and Matplotlib using `python -B plot_diagnostics.py`. It reads only the [budget grid](diagnostics/budget_grid.csv) and [audit counts](diagnostics/human_audit_strata.csv). See the [model estimates and intervals](diagnostics/human_audit_models.csv) for the uncertainty in the audit. Source reviews and row-level identifiers remain restricted.

### Contents

- `sentiment_benchmark.py` runs the archived main benchmark. `cohort.py`
  contains the cohort filters and leakage-group reconciliation used by it.
- `reviewer_sensitivity.py` produces the additional review diagnostics.
- `input_schema.json` documents the fields expected from the locally held
  frozen corpus. Each UTF-8 JSONL line is one input object.
- `aggregate_results.json` and `diagnostics/*.csv` contain aggregate counts and
  metrics. They provide expected outputs from the restricted study corpus.
  The provenance table groups coded venue, platform, batch proxy, broad
  declared locale (English, other, unknown), and text variant. The locale
  totals are also reported separately. More detailed locale strata can be
  generated locally from authorized data with `--detail-provenance`. Treat
  the finer table as restricted because some attribute combinations are rare.
- `test_reproduction.py` checks linked-group closure, conflicts, cohort
  exclusions, cross-venue bridge exclusion, non-interpolated AP, tie-aware
  yield, fixed-prediction group resampling, and held-out scoring on synthetic
  in-memory fixtures. These fixtures do not contribute to manuscript results.
- `requirements.txt` pins the numerical environment. `LICENSE` reproduces the
  original TemaJelajah code notice for the included cohort helpers.

### Run the synthetic checks

Use Python 3.13.5 and run these commands from the extracted archive directory.

```text
python -m pip install -r requirements.txt
python -B -m unittest -v test_reproduction
```

### Reproduce the study results with an authorized local copy

The exact run takes the retained `real_labeled.jsonl` in the original row order.
Its SHA-256 is
`ed5be0385fd434e43ddebac85c014f48cb50e881b7d86d89117337364965b6e8`.
Set the paths in these commands to the authorized local input and a separate
output location.

```text
python -B sentiment_benchmark.py --corpus /path/to/real_labeled.jsonl --output /path/to/output/main.json
python -B reviewer_sensitivity.py --corpus /path/to/real_labeled.jsonl --output /path/to/output/diagnostics
```

Create the parent directory for main.json before running. Compare aggregate
values with the supplied files, allowing for numerical roundoff across
operating systems and numerical library builds. The benchmark does not write
out review text, row or native identifiers, held-out row assignments, individual
scores, or model parameters. The companion emits aggregate CSV summaries only.
The code assumes the input was lawfully and appropriately obtained on the
local system. The source platforms are [Airbnb Experiences](https://www.airbnb.com/experiences)
and [Seek Sophie](https://www.seeksophie.com/). Their current public pages
cannot supply the exact frozen and labeled input.

### Cohort, split and metric details

The archived cohort contains 1,524 reviews. Six off-topic or explicitly
ineligible reviews and three records with ambiguous terminal ellipses are
excluded, leaving 1,515 reviews, including 58 with provisional mixed or
negative labels. The linked components join original audit groups, identical
normalized text, and repeated native review IDs within each source. Exact
duplicates or native identity matches with contradictory labels raise an
error. The resulting 1,511 groups remain intact in the grouped folds. Each
venue and historical batch proxy is held out in turn. Any members of the
held-out groups outside that fold are cleared from the training side.

The five-fold grouped split seeds `StratifiedGroupKFold` with 42. TF-IDF is
fitted within each training fold. The word features use 1-2 word n-grams
and the within-word character features use 3-5 character n-grams. Models use
balanced L2 logistic regression with C=1. The binary target treats mixed and
negative provisional labels as critical. 5 minus stars yields the ranking
baseline. Equal scores are handled together by non-interpolated threshold
average precision. The 5% budget uses the ceiling of 0.05 times the review
count and reports the lower, expected, and upper critical count when a tie
straddles the cutoff. The paired 2,000-draw bootstrap resamples linked groups
with a common sample for each model using seed 20261108. It holds the
out-of-fold predictions fixed. It does not estimate uncertainty from
refitting, prompt choices, label error, or sampling new venues.

The historical partitions are proxies defined by original row positions
1-800, 801-1,140, 1,141-1,252 and 1,253-1,524. They do not provide a verified
model backend, exact per-call prompt, or timing. The stored protocol asked an
external AI assistant to label the text with stars hidden. The reference
labels remain provisional. Positive means evaluation such as praise,
satisfaction or recommendation. Negative means dissatisfaction without
material praise. Mixed requires both material positive and negative content.
Neutral denotes factual content without evaluation. The protocol distinguished
an enjoyable learning challenge from criticism of instruction and did not
treat unevaluated limits such as a price or duration as negative evidence.
One author conducted a blinded audit of 200 sampled reviews. The aggregate counts and model scores are in `diagnostics/human_audit_strata.csv` and `diagnostics/human_audit_models.csv`. The audit did not involve independent adjudication by multiple raters.

### Access limits

The restricted corpus, review texts, excerpts, person or native review
identifiers, per-row labels, and predictions are excluded. Redistribution
rights for the review text have not been established. The supplied
invented fixtures exercise the analysis rules, while the aggregate files
enable inspection of reported counts and metrics. Exact reproduction of
the manuscript scores requires independently authorized access to the
frozen corpus.
