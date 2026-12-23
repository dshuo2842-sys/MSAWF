# Checks for the revised experimental protocol

## Release scope

The public code contains MSAWF stage definitions, deterministic sampling,
offline evaluation, and accounting tools. The six comparison budgets can
be checked without training. Method names on a shared manifest identify
permitted comparisons. They do not imply that a corresponding external
trainer or published checkpoint is included. Training and evaluation CLIs
only initialize components. Loading model states needs the separately
maintained checkpoint package. Never infer historical results from unit tests.

## Partitions and support budgets

Use frozen, original record IDs across methods. In each setting, pass the
original source, full support pool, calibration (if applicable), and query
directions to `msawf.data.paper_partitions.audit_inputs` before sampling.
It compares valid directions and lengths, verifies digest matches directly,
and repeats the check at the model input limit. Resolve returned duplicates
before evaluation. Cross-partition overlap raises an error. An already
truncated input cannot establish equality of the untruncated originals.

| Setting | Groups | Distinct unordered sets | Support | Query |
|---|---:|---:|---:|---:|
| Two tabs | 100 | 99 | 100s | 1,200 |
| Three tabs | 100 | 100 | 100s | 1,100 |
| Four tabs | 100 | 100 | 100s | 1,100 |
| Five tabs | 100 | 100 | 100s | 1,300 |
| Mixed | 400 | 399 | 400s | 400 |
| Primary open world | 100 | 99 | 100s | 100 monitored + 800 background |

Here s is the number of support records per original group. The five-tab
source collection has 100 instances per combination. The full support
pool and deduplicated query contain 40 and 13 instances per combination.
`validate_five_tab_counts` checks these counts and the appendix holdout.
Under holdout the 20 listed ranks are excluded from both source and support.
The 80 remaining combinations retain all 100 sites. The seen and unseen
test sizes are 1,040 and 260. Use distinct training provenance for this split.

## Training and comparison checks

- One run shares the same initialization, test traces, and realizations of
  evaluation noise for paired methods. Use the same run seed and persistent
  root IDs. Training selection and evaluation randomness use separate domains.
- Stage II takes a source batch and a target batch at both weight endpoints.
  Its target stream is continuous across source epochs. For all reported pool
  sizes the final mini-batch has at least two records. The sampler rebalances
  singleton tails for BatchNorm on other, non-paper sizes.
- `msawf.evaluation.budgets.comparison_budgets` calculates updates,
  source/target uses and views for the six schedules. At 10 and 40 shots,
  MSAWF uses 11,790 and 14,140 updates, with 1,496,256 and 1,799,392 views.
  These are schedule counts, not timing measurements.
- The comparison coefficients are 0.25, 0.50 and 0.75. Fixed-Weight Bridging
  uses the two clean losses. Joint-Robust weights both complete objectives.
  FMWF+Aug-U reallocates the bridging updates to target adaptation.
  Their training pipelines are not part of this release.
- `msawf.data.defense_audit` records the reported settings and checks supplied
  defense replacement manifests. Each root occurs once, with 0, 1, 5 or 10
  defended replacements per group and 4,000 support records in total.
  Average the three defense-specific micro-F1 scores within each seed first.

## Scoring saved predictions

Scoring functions expect probabilities in [0,1]. A@K, precision, recall, F1
and area metrics are fractions. Multiply by 100 for percentage tables.
Degradation, early-decision rate, coverage, fallback, cap, no-decision
and observation ratio are already percentages. ADL is a packet count.

- Use one full run and one condition per call. Fixed-tab K is the tab count.
  `oracle_cardinality_accuracy` uses the true per-row size only for the
  separately labelled mixed-tab ranking diagnostic. The 0.5 threshold for
  micro scores accepts empty predictions and never uses the true count.
- Primary open-world A@2 scores only rows having monitored labels.
  `score_open_world` takes saved test arrays and 200 separate all-zero
  calibration targets with disjoint IDs. The third largest calibration
  maximum is the cutoff. Ties are rejected. Report the realized test FPR.
  The function returns trapezoidal PR area and average precision separately
  because the manuscript does not specify interpolation.
- For extended evaluation, set `extended=True`. Rejected rows count as empty
  website predictions. Reuse one calibration split across subgroups.
  The appendix specifies split seed 20261215, four groups of 300 monitored
  tests and 800 shared background tests. Preserve the original indices.
  A seed alone does not identify them. The base evaluator's uncalibrated
  micro scores are not the extended joint scores.
- `FixedPrefixEvaluator.collect` produces one offline replay per run and
  condition. Use that replay for every threshold and the disabled policy.
  The actual observation length includes inserted packets and excludes
  padding. At 6,200 packets a fallback uses the 5,000 prediction and charges
  6,200 observations. A trace below 3,000 has no decision. A@5, ADL and AOR
  are conditional on a decision and omitted if none is possible. The
  `a_at_5_all` denominator includes undecided episodes with zero credit.

## Uncertainty

Use sample SD across the five main runs. The separate significance analysis
takes six series of ten matched differences in percentage points.
`paired_comparisons` uses 20,000 percentile draws, 1,024 sign assignments,
and Holm correction. Its bootstrap seed is explicit. The configuration flag
`training.paired_significance` permits separately documented seeds for this
analysis. No unreported historical seed is supplied here.

For the extended analysis, group rows in two-, three-, four-, five-tab and
background order. Reuse each draw from `paired_stratified_indices` across
methods, conditions and runs. Reuse the same background for every subgroup
and include it only once overall. Use fixed thresholds. Compute each run's
F1 before taking the mean, then take the 2.5th and 97.5th percentiles of
the 20,000 paired replicate statistics.
