# Operational monitoring blueprint

## Implemented and verified

`python -m src.monitor` compares two numeric-feature CSV files and writes a JSON
report. It does not contact a production service, retrain a model, or change a
deployment. Reference quantile boundaries come exclusively from the training
window. Identical boundaries score the current window, with negative/positive
infinity tails retaining observations outside the original range. Duplicate
quantile boundaries are collapsed. When a boundary equals a repeated reference
value, its next representable larger value is added as a second boundary, isolating
that point mass. This prevents a heavily zero-valued feature from placing both
zeros and every positive value in one bin. Constant reference features likewise
receive a separate bin that detects movement in either direction, including an
adjacent representable value. The actual bin count can differ from the requested
quantile count; fitted edges in the report record the exact partition.

For each feature, let p and q denote normalized reference/current bin counts
after adding 0.5 to each count. PSI = sum((q - p) * ln(q / p)). The script also
reports two-sample KS statistic D, its asymptotic p-value, Holm-adjusted p-values
across the numeric comparisons, and missing-value rates. It flags PSI >= 0.20,
KS D >= 0.10, or an absolute null-rate change >= 0.05. These are initial engineering
screening thresholds, not established credit-risk guarantees. Alerting uses effect
sizes, not p-values; p-values are diagnostic. KS p-values assume independent
observations and continuous distributions, so they are especially approximate
for discrete repayment-status codes or repeated customers.

Threshold comparisons use a tolerance no larger than 1e-12, also capped at
1e-12 times the threshold, to avoid dropping an exact 0.10 KS change or 0.05
missingness change because of floating-point rounding. A zero statistic cannot
cross a positive threshold, including an unusually small configured threshold.
Count smoothing can yield nonzero PSI for identical proportions at unequal sample
sizes, particularly with sparse bins. Validate bin counts and alert thresholds
against representative window sizes; PSI is not a calibrated significance test.

Both windows need at least 500 rows. PSI/KS additionally need at least 500 non-null
observations per feature. Insufficient windows produce explicit incomplete status,
not a green health verdict. Missingness alerts can still fire when total sample
sizes are adequate but too few non-null values remain. Infinity, complex values,
booleans, duplicate or unnamed CSV headers, and incompatible schemas are rejected.
Window/bin settings must be integers of at least two, and thresholds must be
finite positive numbers (KS and missingness thresholds cannot exceed one).
Finite inputs whose quantile interpolation overflows are rejected with a request
to rescale the feature. The output path must differ from both input CSV paths.
JSON retains fitted bin edges and sample counts for auditing.

```bash
python -m src.monitor --reference results/train_features.csv \
  --current results/current_features.csv --output results/drift.json \
  --columns LIMIT_BAL BILL_AMT1 PAY_AMT1
```

These example CSV paths must be supplied by the caller. Use training features as
reference; omit the target, ID, and excluded demographics. Without `--columns`,
all numeric reference columns are selected, so passing the original raw CSV could
accidentally include fields that are not model inputs. For this project, apply the
implemented numeric detector to the 13 numeric features in `src.config.NUMERIC`.
The six repayment-status codes are modeled as categorical: their category-frequency
PSI and unknown-code rate checks are proposed separately and are not implemented
by this demonstration. Do not interpret KS p-values on their tied codes as a
continuous-distribution test.

Reproduce the project demonstration after downloading the dataset:

```bash
python scripts/demo_monitoring.py
```

This creates `data/monitor_reference.csv` from training rows,
`data/monitor_current.csv` from validation rows, and
`data/monitor_shifted.csv` from a seeded training-only sample. It writes
`results/drift_reference.json` for the cross-sectional training/validation
comparison and `results/drift_shifted.json` for the synthetic intervention.
The intervention multiplies LIMIT_BAL by 3 and removes BILL_AMT1 from the first
10% of sampled rows. Neither experiment measures real temporal drift; the test
partition and labels are not used. Source descriptions are embedded in the JSON.

Measured demonstration (17,923 reference rows; 6,096 current rows):

| Comparison | Measured result | Detector outcome |
|---|---|---|
| Training versus validation, 13 numeric features | Maximum PSI 0.006908; maximum KS D 0.026606 | No configured thresholds crossed. This does not establish production stability. |
| Synthetic LIMIT_BAL x3 | PSI 3.397541; KS D 0.452935 | Both PSI and KS effect-size alerts. |
| Synthetic BILL_AMT1 missingness | 609/6,096 missing (9.9902%); reference 0% | Null-rate-change alert. The remaining observed values have PSI 0.000497. |

The synthetic current sample overlaps the training reference by construction;
its KS p-values are not used for inference. This is a controlled functional
demonstration that the detector responds to known interventions, not an estimate
of sensitivity, false-alarm rate or independent-sample significance.

## Proposed production controls (not deployed)

This dataset is a historical, single-population credit-default snapshot. It
cannot establish real current production drift, latency SLOs, or concept drift.
Any deliberately shifted training sample demonstrates detector behavior only.

| Layer | Window and proposed initial trigger | Owner and response |
|---|---|---|
| Availability | Readiness every 30 seconds; two consecutive failures | On-call engineer removes the unhealthy replica; restart only after artifact validation. |
| Service performance | Rolling 5 minutes and >=100 requests: p95 >100 ms or 5xx >1%, twice consecutively | On-call investigates saturation, model version and recent changes; rollback the deployment if a release caused the regression. The 100 ms target is a proposal to revise after representative load tests. |
| Validation | Rolling 15 minutes and >=500 requests: 422 rate >2% or >2x its previous 7-day rate | Application/data owner checks schema or upstream changes; do not coerce invalid payloads into apparently valid scores. |
| Input drift | Daily 24-hour window with >=500 records; otherwise accumulate up to 7 days and report insufficient data if still small | Data/ML owner reviews PSI >=0.20, KS D >=0.10, null-rate delta >=0.05, or an unknown repayment-code rate >1%. Require two consecutive eligible windows for a distribution-drift investigation; do not delay response to invalid values. |
| Prediction drift | Same eligible daily windows: score PSI >=0.20 or manual-review rate shifts by >10 percentage points | ML owner checks input mix, score calibration and operating threshold; an altered score distribution alone is not concept drift. |
| Delayed outcome performance | Monthly cohorts after the next-month target matures and an additional proposed 30-day reconciliation delay; require >=1000 labeled records and >=100 defaults/non-defaults | ML/risk owner evaluates average precision, recall, precision, Brier score, and realized decision cost at the frozen threshold against the approved baseline and cohort prevalence. |

A proposed delayed-performance investigation trigger is average precision falling
by >=0.05 absolute, recall falling >=0.10 absolute, or per-record decision cost
increasing >=20% for two eligible cohorts. Re-estimate uncertainty using stratified
bootstrap intervals; a threshold crossing with wide intervals warrants additional
evidence, not an automatic claim of deterioration. Review subgroup outcomes where
legally and operationally appropriate, with privacy controls and adequate samples.
Changes in base rates can change average precision without a changed ranking
function. Changed costs, label collection, missing-label bias and selection effects
must be ruled out before attributing a decline to P(Y|X) concept drift. In a real
credit workflow, outcomes may only be observed for accepted applicants; this
selection bias limits conclusions about all applicants. This project does not
solve that causal identification problem.

The fixed training reference catches long-term movement; a separately reported
rolling reference can help localize recent changes but must not silently replace
the fixed reference and normalize away degradation. Monitor the volume and age of
unlabeled predictions as well as the model metrics. Retain version, event time and
privacy-preserving linkage keys so delayed labels join the original prediction.
Avoid logging raw financial payloads or identifiers into service logs.

## Failure response and change control

Invalid inputs receive a clear validation error. An unavailable or incompatible
model must fail readiness or return an explicit service-unavailable response,
never a fabricated low-risk score. The proposed business fallback is manual
review/abstention. Whether an approved older model can substitute depends on the
incident: rollback may help a faulty release, but cannot automatically fix
population drift. Preserve validated immutable artifacts, checksums and dependency
metadata, and rehearse rollback in a staging environment.

An alert creates an investigation, not autonomous retraining or deployment. The
ML owner verifies source data and labels, tests a candidate with the original
split discipline plus a recent held-out cohort, checks costs and fairness,
documents the change, and obtains human risk-owner approval before shadow/canary
rollout. The on-call engineer owns service recovery; the data owner owns upstream
quality; the ML/risk owner owns model and threshold changes. Access controls,
scheduled jobs, metrics storage, dashboards, alert delivery, outcome joins,
canary rollout and these operational SLOs are proposals beyond the local demo.
