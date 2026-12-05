# Production quality classification

English-language MFE411TC individual project, Route A. The workflow compares a prior baseline, logistic regression, random forest and histogram gradient boosting. It predicts the supplied binary outcome `Y` and studies process-factor reliance. The physical meaning of `Y=1` requires confirmation by the course data owner.

## Reproduce

Python 3.12 is recommended. From this repository directory:

```sh
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux instead: source .venv/bin/activate
python -m pip install -r requirements.txt
python src/run_analysis.py --data /path/to/authorised/Cut.csv --output outputs
python -m unittest discover -s tests -v
```

Replace the example path with the authorised local input. Paths with spaces must be quoted. The script requires numeric predictors and a `Y` column containing both 0 and 1. An invalid schema or infinite feature value raises an error rather than silently changing the data. Execution may take a few minutes, depending on the CPU. A Windows physical-core detection warning from joblib is harmless; the workflow uses a single job for estimator parallelism.

## Data access and confidentiality

Obtain the approved Case 2 input directly from the module's authorised channel. This repository intentionally contains no dataset, private sharing link, scenario document, row-level prediction, trained model, or experimental output. Do not upload those materials even to this repository. The `.gitignore` excludes data and generated outputs, but explicit review remains necessary before any upload. Private repository access must be granted to the assessor. No data redistribution licence is granted.

## Evaluation protocol

1. Validate the schema, audit missingness, duplicates, constants and class counts. Fingerprint the input with SHA-256.
2. Group identical predictor combinations, without using labels to define groups. Keep whole groups together in every partition.
3. Reserve the first fold of a five-fold stratified group partition (seed 411) for testing. Run five-fold grouped development CV (seed 412).
4. Select the candidate with highest mean development average precision. Model settings are fixed in `models()`.
5. Choose its decision threshold using grouped out-of-fold development predictions only. The grid is 0.05 to 0.95 with step 0.005; ties favour the lowest threshold. This tuned out-of-fold F1 is not a generalisation estimate.
6. Refit on development data and evaluate once on the reserved partition. Report all fixed candidates at threshold 0.5 and the selected model at its tuned threshold.
7. Bootstrap entire held-out groups 1,000 times. Measure permutation importance with 20 repetitions. Retrain without the four use-counter features as a predefined ablation.
8. Run explicitly exploratory diagnostics: one-per-group scoring, a shallow tree, one group-level label-shuffling control, and an ordered-file 80/20 stress split at threshold 0.5. The ordered test is not validated chronological data. It overlaps the original development partition, so it is not an independent model-selection assessment.

Preprocessing is inside each pipeline. Early stopping is disabled in histogram boosting to avoid an ungrouped internal validation split. Retaining duplicates preserves unknown sample frequencies; the group-weighted sensitivity score separately checks their impact on evaluation. Model choice uses AP rather than accuracy. No synthetic manufacturing data are generated.

## Outputs and report traceability

All outputs are local and excluded from version control.

| Output | Purpose in the report |
|---|---|
| `results.json` | All reported metrics, audit totals, model choice, uncertainty, diagnostics and environment |
| `cross_validation.csv` | Development model comparison and fold standard deviations |
| `test_metrics.csv` | Main model comparison at 0.5 |
| `permutation_importance.csv` | Mean AP reduction and shuffle variability |
| `split_manifest.csv` | Restricted local row and group assignments |
| `feature_audit.csv`, `outlier_audit.csv` | Descriptive data audit and development-only IQR flags |
| `performance.png`, `importance.png`, `confusion.png` | Aggregate diagnostic figures |

The current study finds strong grouped-random performance but substantial ordered-block degradation. Interpret exact numerical results from your generated `results.json`; do not assume a different data version reproduces them. Input fingerprint, environment and fixed seeds are recorded there. Runtime varies, so `fit_seconds` is not expected to reproduce exactly.

## Limitations

Unknown label semantics, timestamp order, batches, sampling probabilities and prediction-time feature availability prevent a deployment-readiness claim. Importance is model reliance, not causality. Shuffling correlated variables can create unrealistic inputs. A perfect empirical holdout can yield degenerate bootstrap intervals and does not establish perfect population performance. The single shuffled-label run is a diagnostic, not a formal permutation test. Do not interpret a counter threshold as an approved maintenance rule.

## Code map and checks

`src/run_analysis.py` contains documented model, scoring, bootstrap and orchestration functions. `tests/test_analysis.py` checks known confusion-matrix semantics, duplicate-group separation on synthetic inputs, and paired bootstrap differences. Synthetic inputs are used only for software tests, never as coursework evidence.

## Attribution and AI assistance

Algorithms and APIs are implemented by scikit-learn. See its [documentation](https://scikit-learn.org/stable/), Breiman (2001), *Random Forests*, DOI 10.1023/A:1010933404324, and Friedman (2001), *Greedy Function Approximation: A Gradient Boosting Machine*, DOI 10.1214/aos/1013203451.

OpenAI Codex assisted with implementation, checks, interpretation drafts and documentation. The student remains responsible for reviewing the code, independently verifying the analysis, understanding each decision and completing the required university AI declaration. This repository does not certify that the student's review has already occurred.
