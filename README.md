# sme-dq-ml: SME data-integration defects and churn prediction

[![tests](https://github.com/laurajuhaszpke/sme-dq-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/laurajuhaszpke/sme-dq-ml/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/1466546519.svg)](https://doi.org/10.5281/zenodo.24437173)

Code for the experiment in:

> Juhász, L.; Szilágyi, Sz. *Customer Identity Fragmentation and Repair in Retail Churn Prediction:
> A Controlled Study with SME-Motivated Data Defects.* (manuscript under review)

The results of the full run (raw evaluations, test-set predictions, all tables and figures) are
archived separately on Zenodo: https://doi.org/10.5281/zenodo.24437499

The study measures how data defects that arise when an SME integrates several source systems
(webshop, point of sale, ERP, spreadsheets) affect a model that predicts 90-day purchase
inactivity, and how much of the loss simple rule-based repairs recover. Defects are injected one at a time, at several severities, into a
real SME transaction dataset. Two designs are run:

- **Cross-validation (cv):** repeated stratified 5-fold cross-validation at one cutoff
  (2011-09-01), 5 seeds; every condition uses the same folds, so all comparisons are paired.
- **Temporal hold-out (temporal):** models are trained on four earlier snapshots
  (2010-09-01 to 2011-06-01) whose labels are closed before the test cutoff, and tested on the
  2011-09-01 snapshot; 10 independent defect realizations; 90-day (primary) and 60-day horizons;
  all customers and the active cohort (a purchase in the last 365 days).

The target is 90-day purchase inactivity, an operational proxy for churn in a non-contractual
setting. Labels always come from the clean data.

## Dataset

[Online Retail II](https://doi.org/10.24432/C5CG6D) (Chen, 2012), UCI Machine Learning Repository:
1,067,371 transaction lines of a UK online giftware retailer, December 2009 – December 2011.
The script downloads it automatically on the first run. If the download is blocked, put
`online_retail_II.xlsx` into the `data/` folder.

## Defects and repairs

| Code | Defect | Repair |
| --- | --- | --- |
| D1 | Fragmentation: customer keys differ across three source systems | Key normalization |
| D2 / D2s | Missing prices and quantities, random / concentrated in some customers | Hierarchical median imputation |
| D3 / D3s | Duplicated lines, random / whole re-imported invoices of some customers | De-duplication / near-duplicate removal |
| D4 | Format drift: prices in pence, day and month swapped (also run as price-only and date-only ablations) | Price-range and invoice-sequence checks |
| D5 | Small training sample (50%, 25%, 10%) | None (reference) |
| D6 | D1–D4 combined (also run without D1) | All repairs |
| D7 | Stale data: last 14, 30 or 60 days missing | None (process change; reference) |

Further checks in version 2: a D1 sensitivity grid (channel split × share of unmappable keys),
inductive repair (repair statistics learned from the training fold only), and all repairs applied
to clean data (false changes).

Models: a prior baseline, a recency-only baseline (logistic regression on days since the last
purchase), logistic regression, random forest, LightGBM, and FLAML AutoML (on selected
conditions; in the temporal design also with 120 s and 300 s budgets). A LightGBM with a leaf size
scaled to the training set is added on the sample-size conditions.

Statistics:
- cv: Nadeau–Bengio corrected resampled t-test (95% CIs), Wilcoxon signed-rank as a secondary check;
- temporal: customer-level paired bootstrap (B = 2000) of the realization-averaged ROC-AUC; p-values from
  the bootstrap standard error (since 2.0.1; the percentile p-value, floored at 1/B, is kept as `p_percentile`);
- pre-specified primary family (Holm over 12 tests): D1 at 0.4 drop and repair gain, D6 drop,
  for the four models; all other contrasts are estimates with CIs, Holm-adjusted as a secondary family;
- equivalence of repaired vs clean: 90% CI within ±0.005 ROC-AUC;
- variance decomposition of ROC-AUC (data condition vs model choice) on four condition/model sets;
- data diagnostics: cleaning-step counts, defect footprint (lines, invoices, customers affected),
  repair accuracy against the hidden truth, imputation error, feature distortion.

## Repository structure

```
run_experiment.py        command-line entry point
sme_dq_ml/
  config.py              all experiment parameters
  data.py                loading, cleaning, churn task definition
  features.py            customer features (RFM-based)
  defects.py             defect simulation and repairs
  models.py              models, including the FLAML wrapper
  experiment.py          cross-validation design (resumable)
  temporal.py            temporal hold-out design (resumable)
  analysis.py            statistics and tables, cross-validation design
  temporal_analysis.py   customer-level paired bootstrap, temporal design
  diagnostics.py         defect footprint, repair accuracy, feature distortion
  figures.py             figures
supplementary_customer_profile.py   Supplementary Figure S1 and Table S1
tests/                   unit tests
.github/workflows/       automatic unit tests on every push
```

## How to reproduce

Python 3.10 or newer.

```bash
pip install -r requirements.txt
python -m pytest -q tests                     # unit tests, seconds
python run_experiment.py --quick              # functional test of both designs, about 30-40 minutes
python run_experiment.py --design cv          # cross-validation design
python run_experiment.py --design temporal    # temporal design
python run_experiment.py --analysis-only      # tables and figures of both designs from saved results
python supplementary_customer_profile.py      # Supplementary Figure S1 and Table S1 (recency, history length)
```

The two designs can run one after the other into the same results folder (or on two machines,
copying the folders together); the final `--analysis-only` run then draws the forest plot of the
primary contrasts with both designs. `python run_experiment.py` (no `--design`) runs both.

The full run for the article used a laptop with an Intel Core i7-13700H (14 cores, 20 logical
processors), 32 GB RAM and Windows 11 Pro; the cross-validation design took about 11 hours of
wall-clock time. `--no-automl` cuts the run time by roughly half. Because AutoML is limited by
time rather than by the number of trials, its results can differ slightly on other hardware.

Results go to `results/`:

| File | Content |
| --- | --- |
| `results_raw.csv`, `folds.csv` | every cv evaluation; test-fold assignment of every customer |
| `temporal_raw.csv`, `temporal_predictions/` | every temporal evaluation; test-set predictions (for the bootstrap) |
| `cv_tables.xlsx`, `cv_*.csv` | cv tables: defect tests, primary contrasts, sensitivity, inductive repair, model contrasts, variance decomposition, precision@20%, calibration |
| `temporal_tables.xlsx`, `temporal_*.csv` | temporal tables: summary, bootstrap tests, primary contrasts, AutoML budgets |
| `diagnostics.xlsx`, `diag_*.csv` | cleaning steps, defect footprint, repair accuracy, imputation error, feature distortion |
| `figures/` | PNG (300 dpi) and PDF |
| `config_used_*.json` | parameters, dataset counts and library versions |

An interrupted run continues where it stopped when the same command is run again. Results of a
different configuration or code version are never mixed into an existing file.

All randomness is seeded. Defects are drawn from a generator that depends only on (seed, defect,
severity), so the raw, repaired and inductively repaired versions of a condition share one
realization, and every condition of version 1 gives identical features in version 2. The AutoML
model uses a time budget, so its search can differ slightly between machines; the selected model
type is recorded for every evaluation.

## Changes

- 2.0.1: temporal p-values from the bootstrap standard error (the 1/B floor of the percentile p-value
  capped Holm-adjusted values in the secondary family at about 0.055); the mechanism figure plots the
  ROC-AUC change against recency distortion. Estimates and intervals are unchanged; existing results
  can be re-analysed with `--analysis-only`.
- 2.0.0: temporal design, corrected CIs, sensitivity grid, inductive repair, ablations, diagnostics.

## Citation

If you use this code, please cite the archived software (Zenodo DOI above; see `CITATION.cff`),
the article once published, and the dataset:
Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D

## License

MIT (see `LICENSE`).
