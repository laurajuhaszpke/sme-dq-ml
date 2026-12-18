# sme-dq-ml: the predictive value of customer data consolidation

[![tests](https://github.com/laurajuhaszpke/sme-dq-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/laurajuhaszpke/sme-dq-ml/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/1466546519.svg)](https://doi.org/10.5281/zenodo.24437173)

Code for the experiment in:

> Juhász, L.; Szilágyi, Sz. *The Predictive Value of Customer Data Consolidation: A Controlled Study
> of Identity Fragmentation and Data Repair in SME Retail.* (manuscript under review)

The results of the full run (raw evaluations, test-set predictions, all tables and figures) are
archived separately on Zenodo: https://doi.org/10.5281/zenodo.24660319

The study measures how data defects that arise when an SME integrates several source systems
(webshop, point of sale, ERP, spreadsheets), above all customer keys that do not match across them,
affect two customer-analytics tasks (90-day purchase inactivity and 90-day spend), and how much of
the loss simple rule-based repairs recover. Defects are injected one at a time, at several
severities, into a real SME transaction dataset. All results of the article come from one run of
`python run_all.py` (version 2.2.0; see *Final full run* below). Two designs are run:

- **Cross-validation (cv):** repeated stratified 5-fold cross-validation at one cutoff
  (2011-09-01), 5 seeds; every condition uses the same folds, so all comparisons are paired.
- **Temporal hold-out (temporal):** models are trained on four earlier snapshots
  (2010-09-01 to 2011-06-01) whose labels are closed before the test cutoff, and tested on the
  2011-09-01 snapshot; each snapshot contains only data available at its cutoff (from version 2.1);
  10 independent defect realizations; 90-day (primary) and 60-day horizons; two earlier test cutoffs;
  all customers and the active cohort (a purchase in the last 365 days).

The primary target is 90-day purchase inactivity, an operational proxy for churn in a
non-contractual setting; the second target is log(1 + spend in the next 90 days). Labels always
come from the clean data.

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
run_experiment.py        command-line entry point (version 2 designs)
run_v21.py               command-line entry point of the version 2.1 experiments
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
  v21.py                 version 2.1 experiments (controls, availability-correct temporal design, spend task)
  v21_analysis.py        version 2.1 statistics (customer x realization bootstrap, seed-level check)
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

## Final full run (version 2.2.0)

`python run_all.py` runs every experiment of the article in one resumable command (cross-validation design,
control experiments, availability-correct temporal design with D1-D7 and both tasks, 60-day horizon, AutoML budgets,
additional test cutoffs), keeps Windows awake, records the active running time of every stage and checks the results
for completeness.

```bash
pip install -r requirements-lock.txt   # exact library versions of the final run
python run_all.py --quick              # functional test with a small configuration
python run_all.py                      # full run; results in results_final/
python run_all.py --only temporal      # resume or rerun selected stages
```

For a run of several hours, keep the computer plugged in and prevent sleep in the operating system's power
settings as well; the script blocks sleep only on Windows. The active running time of each stage is written to
`timing.csv` and `timing_summary.csv`, and the completeness check to `verify_report.txt`.

## Version 2.1 experiments

Added in response to the second review; the version 2 code paths and results are unchanged.

```bash
python run_v21.py --quick                     # functional test of all three parts, about 30 minutes
python run_v21.py --part temporal             # availability-correct temporal design (required check)
python run_v21.py --part cv21                 # recency/monetary controls, matched history loss, spend task
python run_v21.py --part cutoffs              # test cutoffs 2011-03-01 and 2011-06-01
python run_v21.py --analysis-only --v2-results results   # tables again, plus comparison with version 2
```

- **Availability-correct temporal snapshots** (`--part temporal`). In version 2 the defect was injected
  into the history before the test cutoff and each training snapshot was cut on the *recorded* dates, so
  a swapped date could move a later purchase into an earlier snapshot, and repair statistics used later
  invoices. Now each training snapshot keeps only lines whose *true* date is before its cutoff and is
  repaired with statistics from that snapshot alone; the run stops if any later line enters a snapshot.
  The test snapshot is built as in version 2. `v2_leakage.csv` counts the lines from the future in the
  version 2 snapshots. AutoML uses internal folds grouped by customer. Cohorts: all, active, and
  customers seen / not seen in any training snapshot.
- **Recency and monetary controls** (`--part cv21`; same folds and defect realizations as version 2):
  D1 raw with clean recency put back (`restore_recency`, `restore_recency_window`), clean data with only
  the D1 recency (`only_recency`), D4 with clean monetary features put back (`restore_monetary`) and
  clean data with only the D4 monetary features (`only_monetary`). These use the clean data, so they
  are diagnostics of the mechanism, not repairs.
- **Matched history loss** (`--part cv21`): `random_invoice_loss` removes as many lines as D1 raw loses,
  as random whole invoices of any customer; `keep_last_invoice` is D1 raw with each customer's last
  invoice put back (history lost, recency kept; slightly fewer lines lost than D1).
- **Second downstream task**: log(1 + spend in the 90 days after the cutoff), from clean data; ridge
  regression, random forest and LightGBM regressors (same settings as the classifiers) and a recency-only
  baseline; Spearman correlation (primary), R2 and MAE on the log scale, share of future revenue held by
  the top 20%. Run in both cv21 and the temporal designs.
- **More test cutoffs** (`--part cutoffs`): 2011-03-01 and 2011-06-01, each with four quarterly training
  cutoffs before it; clean, D1 0.4 and D6, raw and repaired, 5 realizations.
- **Statistics**: temporal intervals from a bootstrap over customers and defect realizations
  (the customer-only interval is kept as `cust_ci95_*`); cv contrasts with the corrected t-test and a
  seed-level check (`seed_*`); shares of the D1 loss explained by a control with the delta-method
  interval (`cv21_recency_shares.csv`).

Results go to `results_v21/cv21`, `results_v21/temporal` and `results_v21/cutoff_<date>`.

## Changes

- 2.2.1: analysis-only corrections after peer review, no model is rerun: the D5/D7 Holm family of the temporal design now holds only the inactivity comparisons (the spend D5/D7 comparisons of random forest and gradient boosting had been placed in it because the model names are shared between the tasks); `fix_families.py` applies the correction to a 2.2.0 results folder (adjusted p-values only). New `positive_spend.py`: spend ranking among customers with positive future spend, from the saved temporal predictions. `build_supplementary.py` builds the Supplementary Materials (F1 added; Friedman p-values removed).
- 2.2.0: `run_all.py` (single final run with timing, sleep prevention and verification); the availability-correct
  temporal design now also covers D5, D7, the 60-day horizon and the longer AutoML budgets, so the version 2 temporal
  design is no longer needed; the version 2 leakage comparison no longer rebuilds features (faster);
  `requirements-lock.txt` with the exact library versions.

- 2.1.0: the version 2.1 experiments above; `defects.handle_lines` separated from `make_lines` (no change
  in results); `FLAMLClassifier.fit` accepts customer groups for its internal folds.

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
