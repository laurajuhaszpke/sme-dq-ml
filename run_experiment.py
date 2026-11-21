"""Run the experiment (version 2) and write all tables and figures.

Usage:
    python run_experiment.py                       # both designs, full configuration
    python run_experiment.py --design cv           # cross-validation design only
    python run_experiment.py --design temporal     # temporal hold-out design only
    python run_experiment.py --quick               # functional test, written to results_quick/
    python run_experiment.py --analysis-only       # recompute tables and figures from saved results
    python run_experiment.py --no-automl           # skip the AutoML model

An interrupted run can be resumed by running the same command again. Results of a different
configuration are never mixed: resuming into a folder that holds them stops with an error.
"""
import argparse
import json
import os
import platform
import sys
import time

import pandas as pd

import sme_dq_ml
from sme_dq_ml import analysis, diagnostics, figures
from sme_dq_ml.config import Config
from sme_dq_ml.data import base_clean, build_task, load_online_retail
from sme_dq_ml.experiment import automl_conditions, read_results, run_experiment


def versions() -> dict:
    import flaml, lightgbm, numpy, scipy, sklearn
    return {"python": platform.python_version(), "pandas": pd.__version__, "numpy": numpy.__version__,
            "scikit-learn": sklearn.__version__, "lightgbm": lightgbm.__version__, "flaml": flaml.__version__,
            "scipy": scipy.__version__, "sme_dq_ml": sme_dq_ml.__version__}


def write_excel(path: str, sheets: dict):
    with pd.ExcelWriter(path) as xw:
        for name, df in sheets.items():
            if df is None or not len(df):
                continue
            df = df.round(5) if hasattr(df, "round") else df
            df.to_excel(xw, sheet_name=name[:31], index=not isinstance(df.index, pd.RangeIndex))


def run_diagnostics(task, cfg, steps, out):
    print("\nData diagnostics ...")
    t0 = time.time()
    fp = diagnostics.defect_footprint(task, cfg)
    tables = {
        "cleaning_steps": pd.DataFrame(steps),
        "defect_footprint": fp,
        "repair_accuracy": diagnostics.repair_accuracy(fp),
        "imputation_error": diagnostics.imputation_error(task, cfg),
        "sanity_check": diagnostics.sanity_check(task, cfg),
        "feature_distortion": diagnostics.feature_distortion(task, cfg),
        "distortion_by_condition": diagnostics.distortion_by_condition(task, cfg),
    }
    for name, df in tables.items():
        df.to_csv(os.path.join(out, f"diag_{name}.csv"), index=(name == "feature_distortion"))
    write_excel(os.path.join(out, "diagnostics.xlsx"), tables)
    print(tables["repair_accuracy"].round(1).to_string(index=False))
    print(f"  ({(time.time() - t0) / 60:.1f} min)")
    return tables


def cv_design(task, cfg, args, diag, fig_dir):
    out = args.results_dir
    raw_file = os.path.join(out, "results_raw.csv")
    if args.analysis_only:
        res = read_results(raw_file)
    else:
        res = run_experiment(task, cfg, out, use_automl=not args.no_automl)
    print(f"{len(res):,} cross-validation evaluations")
    analysis.validate_results(res, cfg, use_automl=not args.no_automl)   # stops if the results are inconsistent

    summary = analysis.summary_table(res)
    tests = analysis.defect_tests(res, cfg)
    primary = analysis.primary_contrasts(tests)
    ref = analysis.reference_tests(res, cfg)
    sens = analysis.sensitivity_table(res, cfg)
    ind = analysis.inductive_table(res, cfg)
    mc = analysis.model_contrasts(res, cfg) if not args.no_automl else pd.DataFrame()
    rva = analysis.repair_vs_automl(tests, mc, cfg) if len(mc) else pd.DataFrame()
    fried = analysis.friedman_ranks(res)
    eta = analysis.decompositions(res, automl_conditions(cfg) if not args.no_automl else set())
    business = analysis.business_table(res, cfg)
    calib = analysis.calibration_table(res, cfg)
    picks = analysis.automl_picks(res)
    imp = analysis.permutation_importances(task, cfg)
    print("\nPrimary contrasts (cross-validation, corrected t-test, Holm over 12 tests):")
    print(primary.round(4).to_string(index=False))
    print("\nVariance decomposition:\n", eta.round(3).to_string())

    figures.fig_degradation(summary, cfg, fig_dir)
    figures.fig_reference_conditions(summary, cfg, len(task.customers), fig_dir)
    figures.fig_combined(summary, cfg, fig_dir)
    figures.fig_importance(imp, fig_dir)
    figures.fig_mechanism(diag["distortion_by_condition"], summary, fig_dir)
    if len(sens):
        figures.fig_sensitivity(sens, fig_dir)

    tables = {"main_results": analysis.pretty_summary(summary), "summary_long": summary, "defect_tests": tests,
              "primary_contrasts": primary, "reference_tests": ref, "fragmentation_sensitivity": sens,
              "inductive_repair": ind, "model_contrasts": mc, "repair_vs_automl": rva, "friedman_ranks": fried,
              "variance_decomposition": eta, "business_metric": business, "calibration": calib,
              "automl_picks": picks.to_frame("automl_picks").astype(str) if len(picks) else None,
              "feature_importance": imp}
    for name, df in tables.items():
        if df is not None and len(df) and name != "main_results":
            df.to_csv(os.path.join(out, f"cv_{name}.csv"), index=not isinstance(df.index, pd.RangeIndex))
    write_excel(os.path.join(out, "cv_tables.xlsx"), tables)
    return primary


def temporal_design(clean, cfg, args, fig_dir):
    from sme_dq_ml import temporal, temporal_analysis as ta
    out = args.results_dir
    raw_file = os.path.join(out, "temporal_raw.csv")
    if args.analysis_only:
        tres = read_results(raw_file)
    else:
        tres = temporal.run_temporal(clean, cfg, out, use_automl=not args.no_automl)
    expected = temporal.n_expected(cfg, not args.no_automl)
    if len(tres) != expected or tres.duplicated(temporal.KEYCOLS).any():
        raise ValueError(f"temporal results: {len(tres):,} rows instead of {expected:,} (or duplicates)")
    print(f"{len(tres):,} temporal result rows; bootstrap with B = {cfg.n_bootstrap} ...")
    meta, preds = temporal.load_predictions(out)
    bs = ta.Bootstrap(meta, preds, cfg)
    summary = ta.temporal_summary(tres)
    tests = ta.temporal_tests(tres, bs, cfg)
    budgets = ta.automl_budget_table(tres, bs, cfg) if not args.no_automl else pd.DataFrame()
    primary = tests[tests.family == "primary"].copy()
    primary["contrast"] = [f"{'D1' if d == 'fragmentation' else 'D6'} {l:g} {c}"
                           for d, l, c in zip(primary.defect, primary.level, primary.contrast)]
    print("\nPrimary contrasts (temporal hold-out, customer bootstrap, Holm over 12 tests):")
    print(primary[["contrast", "model", "estimate", "ci95_lo", "ci95_hi", "p", "p_holm"]].round(4).to_string(index=False))
    tables = {"summary": summary, "tests": tests, "primary_contrasts": primary, "automl_budgets": budgets}
    for name, df in tables.items():
        if len(df):
            df.to_csv(os.path.join(out, f"temporal_{name}.csv"), index=False)
    write_excel(os.path.join(out, "temporal_tables.xlsx"), tables)
    return primary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", choices=["cv", "temporal", "all"], default="all",
                    help="which design to run (default: both)")
    ap.add_argument("--quick", action="store_true", help="small configuration for a functional test")
    ap.add_argument("--data-dir", default="data", help="where the dataset is downloaded and cached")
    ap.add_argument("--results-dir", default=None,
                    help="where results, tables and figures are written (default: results, or results_quick with --quick)")
    ap.add_argument("--analysis-only", action="store_true", help="skip model training; analyse existing results")
    ap.add_argument("--no-automl", action="store_true", help="do not evaluate the AutoML model")
    args = ap.parse_args(argv)

    cfg = Config.quick() if args.quick else Config()
    if args.results_dir is None:
        args.results_dir = "results_quick" if args.quick else "results"
    fig_dir = os.path.join(args.results_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    steps = []
    clean = base_clean(load_online_retail(args.data_dir), steps)
    task = build_task(clean, cfg)
    print(f"Clean lines: {len(clean):,} | observation period: {len(task.obs_clean):,} | "
          f"customers: {len(task.customers):,} | inactivity rate: {task.labels.mean():.1%} | "
          f"active cohort: {task.is_active.mean():.1%}")

    diag = run_diagnostics(task, cfg, steps, args.results_dir)
    figures.fig_pipeline(cfg, fig_dir, len(task.customers))
    figures.fig_distortion(diag["feature_distortion"], fig_dir)

    cv_primary = temporal_primary = None
    if args.design in ("cv", "all"):
        cv_primary = cv_design(task, cfg, args, diag, fig_dir)
    if args.design in ("temporal", "all"):
        temporal_primary = temporal_design(clean, cfg, args, fig_dir)
    if cv_primary is not None:
        figures.fig_forest(cv_primary, temporal_primary, fig_dir)

    with open(os.path.join(args.results_dir, f"config_used_{args.design}.json"), "w") as f:
        json.dump({**cfg.to_dict(), "design": args.design, "quick": args.quick, "automl": not args.no_automl,
                   "n_clean_lines": int(len(clean)), "n_observation_lines": int(len(task.obs_clean)),
                   "n_customers": int(len(task.customers)), "inactivity_rate": float(task.labels.mean()),
                   "versions": versions()}, f, indent=2)
    print(f"\nDone. Tables, figures and config written to {args.results_dir}/")


if __name__ == "__main__":
    sys.exit(main())
