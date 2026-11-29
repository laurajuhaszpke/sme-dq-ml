"""Run the version 2.1 experiments (response to the second review) and write their tables.

Usage:
    python run_v21.py                         # all three parts, full configuration
    python run_v21.py --part cv21             # recency/monetary controls, matched history loss, spend task (CV)
    python run_v21.py --part temporal         # availability-correct temporal design at 2011-09-01, both tasks
    python run_v21.py --part horizon60        # fragmentation at the 60-day horizon (availability-correct design)
    python run_v21.py --part budgets          # AutoML with 120 and 300 seconds (clean and D1 0.4, 5 realizations)
    python run_v21.py --part cutoffs          # the same at the test cutoffs 2011-03-01 and 2011-06-01
    python run_v21.py --quick                 # functional test, written to results_v21_quick/
    python run_v21.py --analysis-only         # recompute the tables from saved results
    python run_v21.py --v2-results results    # also compare with the version 2 temporal results in that folder

Results go to results_v21/ (one subfolder per part). An interrupted run is resumed by running the same
command again. The version 2 code and results are not changed.
"""
import argparse
import json
import os
import sys
import time
from dataclasses import replace

import pandas as pd

from run_experiment import versions, write_excel
from sme_dq_ml import v21, v21_analysis as va
from sme_dq_ml.config import Config
from sme_dq_ml.data import base_clean, build_task, load_online_retail
from sme_dq_ml.experiment import read_results


def part_cv21(task, clean, cfg, c21, out, args):
    d = os.path.join(out, "cv21")
    res = read_results(os.path.join(d, "cv21_raw.csv")) if args.analysis_only else v21.run_cv21(task, clean, cfg, c21, d)
    con = va.cv_contrasts(res, cfg, c21)
    shares = va.recency_shares(res, cfg, c21)
    fp = pd.read_csv(os.path.join(d, "cv21_footprint.csv"))
    fp["variant"] = fp["variant"].fillna("").astype(str)
    shares_cols = [c for c in fp.columns if c.startswith("share_")]
    fp[shares_cols] = fp[shares_cols].apply(pd.to_numeric, errors="coerce")
    fp = fp.groupby(["defect", "level", "pipeline", "variant"])[shares_cols].mean()
    tables = {"summary": va.cv_summary(res), "contrasts": con, "recency_shares": shares, "footprint": fp.reset_index()}
    for k, df in tables.items():
        df.to_csv(os.path.join(d, f"cv21_{k}.csv"), index=False)
    write_excel(os.path.join(d, "cv21_tables.xlsx"), tables)
    show = shares[(shares.task == v21.CHURN) & (shares.model == "Gradient Boosting")]
    print("\nShare of the D1 loss (gradient boosting, inactivity):")
    print(show[["level", "control", "D1_drop", "share", "ci95_lo", "ci95_hi"]].round(3).to_string(index=False))


def part_temporal(clean, cfg, c21, out, args, name, test_cutoff, train_cutoffs, conds, n_real, use_automl=True):
    d = os.path.join(out, name)
    if args.analysis_only:
        res = read_results(os.path.join(d, "temporal21_raw.csv"))
    else:
        res = v21.run_temporal21(clean, cfg, c21, d, test_cutoff, train_cutoffs, conds, n_real,
                                 use_automl=use_automl and not args.no_automl)
    meta, preds = v21.load_predictions21(d)
    print(f"{name}: bootstrap over customers and realizations (B = {c21.n_bootstrap}) ...")
    t0 = time.time()
    bs = va.Boot21(meta, preds, c21.n_bootstrap)
    con = va.temporal_contrasts(bs, conds, cfg, c21, test_cutoff)
    churn_mm, spend_mm = va.multi_metric(res)
    leak_file = os.path.join(d, "v2_leakage.csv")
    leak = va.leakage_summary(pd.read_csv(leak_file)) if os.path.exists(leak_file) else pd.DataFrame()
    tables = {"contrasts": con, "multi_metric_inactivity": churn_mm, "multi_metric_spend": spend_mm,
              "v2_leakage": leak}
    if args.v2_results and name == "temporal":
        v2 = read_results(os.path.join(args.v2_results, "temporal_raw.csv"))
        tables["compare_v2"] = va.compare_v2(res, v2, cfg)
    for k, df in tables.items():
        if len(df):
            df.to_csv(os.path.join(d, f"{name}_{k}.csv"), index=False)
    write_excel(os.path.join(d, f"{name}_tables.xlsx"), tables)
    prim = con[(con.family == "primary")] if len(con) else con
    print(f"  ({(time.time() - t0) / 60:.1f} min) primary contrasts, test cutoff {test_cutoff}:")
    if len(prim):
        print(prim[["model", "contrast", "B", "estimate", "ci95_lo", "ci95_hi", "cust_ci95_lo", "cust_ci95_hi",
                    "p_holm"]].round(4).to_string(index=False))
    if len(leak):
        print("  version 2 training snapshots, lines from after the cutoff (mean per snapshot):")
        print(leak.groupby(["defect", "level", "pipeline"])[["v2_lines_from_future", "share_lines_from_future",
                                                             "share_customers_affected"]].mean().round(4).to_string())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["cv21", "temporal", "horizon60", "budgets", "cutoffs", "all"], default="all")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--analysis-only", action="store_true")
    ap.add_argument("--no-automl", action="store_true")
    ap.add_argument("--v2-results", default=None, help="folder with the version 2 results (temporal_raw.csv)")
    args = ap.parse_args(argv)

    cfg = Config.quick() if args.quick else Config()
    c21 = v21.Config21.quick() if args.quick else v21.Config21()
    out = args.results_dir or ("results_v21_quick" if args.quick else "results_v21")
    os.makedirs(out, exist_ok=True)

    clean = base_clean(load_online_retail(args.data_dir))
    task = build_task(clean, cfg)
    t0 = time.time()
    if args.part in ("cv21", "all"):
        part_cv21(task, clean, cfg, c21, out, args)
    if args.part in ("temporal", "all"):
        part_temporal(clean, cfg, c21, out, args, "temporal", cfg.cutoff_date, cfg.train_cutoffs,
                      v21.temporal21_conditions(cfg, c21), cfg.n_realizations)
    if args.part in ("horizon60", "all"):
        part_temporal(clean, replace(cfg, temporal_horizons=(60,)), c21, out, args, "horizon_60", cfg.cutoff_date,
                      cfg.train_cutoffs, v21.horizon_conditions(c21), cfg.n_realizations, use_automl=False)
    if args.part in ("budgets", "all") and not args.no_automl:
        for b in cfg.automl_long_seconds:
            part_temporal(clean, replace(cfg, automl_seconds=b), c21, out, args, f"budget_{b}", cfg.cutoff_date,
                          cfg.train_cutoffs, v21.horizon_conditions(c21), cfg.n_realizations_long)
    if args.part in ("cutoffs", "all"):
        for T in c21.extra_test_cutoffs:
            part_temporal(clean, cfg, c21, out, args, f"cutoff_{T}", T, v21.quarterly_cutoffs(T),
                          v21.temporal21_conditions(cfg, c21, core=True), c21.n_realizations_cutoffs)
    with open(os.path.join(out, f"config_used_v21_{args.part}.json"), "w") as f:
        json.dump({"v2_config": cfg.to_dict(), "v21_config": c21.to_dict(), "part": args.part, "quick": args.quick,
                   "automl": not args.no_automl, "versions": versions(),
                   "minutes": round((time.time() - t0) / 60, 1)}, f, indent=2)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Tables written to {out}/")


if __name__ == "__main__":
    sys.exit(main())
