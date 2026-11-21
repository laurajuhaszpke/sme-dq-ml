"""Data-level diagnostics: what each defect does to the lines, how accurate each repair is, and how
the customer features are distorted. Every line carries hidden truth columns (_rid = line identity,
_cid = true customer, _dup = injected duplicate), so defective and repaired data can be compared
with the clean data line by line. Features and repairs never read these columns.
"""
import numpy as np
import pandas as pd

from .config import Config
from .data import Task
from .defects import ABLATION, DEFECTS, make_lines, rng_for
from .features import FEATURES, build_features


def diagnostic_conditions(cfg: Config) -> list:
    lv = cfg.automl_level
    conds = [(d, lv) for d in DEFECTS + ABLATION]
    conds += [("combined", cfg.combined_level), ("combined_nofrag", cfg.combined_level)]
    return conds


def line_audit(clean: pd.DataFrame, t: pd.DataFrame, end: pd.Timestamp) -> dict:
    """Compare lines `t` with the clean lines (both before the cutoff `end`) by line identity.

    Value errors (price, quantity, date, key) are counted on original lines only; injected copies
    are counted once, as excess copies (more than one line with the same identity)."""
    truth = clean.set_index("_rid")
    n_rid = t.groupby("_rid").size()
    o = t[t["_dup"] == 0]
    m = truth.loc[o["_rid"].values]
    pm, qm = o["Price"].isna().values, o["Quantity"].isna().values
    price_wrong = ~np.isclose(o["Price"].values, m["Price"].values) & ~pm
    qty_wrong = ~np.isclose(o["Quantity"].values, m["Quantity"].values) & ~qm
    date_wrong = o["InvoiceDate"].values != m["InvoiceDate"].values
    key_wrong = o["CustomerID"].values != m["CustomerID"].values
    bad = price_wrong | qty_wrong | date_wrong | key_wrong | pm | qm
    copies = t[t["_dup"] == 1]
    return {
        "lines": len(t),
        "excess_copies": int((n_rid - 1).clip(lower=0).sum()),
        "injected_copies_left": int(len(copies)),
        "lines_lost": int(len(truth) - n_rid.index.nunique()),
        "customers_lost": int(truth["CustomerID"].nunique() - truth.loc[n_rid.index, "CustomerID"].nunique()),
        "price_missing": int(pm.sum()), "qty_missing": int(qm.sum()),
        "price_wrong": int(price_wrong.sum()), "qty_wrong": int(qty_wrong.sum()),
        "date_wrong": int(date_wrong.sum()), "key_wrong": int(key_wrong.sum()),
        "lines_after_cutoff": int((t["InvoiceDate"] >= end).sum()),
        "invoices_affected": int(pd.concat([o.loc[bad, "Invoice"], copies["Invoice"]]).nunique()),
        "customers_affected": int(pd.concat([o.loc[bad, "_cid"], copies["_cid"]]).nunique()),
    }


def defect_footprint(task: Task, cfg: Config, seed: int = 0) -> pd.DataFrame:
    """Per condition: the injected data, the raw data and the repaired data, audited against the truth.

    Read the rows of one condition together: injected -> repaired shows what the repair fixed
    (and what it changed wrongly); injected -> raw shows what naive integration loses."""
    clean = task.obs_clean
    master = set(task.customers)
    rows = []
    for defect, level in diagnostic_conditions(cfg):
        for pipe in ["injected", "raw", "repaired"]:
            t = make_lines(clean, master, cfg, defect, level, pipe, rng_for(seed, defect, level), end=task.cutoff)
            rows.append({"defect": defect, "level": level, "stage": pipe, **line_audit(clean, t, task.cutoff)})
    for days in cfg.stale_days:
        t = make_lines(clean, master, cfg, "stale", days, "raw", None, end=task.cutoff)
        rows.append({"defect": "stale", "level": days, "stage": "raw", **line_audit(clean, t, task.cutoff)})
    t = make_lines(clean, master, cfg, "repair_on_clean", 0, "repaired", None, end=task.cutoff)
    rows.append({"defect": "repair_on_clean", "level": 0, "stage": "repaired", **line_audit(clean, t, task.cutoff)})
    out = pd.DataFrame(rows)
    out.insert(3, "lines_clean", len(clean))
    return out


def repair_accuracy(footprint: pd.DataFrame) -> pd.DataFrame:
    """Share of injected errors that each repair fixes (recall) and the errors it introduces itself
    (lines that were correct before the repair and wrong after it, estimated from the error counts)."""
    rows = []
    for (d, l), g in footprint[footprint.stage.isin(["injected", "repaired"])].groupby(["defect", "level"], sort=False):
        if set(g.stage) != {"injected", "repaired"}:
            continue
        a, b = g.set_index("stage").loc["injected"], g.set_index("stage").loc["repaired"]
        for kind, col in [("duplicates", "excess_copies"), ("price", "price_wrong"), ("date", "date_wrong"),
                          ("missing price", "price_missing"), ("missing quantity", "qty_missing"),
                          ("customer key", "key_wrong")]:
            if a[col] == 0 and b[col] == 0:
                continue
            rows.append({"defect": d, "level": l, "error": kind, "before_repair": int(a[col]),
                         "after_repair": int(b[col]),
                         "fixed_%": 100 * (1 - b[col] / a[col]) if a[col] else np.nan})
        if b["lines_lost"] > a["lines_lost"]:
            rows.append({"defect": d, "level": l, "error": "lines removed or lost", "before_repair": int(a["lines_lost"]),
                         "after_repair": int(b["lines_lost"]), "fixed_%": np.nan})
    return pd.DataFrame(rows)


def imputation_error(task: Task, cfg: Config, seed: int = 0) -> pd.DataFrame:
    """Median absolute percentage error of the imputed prices and quantities (D2, D2s)."""
    clean = task.obs_clean.set_index("_rid")
    master = set(task.customers)
    rows = []
    for defect in ["missing", "missing_struct"]:
        lv = cfg.automl_level
        inj = make_lines(task.obs_clean, master, cfg, defect, lv, "injected", rng_for(seed, defect, lv))
        rep = make_lines(task.obs_clean, master, cfg, defect, lv, "repaired", rng_for(seed, defect, lv))
        for col in ["Price", "Quantity"]:
            ids = inj.loc[inj[col].isna(), "_rid"].values
            est = rep.set_index("_rid").loc[ids, col]
            true = clean.loc[ids, col]
            rows.append({"defect": defect, "level": lv, "column": col, "imputed_lines": len(ids),
                         "median_abs_pct_error": 100 * np.median(np.abs(est.values - true.values) / true.values),
                         "within_10%_share": 100 * np.mean(np.abs(est.values - true.values) / true.values <= 0.10)})
    return pd.DataFrame(rows)


def _changed(Xd: pd.DataFrame, X_clean: pd.DataFrame) -> pd.Series:
    rel = (Xd - X_clean).abs() / X_clean.abs().replace(0, np.nan)
    return ((rel > 0.05) | (Xd.isna() != X_clean.isna())).mean()


def feature_distortion(task: Task, cfg: Config, seed: int = 0) -> pd.DataFrame:
    """Share of customers (%) whose feature value is more than 5% off the clean value, or lost, for
    every defect at the AutoML severity (raw and repaired), D7, and the repairs applied to clean data."""
    X_clean = build_features(task.obs_clean, task.customers, task.cutoff)
    master = set(task.customers)
    rows = []
    for defect, level in diagnostic_conditions(cfg):
        for pipe in ["raw", "repaired"]:
            t = make_lines(task.obs_clean, master, cfg, defect, level, pipe, rng_for(seed, defect, level),
                           end=task.cutoff)
            rows.append(_changed(build_features(t, task.customers, task.cutoff), X_clean)
                        .rename(f"{defect} {level:g} ({pipe})"))
    for days in cfg.stale_days:
        t = make_lines(task.obs_clean, master, cfg, "stale", days, "raw", None, end=task.cutoff)
        rows.append(_changed(build_features(t, task.customers, task.cutoff), X_clean).rename(f"stale {days} days"))
    t = make_lines(task.obs_clean, master, cfg, "repair_on_clean", 0, "repaired", None, end=task.cutoff)
    rows.append(_changed(build_features(t, task.customers, task.cutoff), X_clean).rename("repairs on clean data"))
    return pd.DataFrame(rows).drop(columns=["is_uk"]) * 100


def distortion_by_condition(task: Task, cfg: Config, seed: int = 0) -> pd.DataFrame:
    """Mean feature distortion (%) for every repairable condition of the CV design (all levels), the
    x-axis of the mechanism figure."""
    X_clean = build_features(task.obs_clean, task.customers, task.cutoff)
    master = set(task.customers)
    feats = [f for f in FEATURES if f != "is_uk"]
    rows = []
    for defect in DEFECTS + ABLATION:
        for level in [l for l in cfg.levels if l > 0]:
            for pipe in ["raw", "repaired"]:
                t = make_lines(task.obs_clean, master, cfg, defect, level, pipe, rng_for(seed, defect, level),
                               end=task.cutoff)
                ch = _changed(build_features(t, task.customers, task.cutoff), X_clean)[feats]
                rows.append({"defect": defect, "level": level, "pipeline": pipe, "mean_distortion_%": 100 * ch.mean(),
                             "recency_distortion_%": 100 * ch["recency_days"]})
    for d in ["combined", "combined_nofrag"]:
        for pipe in ["raw", "repaired"]:
            l = cfg.combined_level
            t = make_lines(task.obs_clean, master, cfg, d, l, pipe, rng_for(seed, d, l), end=task.cutoff)
            ch = _changed(build_features(t, task.customers, task.cutoff), X_clean)[feats]
            rows.append({"defect": d, "level": l, "pipeline": pipe, "mean_distortion_%": 100 * ch.mean(),
                         "recency_distortion_%": 100 * ch["recency_days"]})
    return pd.DataFrame(rows)


def sanity_check(task: Task, cfg: Config, seed: int = 0) -> pd.DataFrame:
    """Rows and total revenue of each condition (raw and repaired) relative to the clean data."""
    clean = task.obs_clean
    true_rev = (clean["Quantity"] * clean["Price"]).sum()
    master = set(task.customers)
    rows = []
    for defect, level in diagnostic_conditions(cfg):
        for pipe in ["raw", "repaired"]:
            t = make_lines(clean, master, cfg, defect, level, pipe, rng_for(seed, defect, level), end=task.cutoff)
            rows.append({"defect": defect, "level": level, "pipeline": pipe, "rows": len(t),
                         "rows_vs_clean_%": 100 * len(t) / len(clean),
                         "revenue_vs_clean_%": 100 * (t["Quantity"] * t["Price"]).sum() / true_rev})
    for days in cfg.stale_days:
        t = make_lines(clean, master, cfg, "stale", days, "raw", None, end=task.cutoff)
        rows.append({"defect": f"stale ({days} days)", "level": days, "pipeline": "raw", "rows": len(t),
                     "rows_vs_clean_%": 100 * len(t) / len(clean),
                     "revenue_vs_clean_%": 100 * (t["Quantity"] * t["Price"]).sum() / true_rev})
    return pd.DataFrame(rows).round(2)
