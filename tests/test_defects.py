"""Unit tests on a small synthetic transaction table (no download needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sme_dq_ml.config import Config
from sme_dq_ml.data import base_clean, build_task
from sme_dq_ml.defects import (make_condition, repair_duplicates, repair_near_duplicates,
                               inject_duplicates, inject_duplicates_struct)
from sme_dq_ml.features import FEATURES, build_features


def synthetic_clean(n_customers=200, seed=1):
    rng = np.random.default_rng(seed)
    rows, inv = [], 100000
    for c in range(10000, 10000 + n_customers):
        for _ in range(rng.integers(1, 8)):
            inv += 1
            day = pd.Timestamp("2010-01-01") + pd.Timedelta(days=int(rng.integers(0, 730)), minutes=int(rng.integers(0, 600)))
            for _ in range(rng.integers(1, 4)):
                p = int(rng.integers(0, 50))
                rows.append((str(inv), f"{20000 + p}", int(rng.integers(1, 20)), day, round(1 + p / 10, 2), str(c), "United Kingdom"))
    df = pd.DataFrame(rows, columns=["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price", "CustomerID", "Country"])
    # invoices are numbered in time order, as in the real data (the date repair relies on it)
    order = df.groupby("Invoice")["InvoiceDate"].min().sort_values(kind="stable")
    df["Invoice"] = df["Invoice"].map(pd.Series([str(100001 + i) for i in range(len(order))], index=order.index))
    return df


CFG = Config.quick()
TASK = build_task(base_clean(synthetic_clean()), CFG)


def test_features_shape():
    X = build_features(TASK.obs_clean, TASK.customers, TASK.cutoff)
    assert list(X.columns) == FEATURES and len(X) == len(TASK.customers)


def test_conditions_are_deterministic():
    for defect in ["fragmentation", "missing_struct", "duplicates_struct", "format_drift"]:
        a = make_condition(TASK, CFG, defect, 0.4, "raw", np.random.default_rng(7))
        b = make_condition(TASK, CFG, defect, 0.4, "raw", np.random.default_rng(7))
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_duplicate_repairs_remove_all_injected_rows():
    # the repairs must return the same rows as the same rule applied to the clean data
    clean = TASK.obs_clean
    assert len(repair_duplicates(inject_duplicates(clean, 0.3, np.random.default_rng(0)))) == len(repair_duplicates(clean))
    struct = inject_duplicates_struct(clean, 0.3, np.random.default_rng(0))
    assert len(struct) > len(clean)
    assert len(repair_near_duplicates(struct)) == len(repair_near_duplicates(clean))


def test_fragmentation_repair_recovers_rows():
    raw = make_condition(TASK, CFG, "fragmentation", 0.4, "raw", np.random.default_rng(3))
    rep = make_condition(TASK, CFG, "fragmentation", 0.4, "repaired", np.random.default_rng(3))
    assert len(raw) < len(rep) <= len(TASK.obs_clean)


def test_stale_removes_recent_days():
    t = make_condition(TASK, CFG, "stale", 30, "raw", None)
    assert t["InvoiceDate"].max() < TASK.cutoff - pd.Timedelta(days=30)


def test_format_repair_independent_of_datetime_resolution():
    # pandas >= 3 may store dates as microseconds; the repair must give the same result
    us = TASK.obs_clean.assign(InvoiceDate=TASK.obs_clean["InvoiceDate"].astype("datetime64[us]"))
    for t in (TASK.obs_clean, us):
        t2 = make_condition(type(TASK)(**{**TASK.__dict__, "obs_clean": t}), CFG, "format_drift", 0.4,
                            "repaired", np.random.default_rng(5))
        X = build_features(t2, TASK.customers, TASK.cutoff)
        if t is TASK.obs_clean:
            ref = X
    pd.testing.assert_frame_equal(ref, X)


def test_resume_refuses_results_of_another_configuration(tmp_path):
    import pytest
    from sme_dq_ml.config import Config
    from sme_dq_ml.experiment import KEYCOLS, load_done, run_id
    _load_done = lambda f, rid: load_done(f, rid, KEYCOLS)
    f = tmp_path / "results_raw.csv"
    pd.DataFrame([{"run_id": run_id(Config.quick(), True), "seed": 0, "fold": 0, "defect": "clean",
                   "level": 0.0, "pipeline": "clean", "variant": "", "model": "x", "roc_auc": 0.8}]).to_csv(f, index=False)
    assert len(_load_done(str(f), run_id(Config.quick(), True))[1]) == 1      # same run: resume
    with pytest.raises(RuntimeError):
        _load_done(str(f), run_id(Config(), True))                             # full run into quick folder
    pd.read_csv(f).drop(columns="run_id").to_csv(f, index=False)
    with pytest.raises(RuntimeError):
        _load_done(str(f), run_id(Config.quick(), True))                       # old file without run_id


# ---------------------------------------------------------------- version 2
def test_format_drift_is_price_then_date():
    from sme_dq_ml.defects import inject_format_date, inject_format_drift, inject_format_price
    a = inject_format_drift(TASK.obs_clean, 0.4, np.random.default_rng(1))
    rng = np.random.default_rng(1)
    b = inject_format_date(inject_format_price(TASK.obs_clean, 0.4, rng), 0.4, rng)
    pd.testing.assert_frame_equal(a, b)


def test_sensitivity_default_variant_equals_main_condition():
    from sme_dq_ml.defects import rng_for, variant_name
    v = variant_name(CFG.frag_split, CFG.frag_unmappable)
    for pipe in ["raw", "repaired"]:
        a = make_condition(TASK, CFG, "fragmentation", 0.4, pipe, rng_for(0, "fragmentation", 0.4))
        b = make_condition(TASK, CFG, "frag_sens", 0.4, pipe, rng_for(0, "frag_sens", 0.4), v)
        pd.testing.assert_frame_equal(a, b)


def test_more_unmappable_keys_lose_more_lines():
    from sme_dq_ml.defects import rng_for
    n = [len(make_condition(TASK, CFG, "frag_sens", 0.4, "repaired", rng_for(0, "frag_sens", 0.4), f"s50-30-20_u{u:.2f}"))
         for u in (0.0, 0.5, 1.0)]
    assert n[0] == len(TASK.obs_clean) and n[0] > n[1] > n[2]


def test_inductive_repair_with_all_customers_equals_transductive():
    from sme_dq_ml.defects import rng_for
    for d in ["missing", "format_drift", "combined"]:
        a = make_condition(TASK, CFG, d, 0.2, "repaired", rng_for(0, d, 0.2))
        b = make_condition(TASK, CFG, d, 0.2, "repaired_ind", rng_for(0, d, 0.2), fit_customers=set(TASK.customers))
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_inductive_repair_uses_training_customers_only():
    from sme_dq_ml.defects import repair_format_price
    t = TASK.obs_clean.copy()
    t.loc[t["_cid"] == TASK.customers[0], "Price"] *= 1000      # an outlier customer outside the fit set
    fit = (t["_cid"] != TASK.customers[0]).values
    out = repair_format_price(t, fit)
    assert (out.loc[~fit, "Price"].values < t.loc[~fit, "Price"].values).all()


def test_injected_duplicates_are_flagged_and_repairs_leave_clean_data_unchanged():
    from sme_dq_ml.defects import rng_for
    t = make_condition(TASK, CFG, "duplicates", 0.3, "injected", rng_for(0, "duplicates", 0.3))
    assert t["_dup"].sum() == len(t) - len(TASK.obs_clean)
    # (the date rule needs real invoice density, ~50 invoices a day; the synthetic table has ~1)
    from sme_dq_ml.defects import repair_format_price, repair_keys, repair_missing
    c = TASK.obs_clean
    out = repair_keys(repair_missing(repair_format_price(repair_near_duplicates(repair_duplicates(c)))),
                      set(TASK.customers))
    pd.testing.assert_frame_equal(out, c)


def test_weighted_auc_matches_sklearn():
    from sklearn.metrics import roc_auc_score
    from sme_dq_ml.temporal_analysis import bootstrap_weights, weighted_auc
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = np.round(rng.random(300) + 0.3 * y, 1)                      # with ties
    W = bootstrap_weights(300, 5, 1)
    got = weighted_auc(s, y, W)
    assert np.isclose(got[0], roc_auc_score(y, s))
    for b in range(1, 6):
        idx = np.repeat(np.arange(300), W[b].astype(int))
        assert np.isclose(got[b], roc_auc_score(y[idx], s[idx]))


def test_corrected_t_is_wider_than_naive():
    from sme_dq_ml.analysis import corrected_t
    d = np.random.default_rng(0).normal(0.01, 0.01, 25)
    c = corrected_t(d, 5)
    assert np.isclose(c["se"], d.std(ddof=1) * np.sqrt(1 / 25 + 1 / 4))
    assert c["ci95_hi"] - c["ci95_lo"] > 2 * 2.06 * d.std(ddof=1) / 5


def test_condition_counts():
    from sme_dq_ml.experiment import conditions, n_expected
    conds = conditions(Config())
    assert len(conds) == len(set(conds))
    assert ("frag_sens", 0.4, "repaired", "s50-30-20_u0.25") not in conds      # equals the main D1 condition
    assert n_expected(Config(), True) > n_expected(Config(), False)


def test_diagnostics_audit_counts_injected_errors():
    from sme_dq_ml.diagnostics import line_audit
    from sme_dq_ml.defects import rng_for
    inj = make_condition(TASK, CFG, "format_drift", 0.4, "injected", rng_for(0, "format_drift", 0.4))
    rep = make_condition(TASK, CFG, "format_drift", 0.4, "repaired", rng_for(0, "format_drift", 0.4))
    a, b = line_audit(TASK.obs_clean, inj, TASK.cutoff), line_audit(TASK.obs_clean, rep, TASK.cutoff)
    assert a["price_wrong"] > 0 and b["price_wrong"] < a["price_wrong"]
