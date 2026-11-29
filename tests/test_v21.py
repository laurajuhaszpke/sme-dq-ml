"""Tests of the version 2.1 additions (synthetic data, no download needed)."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from sme_dq_ml.config import Config
from sme_dq_ml.data import base_clean, build_task
from sme_dq_ml.features import build_features
from sme_dq_ml.v21 import (Config21, Snapshots21, control_features, control_lines, quarterly_cutoffs,
                           snapshot_features, spend_scores, spend_target)
from sme_dq_ml.v21_analysis import weighted_spearman
from test_defects import synthetic_clean

CFG = Config.quick()
C21 = Config21.quick()
CLEAN = base_clean(synthetic_clean(n_customers=300, seed=3))
TASK = build_task(CLEAN, CFG)


def test_quarterly_cutoffs_match_version2():
    assert quarterly_cutoffs("2011-09-01") == Config().train_cutoffs


def test_spend_target_matches_revenue():
    y = spend_target(CLEAN, TASK.customers, TASK.cutoff, 90)
    end = TASK.cutoff + pd.Timedelta(days=90)
    f = CLEAN[(CLEAN.InvoiceDate >= TASK.cutoff) & (CLEAN.InvoiceDate < end)]
    rev = (f.Quantity * f.Price).groupby(f.CustomerID).sum()
    c = rev.index[0]
    assert np.isclose(np.expm1(y[list(TASK.customers).index(c)]), rev.loc[c])
    assert (y >= 0).all()


def test_weighted_spearman_unit_weights_and_resample():
    rng = np.random.default_rng(0)
    p, y = rng.normal(size=60), rng.normal(size=60)
    y[:10] = 0.0                                                # ties, as in the spend target
    W = np.vstack([np.ones(60), rng.multinomial(60, np.full(60, 1 / 60))]).astype(float)
    r = weighted_spearman(p, y, W)
    assert np.isclose(r[0], spearmanr(p, y).statistic)
    idx = np.repeat(np.arange(60), W[1].astype(int))
    assert np.isclose(r[1], spearmanr(p[idx], y[idx]).statistic)


def test_keep_last_invoice_restores_recency():
    lines = control_lines(TASK, CFG, ("fragmentation", 0.4, "raw", "keep_last_invoice"), 0)
    X = build_features(lines, TASK.customers, TASK.cutoff)
    Xc = build_features(TASK.obs_clean, TASK.customers, TASK.cutoff)
    assert np.allclose(X.recency_days, Xc.recency_days)
    raw = control_lines(TASK, CFG, ("fragmentation", 0.4, "raw", ""), 0)
    assert len(lines) > len(raw)                                 # some history put back
    assert (X.frequency <= Xc.frequency).all()


def test_random_invoice_loss_matches_line_count():
    raw = control_lines(TASK, CFG, ("fragmentation", 0.4, "raw", ""), 0)
    rnd = control_lines(TASK, CFG, ("fragmentation", 0.4, "raw", "random_invoice_loss"), 0)
    lost_d1, lost_rnd = len(TASK.obs_clean) - len(raw), len(TASK.obs_clean) - len(rnd)
    assert lost_d1 <= lost_rnd <= lost_d1 + TASK.obs_clean.groupby("Invoice").size().max()


def test_feature_swap_controls():
    Xc = build_features(TASK.obs_clean, TASK.customers, TASK.cutoff)
    Xd = Xc * 2
    a = control_features(Xd, Xc, "restore_recency")
    assert (a.recency_days.values == Xc.recency_days.values).all() and (a.monetary == Xd.monetary).all()
    b = control_features(Xd, Xc, "only_monetary")
    assert (b.monetary == Xd.monetary).all() and (b.recency_days.values == Xc.recency_days.values).all()


def _snap():
    return Snapshots21(CLEAN, CFG, C21, CFG.cutoff_date, CFG.train_cutoffs)


def test_availability_invariant_and_v2_identity_without_date_changes():
    snap = _snap()
    # D1 moves no dates: the availability-correct snapshots equal version 2's
    for pipe in ("raw", "repaired"):
        _, _, leak = snapshot_features(snap, CFG, ("fragmentation", 0.4, pipe), 0)
        assert all(x["v2_lines_from_future"] == 0 for x in leak)
        if pipe == "raw":
            assert all(x["customers_features_differ"] == 0 for x in leak)
    # swapped dates: version 2 snapshots contain later lines, the new ones never do (checked inside)
    train, test, leak = snapshot_features(snap, CFG, ("format_date", 0.4, "raw"), 0)
    assert sum(x["v2_lines_from_future"] for x in leak) > 0
    assert set(train) == set(snap.cutoffs) and len(test) == len(snap.tasks[snap.test_cutoff].customers)


def test_test_snapshot_is_version2():
    snap = _snap()
    from sme_dq_ml.defects import make_lines, rng_for
    T = snap.test_cutoff
    v2 = make_lines(snap.history, snap.master, CFG, "combined", 0.2, "repaired", rng_for(1, "combined", 0.2), end=T)
    _, test, _ = snapshot_features(snap, CFG, ("combined", 0.2, "repaired"), 1)
    pd.testing.assert_frame_equal(test, build_features(v2, snap.tasks[T].customers, T))


def test_cohorts_partition():
    snap = _snap()
    c = snap.cohorts
    assert (c["seen"] ^ c["unseen"]).all()


def test_spend_scores_perfect_prediction():
    y = np.log1p(np.arange(100.0))
    s = spend_scores(y, y, 0.2)
    assert np.isclose(s["spearman"], 1) and np.isclose(s["r2_log"], 1)


def test_stale_and_sample_size_in_availability_design():
    snap = _snap()
    T = snap.test_cutoff
    tr_c, te_c, _ = snapshot_features(snap, CFG, ("clean", 0.0, "clean"), 0)
    tr_s, te_s, leak = snapshot_features(snap, CFG, ("stale", 60.0, "raw"), 0)
    for c in snap.cutoffs:                               # training extracts are complete
        pd.testing.assert_frame_equal(tr_c[c], tr_s[c])
    assert not leak
    assert (te_s.recency_days.fillna(1e9) >= te_c.recency_days.fillna(1e9)).all()   # the lag only makes recency older
    tr_5, te_5, _ = snapshot_features(snap, CFG, ("sample_size", 0.9, "raw"), 0)
    pd.testing.assert_frame_equal(te_5, te_c)            # D5 changes only the training customers (in the run loop)
