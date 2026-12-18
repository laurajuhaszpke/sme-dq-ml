"""Analysis of the version 2.1 experiments.

Cross-validation (cv21): Nadeau-Bengio corrected t-test over seeds x folds, as in version 2, plus a
conservative seed-level check (one mean per seed, ordinary t-test with seeds - 1 degrees of freedom).
Shares of the D1 loss explained by a control are ratios of mean paired differences with the
delta-method interval of version 2 (`ratio_ci`, covariance included).

Temporal (temporal21, cutoffs): paired bootstrap over customers AND defect realizations. In every
resample, customers are drawn with replacement (multinomial weights, the same for both sides of a
contrast) and the realizations are drawn with replacement too, so the interval also covers the
variation between defect draws. The customer-only interval (realizations fixed, as in version 2) is
kept for comparison. p-values come from the bootstrap standard error (normal approximation).
"""
import numpy as np
import pandas as pd
from scipy import stats

from .analysis import corrected_t, holm, ratio_ci
from .models import AUTOML, DUMMY, FIXED_MODELS, GB_SCALED, RECENCY, SPEND_MEAN, SPEND_MODELS
from .temporal_analysis import bootstrap_weights, weighted_auc
from .v21 import CHURN, SPEND

METRIC = {CHURN: "roc_auc", SPEND: "spearman"}
CHURN_MODELS = FIXED_MODELS
SPEND_REAL = SPEND_MODELS


def label(cond) -> str:
    d, l, p = cond[:3]
    v = cond[3] if len(cond) > 3 else ""
    name = {"clean": "clean", "fragmentation": "D1", "missing_struct": "D2s", "duplicates_struct": "D3s",
            "format_drift": "D4", "format_price": "D4 price", "format_date": "D4 date", "combined": "D6",
            "combined_nofrag": "D6 without D1", "sample_size": "D5", "stale": "D7"}[d]
    if d == "clean":
        return "clean"
    return f"{name} {l:g} {p}" + (f" [{v}]" if v else "")


# ======================================================================== cross-validation
def _series(res, task, cond, model):
    d, l, p, v = cond
    g = res[(res.task == task) & (res.model == model) & (res.defect == d) & (res.level == round(l, 2))
            & (res.pipeline == p) & (res.variant == v)]
    return g.set_index(["seed", "fold"])[METRIC[task]].sort_index()


def seed_level(d: pd.Series) -> dict:
    """One mean per seed; ordinary t-test with (seeds - 1) degrees of freedom."""
    m = d.groupby(level="seed").mean()
    if len(m) < 2:
        return {"seed_ci95_lo": np.nan, "seed_ci95_hi": np.nan, "seed_p": np.nan}
    se = m.std(ddof=1) / np.sqrt(len(m))
    q = stats.t.ppf(0.975, len(m) - 1)
    p = 2 * stats.t.sf(abs(m.mean() / se), len(m) - 1) if se > 0 else 0.0
    return {"seed_ci95_lo": m.mean() - q * se, "seed_ci95_hi": m.mean() + q * se, "seed_p": p}


def cv_contrasts(res: pd.DataFrame, cfg, c21) -> pd.DataFrame:
    """All A - B contrasts of the cv21 part. `family` = primary_spend for the pre-specified spend tests."""
    clean = ("clean", 0.0, "clean", "")
    rows = []

    def add(task, model, kind, a, b, fam="secondary"):
        A, B = _series(res, task, a, model), _series(res, task, b, model)
        if not len(A) or not len(B):
            return
        d = (A - B).dropna()
        rows.append({"task": task, "metric": METRIC[task], "model": model, "contrast": kind, "A": label(a),
                     "B": label(b), "family": fam, "n_pairs": len(d), **corrected_t(d.values, cfg.n_folds),
                     **seed_level(d)})

    for task, models in ((CHURN, [RECENCY] + CHURN_MODELS), (SPEND, [RECENCY] + SPEND_REAL)):
        for model in models:
            for l in c21.control_levels:
                raw, rep = ("fragmentation", l, "raw", ""), ("fragmentation", l, "repaired", "")
                prim = "primary_spend" if task == SPEND and l == c21.value_level and model != RECENCY else "secondary"
                add(task, model, "drop", clean, raw, prim)
                add(task, model, "repair gain", rep, raw, prim)
                for v in ("restore_recency", "restore_recency_window", "only_recency", "keep_last_invoice",
                          "random_invoice_loss"):
                    add(task, model, "drop", clean, ("fragmentation", l, "raw", v), "controls")
                    add(task, model, "control - D1 raw", ("fragmentation", l, "raw", v), raw, "controls")
            lv = c21.value_level
            for d in ("missing_struct", "duplicates_struct", "format_drift", "format_price"):
                add(task, model, "drop", clean, (d, lv, "raw", ""))
                add(task, model, "repair gain", (d, lv, "repaired", ""), (d, lv, "raw", ""))
            for d in ("format_drift", "format_price"):
                for v in ("restore_monetary", "only_monetary"):
                    add(task, model, "drop", clean, (d, lv, "raw", v), "controls")
            cl = cfg.combined_level
            prim = "primary_spend" if task == SPEND and model != RECENCY else "secondary"
            add(task, model, "drop", clean, ("combined", cl, "raw", ""), prim)
            add(task, model, "repair gain", ("combined", cl, "repaired", ""), ("combined", cl, "raw", ""))
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for (task, fam), g in out.groupby(["task", "family"]):
        out.loc[g.index, "p_holm"] = holm(g["p"].values)
    return out


def recency_shares(res: pd.DataFrame, cfg, c21) -> pd.DataFrame:
    """Share of the D1 raw loss that each control accounts for (ratio of mean paired differences).

    restore_*        (control - D1 raw) / (clean - D1 raw): share of the loss removed by putting the group back
    only_recency     (clean - control) / (clean - D1 raw): share of the loss reproduced by the group alone
    keep_last_invoice, random_invoice_loss: (clean - control) / (clean - D1 raw): loss of a matched history
                     loss relative to the D1 loss
    """
    clean = ("clean", 0.0, "clean", "")
    rows = []
    for task, models in ((CHURN, [RECENCY] + CHURN_MODELS), (SPEND, [RECENCY] + SPEND_REAL)):
        for model in models:
            C = _series(res, task, clean, model)
            for l in c21.control_levels:
                R = _series(res, task, ("fragmentation", l, "raw", ""), model)
                if not len(R):
                    continue
                den = (C - R)
                for v in ("restore_recency", "restore_recency_window", "only_recency", "keep_last_invoice",
                          "random_invoice_loss"):
                    V = _series(res, task, ("fragmentation", l, "raw", v), model)
                    if not len(V):
                        continue
                    num = (V - R) if v.startswith("restore") else (C - V)
                    idx = num.dropna().index.intersection(den.dropna().index)
                    r, lo, hi = ratio_ci(num.loc[idx].values, den.loc[idx].values, cfg.n_folds)
                    rows.append({"task": task, "model": model, "level": l, "control": v, "D1_drop": den.mean(),
                                 "numerator": num.mean(), "share": r, "ci95_lo": lo, "ci95_hi": hi})
    return pd.DataFrame(rows)


def cv_summary(res: pd.DataFrame) -> pd.DataFrame:
    metrics = [m for m in ["roc_auc", "pr_auc", "brier", "prec_top20", "spearman", "r2_log", "capture_top20"]
               if m in res]
    g = res.groupby(["task", "defect", "level", "pipeline", "variant", "model"])[metrics].mean().reset_index()
    return g.rename(columns={"pr_auc": "average_precision"})


# ======================================================================== temporal
def weighted_spearman(pred: np.ndarray, y: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Spearman correlation of one prediction vector under each row of W (B x n): the exact rank
    correlation of the resampled data (repeated customers are ties, mid-ranks)."""
    def wranks(x):
        order = np.argsort(x, kind="stable")
        xs, Ws = x[order], W[:, order]
        starts = np.r_[0, np.flatnonzero(np.diff(xs)) + 1]
        G = np.add.reduceat(Ws, starts, axis=1)
        mid = np.cumsum(G, axis=1) - G + (G + 1) / 2
        grp = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(xs)]))
        R = np.empty_like(Ws)
        R[:, order] = mid[:, grp]
        return R
    rp, ry = wranks(pred.astype(np.float64)), wranks(y.astype(np.float64))
    tot = W.sum(1, keepdims=True)
    mp, my = (W * rp).sum(1, keepdims=True) / tot, (W * ry).sum(1, keepdims=True) / tot
    cov = (W * (rp - mp) * (ry - my)).sum(1)
    sd = np.sqrt((W * (rp - mp) ** 2).sum(1) * (W * (ry - my) ** 2).sum(1))
    return np.where(sd > 0, cov / np.where(sd > 0, sd, 1), 0.0)


class Boot21:
    def __init__(self, meta: dict, preds: dict, B: int, seed: int = 2025):
        self.meta, self.preds, self.B = meta, preds, B
        self.cohorts = {k[len("cohort_"):]: v.astype(bool) for k, v in meta.items() if k.startswith("cohort_")}
        self.W = {c: bootstrap_weights(int(m.sum()), B, seed + i) for i, (c, m) in enumerate(self.cohorts.items())}
        self.R = 1 + max(k[0] for k in preds)
        rng = np.random.default_rng(seed + 99)
        self.ridx = rng.integers(0, self.R, size=(B, self.R))
        self._cache = {}

    def metric(self, cond, task, model, budget, cohort):
        """R x (B + 1) matrix: metric per realization, column 0 = original sample."""
        key = (cond, task, model, budget, cohort)
        if key not in self._cache:
            m = self.cohorts[cohort]
            y = self.meta["y" if task == CHURN else "spend"][m]
            if task == CHURN and len(np.unique(y)) < 2:
                self._cache[key] = None
                return None
            rows = []
            for r in range(self.R):
                p = self.preds.get((r,) + cond + (task, model, budget))
                if p is None:
                    rows = None
                    break
                f = weighted_auc if task == CHURN else weighted_spearman
                rows.append(f(p[m], y, self.W[cohort]))
            self._cache[key] = None if rows is None else np.vstack(rows)
        return self._cache[key]

    def contrast(self, a, b):
        """a, b = (cond, task, model, budget, cohort). Returns estimate and both intervals."""
        A, Bm = self.metric(*a), self.metric(*b)
        if A is None or Bm is None:
            return None
        D = A - Bm                                   # R x (B + 1)
        est = D[:, 0].mean()
        cust = D[:, 1:].mean(0)                       # customer-only bootstrap (realizations fixed)
        both = np.take_along_axis(D[:, 1:].T, self.ridx, axis=1).mean(1)   # customers x realizations
        se = both.std(ddof=1)
        p = 2 * stats.norm.sf(abs(est) / se) if se > 0 else (1.0 if est == 0 else 0.0)
        return {"estimate": est, "se": se, "ci95_lo": np.quantile(both, 0.025), "ci95_hi": np.quantile(both, 0.975),
                "ci90_lo": np.quantile(both, 0.05), "ci90_hi": np.quantile(both, 0.95), "p": p,
                "cust_ci95_lo": np.quantile(cust, 0.025), "cust_ci95_hi": np.quantile(cust, 0.975),
                "value_A": A[:, 0].mean(), "value_B": Bm[:, 0].mean(), "realization_sd": D[:, 0].std(ddof=1) if self.R > 1 else np.nan,
                "realization_min": D[:, 0].min(), "n_realizations": self.R}


def assign_holm(out: pd.DataFrame) -> pd.DataFrame:
    """Holm adjustment within each family."""
    out = out.copy()
    out["p_holm"] = np.nan
    for fam, g in out.groupby("family"):
        out.loc[g.index, "p_holm"] = holm(g["p"].values)
    return out


def refamily(out: pd.DataFrame) -> pd.DataFrame:
    """Version 2.2.1 correction for result files written by 2.2.0: spend D5/D7 comparisons of random forest
    and gradient boosting had been put into the inactivity D5/D7 family (their model names are shared
    between the tasks). Moves them to the secondary family and recomputes the Holm-adjusted p-values."""
    out = out.copy()
    wrong = (out.family == "d5_d7") & (out.task == SPEND)
    out.loc[wrong, "family"] = "secondary"
    return assign_holm(out)


def temporal_contrasts(bs: Boot21, conds: list, cfg, c21, test_cutoff: str) -> pd.DataFrame:
    clean = ("clean", 0.0, "clean")
    have = set(conds)
    rows = []

    def add(task, model, budget, kind, a, b, cohort, fam="secondary", model_b=None, budget_b=None):
        if a not in have or b not in have:
            return
        r = bs.contrast((a, task, model, budget, cohort),
                        (b, task, model_b or model, budget if budget_b is None else budget_b, cohort))
        if r is None:
            return
        rows.append({"test_cutoff": test_cutoff, "task": task, "metric": METRIC[task], "cohort": cohort,
                     "model": model if model_b is None else f"{model} vs {model_b}", "contrast": kind, "A": label(a),
                     "B": label(b), "family": fam, **r})

    lv, cl = c21.value_level, cfg.combined_level
    for cohort in bs.cohorts:
        for task, models in ((CHURN, [RECENCY] + CHURN_MODELS + [GB_SCALED, AUTOML]), (SPEND, [RECENCY] + SPEND_REAL)):
            for model in models:
                budget = cfg.automl_seconds if model == AUTOML else 0
                prim = "primary" if cohort == "all" and model != RECENCY else "secondary"
                if task == SPEND and prim == "primary":
                    prim = "primary_spend"
                for c in conds:
                    if c == clean:
                        continue
                    d, l, p = c
                    if p == "raw":
                        is_prim = (d == "fragmentation" and l == lv) or d == "combined"
                        fam = prim if is_prim else "secondary"
                        if d in ("sample_size", "stale"):
                            # D5/D7 family: inactivity task, all customers, the four models (as in the CV design);
                            # the spend comparisons belong to the secondary family for every regression model.
                            fam = ("d5_d7" if task == CHURN and cohort == "all" and model in CHURN_MODELS + [AUTOML]
                                   else "secondary")
                        if model == GB_SCALED and d != "sample_size":
                            continue
                        add(task, model, budget, "drop", clean, c, cohort, fam)
                        rep = (d, l, "repaired")
                        add(task, model, budget, "repair gain", rep, c, cohort,
                            prim if d == "fragmentation" and l == lv else "secondary")
            if task == CHURN:
                for d, l in (("fragmentation", lv), ("combined", cl)):
                    add(CHURN, "Logistic Regression", 0, "repaired simple model - raw AutoML", (d, l, "repaired"),
                        (d, l, "raw"), cohort, model_b=AUTOML, budget_b=cfg.automl_seconds)
                add(CHURN, AUTOML, cfg.automl_seconds, "AutoML - logistic regression (clean)", clean, clean, cohort,
                    model_b="Logistic Regression", budget_b=0)
    out = pd.DataFrame(rows)
    return assign_holm(out) if len(out) else out


def multi_metric(res: pd.DataFrame) -> pd.DataFrame:
    """Mean over realizations of every metric, all customers (point estimates)."""
    r = res[res.cohort == "all"]
    churn = r[r.task == CHURN].groupby(["test_cutoff", "defect", "level", "pipeline", "model", "budget_s"])[
        ["roc_auc", "pr_auc", "brier", "prec_top20", "lift_top20"]].mean().rename(columns={"pr_auc": "average_precision"})
    spend = r[r.task == SPEND].groupby(["test_cutoff", "defect", "level", "pipeline", "model", "budget_s"])[
        ["spearman", "r2_log", "mae_log", "capture_top20"]].mean()
    return churn.reset_index(), spend.reset_index()


def leakage_summary(leak: pd.DataFrame) -> pd.DataFrame:
    """Version 2 training snapshots: lines whose true date is after the snapshot cutoff (mean over realizations)."""
    if not len(leak):
        return leak
    cols = [c for c in ["v2_lines_from_future", "v2_lines", "v2_customers_with_future_lines",
                        "customers_features_differ", "n_customers"] if c in leak]
    g = leak.groupby(["defect", "level", "pipeline", "train_cutoff"])[cols].mean().reset_index()
    g["share_lines_from_future"] = g["v2_lines_from_future"] / g["v2_lines"]
    g["share_customers_affected"] = g["v2_customers_with_future_lines"] / g["n_customers"]
    return g


def compare_v2(res21: pd.DataFrame, v2_raw: pd.DataFrame, cfg) -> pd.DataFrame:
    """Mean ROC-AUC of the availability-correct design next to version 2 (90-day horizon, all customers)."""
    a = res21[(res21.task == CHURN) & (res21.cohort == "all")].groupby(
        ["defect", "level", "pipeline", "model", "budget_s"])["roc_auc"].mean().rename("auc_v21")
    v = v2_raw[(v2_raw.horizon == cfg.temporal_horizons[0]) & (v2_raw.cohort == "all")
               & (v2_raw.variant.fillna("") == "")]
    b = v.groupby(["defect", "level", "pipeline", "model", "budget_s"])["roc_auc"].mean().rename("auc_v2")
    out = pd.concat([a, b], axis=1, join="inner").reset_index()
    out["difference_v21_minus_v2"] = out["auc_v21"] - out["auc_v2"]
    return out
