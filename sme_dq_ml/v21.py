"""Version 2.1 experiments (response to the second review).

Three parts, each written to its own results folder and resumable:

  cv21      Cross-validation design (same folds and defect realizations as version 2), fixed models.
            * Recency and monetary controls: defective features with one feature group put back from
              the clean data, and clean features with one defective group swapped in. They use the clean
              data, so they are diagnostics of the mechanism, not repair methods.
            * Matched history loss: (a) the same number of lines as D1 raw loses, removed as random whole
              invoices across all customers; (b) D1 raw with each affected customer's last invoice put back
              (history lost, recency kept).
            * Second downstream task: spend in the next 90 days, log(1 + spend), regression.
  temporal  Availability-correct temporal design at the version 2 test cutoff (2011-09-01). The defect is
            injected once into the history, as in version 2; each training snapshot then keeps only lines
            whose TRUE date is before its cutoff, and is handled raw or repaired with statistics learned
            from that snapshot alone. An invariant check stops the run if any line dated (truly) after a
            cutoff enters its snapshot. AutoML uses internal folds grouped by customer. Both tasks.
  cutoffs   The same availability-correct design at two earlier test cutoffs (2011-03-01, 2011-06-01),
            each with four quarterly training cutoffs before it; core conditions only.

The test snapshot is unchanged: the defect is handled on the whole history before the test cutoff,
exactly as in version 2. Labels (inactivity and spend) always come from the clean data.
"""
import os
import time
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .config import Config
from .data import build_task
from .defects import handle_lines, make_condition, make_lines, rng_for
from .experiment import load_done, run_id, scores
from .features import build_features
from .models import (AUTOML, DUMMY, FIXED_MODELS, GB_SCALED, RECENCY, SPEND_MEAN, FLAMLClassifier, make_models,
                     make_scaled_gb, make_spend_models)

RECENCY_GROUP = ["recency_days"]
RECENCY_WINDOW_GROUP = ["recency_days", "revenue_last90", "orders_last90"]
MONETARY_GROUP = ["monetary", "avg_order_value", "avg_unit_price", "revenue_last90", "total_quantity"]

CHURN, SPEND = "inactivity", "spend"


@dataclass(frozen=True)
class Config21:
    """Parameters added in version 2.1 (the version 2 `Config` is used unchanged for everything else)."""
    spend_horizon: int = 90                        # spend target: revenue within this many days after the cutoff
    control_levels: tuple = (0.1, 0.2, 0.4)        # D1 severities of the recency controls
    value_level: float = 0.4                       # severity of the value defects (D2s, D3s, D4)
    temporal_levels: tuple = (0.1, 0.2, 0.4)       # D1 severities in the availability-correct temporal design
    extra_test_cutoffs: tuple = ("2011-03-01", "2011-06-01")
    n_realizations_cutoffs: int = 5
    automl_grouped: bool = True                    # AutoML internal CV folds grouped by customer
    n_bootstrap: int = 1000                        # customer x realization bootstrap resamples
    leak_features: bool = False                    # also rebuild the version 2 snapshot features (slow; diagnostic)

    @classmethod
    def quick(cls) -> "Config21":
        return replace(cls(), control_levels=(0.4,), temporal_levels=(0.4,), extra_test_cutoffs=("2011-06-01",),
                       n_realizations_cutoffs=1, n_bootstrap=100)

    def to_dict(self):
        return asdict(self)


def quarterly_cutoffs(test_cutoff: str, n: int = 4) -> tuple:
    """Training cutoffs 12, 9, 6 and 3 months before the test cutoff (as in version 2)."""
    T = pd.Timestamp(test_cutoff)
    return tuple(str((T - pd.DateOffset(months=3 * k)).date()) for k in range(n, 0, -1))


def spend_target(clean: pd.DataFrame, customers: np.ndarray, cutoff: pd.Timestamp, days: int) -> np.ndarray:
    """log(1 + revenue in [cutoff, cutoff + days)) per customer, from the clean data."""
    end = cutoff + pd.Timedelta(days=days)
    f = clean[(clean["InvoiceDate"] >= cutoff) & (clean["InvoiceDate"] < end)]
    rev = (f["Quantity"] * f["Price"]).groupby(f["CustomerID"]).sum()
    return np.log1p(rev.reindex(customers).fillna(0.0).clip(lower=0).values)


def spend_scores(pred: np.ndarray, y: np.ndarray, top_share: float) -> dict:
    """Spearman rank correlation (primary), R2 and MAE on the log scale, and the share of the actual
    future revenue held by the customers ranked in the top `top_share` by the prediction."""
    from scipy.stats import spearmanr
    import warnings
    k = max(1, int(round(top_share * len(y))))
    top = np.argsort(-pred, kind="stable")[:k]
    rev = np.expm1(y)
    ss = ((y - y.mean()) ** 2).sum()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rho = spearmanr(pred, y).statistic if np.ptp(pred) > 0 and np.ptp(y) > 0 else 0.0
    return {"spearman": rho,
            "r2_log": 1 - ((y - pred) ** 2).sum() / ss if ss > 0 else np.nan,
            "mae_log": np.abs(y - pred).mean(),
            "capture_top20": rev[top].sum() / rev.sum() if rev.sum() > 0 else np.nan}


# ======================================================================== part 1: cv21
def cv21_conditions(cfg: Config, c21: Config21) -> list:
    """(defect, level, pipeline, variant). variant "" = the plain condition; other variants are controls."""
    conds = [("clean", 0.0, "clean", "")]
    for l in c21.control_levels:
        conds += [("fragmentation", l, "raw", ""), ("fragmentation", l, "repaired", "")]
        conds += [("fragmentation", l, "raw", v) for v in
                  ("restore_recency", "restore_recency_window", "only_recency", "keep_last_invoice",
                   "random_invoice_loss")]
    v = c21.value_level
    for d in ("missing_struct", "duplicates_struct", "format_drift", "format_price"):
        conds += [(d, v, "raw", ""), (d, v, "repaired", "")]
    for d in ("format_drift", "format_price"):
        conds += [(d, v, "raw", "restore_monetary"), (d, v, "raw", "only_monetary")]
    conds += [("combined", cfg.combined_level, "raw", ""), ("combined", cfg.combined_level, "repaired", "")]
    return conds


def control_lines(task, cfg: Config, cond: tuple, seed: int) -> pd.DataFrame:
    """Lines of a condition, including the two line-level controls of matched history loss."""
    defect, level, pipe, variant = cond
    rng = rng_for(seed, defect, level)
    if variant in ("", "restore_recency", "restore_recency_window", "only_recency", "restore_monetary",
                   "only_monetary"):
        return make_condition(task, cfg, defect, level, pipe, rng)
    obs = task.obs_clean
    raw = make_condition(task, cfg, "fragmentation", level, "raw", rng)
    lost = ~obs["_rid"].isin(set(raw["_rid"]))
    if variant == "keep_last_invoice":
        # each customer's last (true) invoice is put back if it was lost: history lost, recency kept
        last_inv = obs.loc[obs.groupby("CustomerID")["InvoiceDate"].idxmax(), ["CustomerID", "Invoice"]]
        last = obs.set_index(["CustomerID", "Invoice"]).index.isin(last_inv.set_index(["CustomerID", "Invoice"]).index)
        back = obs[lost & last]
        return pd.concat([raw[obs.columns.intersection(raw.columns)], back], ignore_index=True)
    if variant == "random_invoice_loss":
        # the same number of lines as D1 raw loses, removed as random whole invoices of any customer
        n_lost = int(lost.sum())
        r = np.random.default_rng([seed, 31, int(round(level * 100))])
        sizes = obs.groupby("Invoice").size()
        order = sizes.index.values[r.permutation(len(sizes))]
        cum = np.cumsum(sizes.loc[order].values)
        drop = set(order[: int(np.searchsorted(cum, n_lost)) + 1])
        return obs[~obs["Invoice"].isin(drop)]
    raise ValueError(variant)


def control_features(X_def: pd.DataFrame, X_clean: pd.DataFrame, variant: str) -> pd.DataFrame:
    X = X_def.copy()
    if variant == "restore_recency":
        X[RECENCY_GROUP] = X_clean[RECENCY_GROUP]
    elif variant == "restore_recency_window":
        X[RECENCY_WINDOW_GROUP] = X_clean[RECENCY_WINDOW_GROUP]
    elif variant == "only_recency":
        X = X_clean.copy()
        X[RECENCY_GROUP] = X_def[RECENCY_GROUP]
    elif variant == "restore_monetary":
        X[MONETARY_GROUP] = X_clean[MONETARY_GROUP]
    elif variant == "only_monetary":
        X = X_clean.copy()
        X[MONETARY_GROUP] = X_def[MONETARY_GROUP]
    return X


def footprint(X: pd.DataFrame, X_clean: pd.DataFrame, lines: pd.DataFrame, obs: pd.DataFrame) -> dict:
    """How much a condition changes the data: lines kept, and customers whose recency or monetary value moved."""
    rec_changed = ~np.isclose(X["recency_days"].fillna(-1), X_clean["recency_days"].fillna(-1))
    mon = X["monetary"].fillna(0).values
    monc = X_clean["monetary"].fillna(0).values
    mon_changed = np.abs(mon - monc) > 0.01 * np.abs(monc)
    lost = ~obs["_rid"].isin(set(lines["_rid"])) if "_rid" in lines else pd.Series(False, index=obs.index)
    return {"share_lines_lost": float(lost.mean()), "share_customers_recency_changed": float(rec_changed.mean()),
            "share_customers_history_lost": float((X["frequency"] < X_clean["frequency"]).mean()),
            "share_customers_monetary_changed": float(mon_changed.mean())}


def run_cv21(task, clean: pd.DataFrame, cfg: Config, c21: Config21, out: str) -> pd.DataFrame:
    os.makedirs(out, exist_ok=True)
    raw_file, fp_file = os.path.join(out, "cv21_raw.csv"), os.path.join(out, "cv21_footprint.csv")
    rid = run_id(cfg, False, design="cv21-" + str(sorted(c21.to_dict().items())))
    keycols = ["seed", "fold", "defect", "level", "pipeline", "variant", "task", "model"]
    results, done = load_done(raw_file, rid, keycols)
    fps = pd.read_csv(fp_file).to_dict("records") if os.path.exists(fp_file) and results else []
    y = task.y
    ys = spend_target(clean, task.customers, task.cutoff, c21.spend_horizon)
    X_clean = build_features(task.obs_clean, task.customers, task.cutoff)
    conds = cv21_conditions(cfg, c21)
    churn_names = [RECENCY] + FIXED_MODELS
    spend_names = [n for n in make_spend_models(0, cfg) if n != SPEND_MEAN]
    n_exp = len(cfg.seeds) * cfg.n_folds * len(conds) * (len(churn_names) + len(spend_names))
    print(f"cv21: {len(conds)} conditions x {len(cfg.seeds)} seeds x {cfg.n_folds} folds; {n_exp:,} evaluations; "
          f"already done: {len(done):,}")
    t0 = time.time()
    for seed in cfg.seeds:
        folds = list(StratifiedKFold(n_splits=cfg.n_folds, shuffle=True, random_state=seed)
                     .split(np.zeros(len(y)), y))
        for cond in conds:
            defect, level, pipe, variant = cond
            todo = {(k, tk, n) for k in range(len(folds)) for tk, names in ((CHURN, churn_names), (SPEND, spend_names))
                    for n in names if (seed, k, defect, round(level, 2), pipe, variant, tk, n) not in done}
            if not todo:
                continue
            if defect == "clean":
                lines, X = task.obs_clean, X_clean
            else:
                lines = control_lines(task, cfg, cond, seed)
                X = control_features(build_features(lines, task.customers, task.cutoff), X_clean, variant)
            fps.append({"seed": seed, "defect": defect, "level": level, "pipeline": pipe, "variant": variant,
                        **footprint(X, X_clean, lines, task.obs_clean)})
            for k, (tr, te) in enumerate(folds):
                cm, sm = make_models(seed, cfg), make_spend_models(seed, cfg)
                for tk, names, models, target in ((CHURN, churn_names, cm, y), (SPEND, spend_names, sm, ys)):
                    for name in names:
                        if (k, tk, name) not in todo:
                            continue
                        model = models[name]
                        model.fit(X.iloc[tr], target[tr])
                        if tk == CHURN:
                            m = scores(model.predict_proba(X.iloc[te])[:, 1], y[te], cfg.top_share)
                        else:
                            m = spend_scores(model.predict(X.iloc[te]), ys[te], cfg.top_share)
                        results.append({"run_id": rid, "seed": seed, "fold": k, "defect": defect, "level": level,
                                        "pipeline": pipe, "variant": variant, "task": tk, "model": name,
                                        "n_train": len(tr), **m})
            pd.DataFrame(results).to_csv(raw_file, index=False)
            pd.DataFrame(fps).drop_duplicates(["seed", "defect", "level", "pipeline", "variant"], keep="last") \
                .to_csv(fp_file, index=False)
            print(f"cv21 seed {seed} | {defect:17s} {level:4} {pipe:9s} {variant:22s} | "
                  f"{(time.time() - t0) / 60:6.1f} min")
    res = pd.DataFrame(results)
    res["level"] = res["level"].round(2)
    res["variant"] = res["variant"].fillna("").astype(str)
    return res


# ======================================================================== parts 2-3: temporal
class Snapshots21:
    """Clean tasks and spend targets at every cutoff of one temporal design (one horizon)."""

    def __init__(self, clean: pd.DataFrame, cfg: Config, c21: Config21, test_cutoff: str, train_cutoffs: tuple):
        h = cfg.temporal_horizons[0]
        self.h = h
        self.test_cutoff = pd.Timestamp(test_cutoff)
        self.cutoffs = [pd.Timestamp(c) for c in train_cutoffs]
        for c in self.cutoffs:
            if c + pd.Timedelta(days=max(h, c21.spend_horizon)) > self.test_cutoff:
                raise ValueError(f"training cutoff {c.date()}: its label window overlaps the test period")
        self.true_date = clean["InvoiceDate"].values          # indexed by _rid (= row number of the clean data)
        assert (clean["_rid"].values == np.arange(len(clean))).all()
        self.history = clean[clean["InvoiceDate"] < self.test_cutoff].reset_index(drop=True)
        self.master = set(self.history["CustomerID"].unique())
        self.tasks = {c: build_task(clean, cfg, cutoff=str(c.date()), horizon_days=h)
                      for c in self.cutoffs + [self.test_cutoff]}
        self.spend = {c: spend_target(clean, self.tasks[c].customers, c, c21.spend_horizon) for c in self.tasks}
        test = self.tasks[self.test_cutoff]
        seen = set(np.concatenate([self.tasks[c].customers for c in self.cutoffs]))
        self.cohorts = {"all": np.ones(len(test.customers), bool), "active": test.is_active.astype(bool),
                        "seen": np.isin(test.customers, list(seen)), "unseen": ~np.isin(test.customers, list(seen))}

    def true_dates(self, lines: pd.DataFrame) -> np.ndarray:
        return self.true_date[lines["_rid"].values]


def temporal21_conditions(cfg: Config, c21: Config21, core: bool = False) -> list:
    conds = [("clean", 0.0, "clean")]
    lv = c21.value_level
    if core:
        return conds + [(d, l, p) for d, l in (("fragmentation", lv), ("combined", cfg.combined_level))
                        for p in ("raw", "repaired")]
    for l in c21.temporal_levels:
        conds += [("fragmentation", l, "raw"), ("fragmentation", l, "repaired")]
    for d in ("missing_struct", "duplicates_struct", "format_drift", "format_price", "format_date"):
        conds += [(d, lv, "raw"), (d, lv, "repaired")]
    for d in ("combined", "combined_nofrag"):
        conds += [(d, cfg.combined_level, "raw"), (d, cfg.combined_level, "repaired")]
    conds.append(("sample_size", 0.9, "raw"))                       # D5: 10% of the training customers
    conds += [("stale", float(d), "raw") for d in cfg.stale_days]   # D7: refresh lag in the test snapshot
    return conds


def horizon_conditions(c21: "Config21") -> list:
    """Second horizon (60 days): fragmentation only, which moves no dates."""
    lv = c21.value_level
    return [("clean", 0.0, "clean"), ("fragmentation", lv, "raw"), ("fragmentation", lv, "repaired")]


def automl21_conditions(cfg: Config, c21: Config21) -> set:
    lv = c21.value_level
    s = {("clean", 0.0, "clean")}
    for d in ("fragmentation", "format_drift", "missing_struct", "duplicates_struct"):
        s |= {(d, lv, "raw"), (d, lv, "repaired")}
    s |= {("combined", cfg.combined_level, "raw"), ("combined", cfg.combined_level, "repaired")}
    s |= {("sample_size", 0.9, "raw"), ("stale", float(max(cfg.stale_days)), "raw")}
    return s


def snapshot_features(snap: Snapshots21, cfg: Config, cond: tuple, r: int, leak_features: bool = True):
    """Availability-correct training features, the test features, and the version 2 leakage count."""
    defect, level, pipe = cond
    T = snap.test_cutoff
    leak = []
    if defect in ("clean", "sample_size", "stale"):
        train = {c: build_features(snap.history, snap.tasks[c].customers, c) for c in snap.cutoffs}
        test_lines = snap.history
        if defect == "stale":     # D7: the test extract lacks the last `level` days; training extracts are complete
            test_lines = snap.history[snap.history["InvoiceDate"] < T - pd.Timedelta(days=int(level))]
        return train, build_features(test_lines, snap.tasks[T].customers, T), leak
    injected = make_lines(snap.history, snap.master, cfg, defect, level, "injected", rng_for(r, defect, level), end=T)
    full = handle_lines(injected, snap.master, cfg, defect, pipe)          # test snapshot: as in version 2
    test = build_features(full, snap.tasks[T].customers, T)
    tdi = snap.true_dates(injected)
    tdf = snap.true_dates(full)
    train = {}
    for c in snap.cutoffs:
        cn = np.datetime64(c)
        S = handle_lines(injected[tdi < cn], snap.master, cfg, defect, pipe)   # statistics from this snapshot only
        if (snap.true_dates(S) >= cn).any():
            raise RuntimeError(f"availability check failed: {defect} {level} {pipe} r{r}: a line with a true "
                               f"date after {c.date()} entered the training snapshot")
        train[c] = build_features(S, snap.tasks[c].customers, c)
        # version 2 built this snapshot from the fully handled history, cut on the recorded dates
        v2 = full[full["InvoiceDate"] < c]
        late = snap.true_dates(v2) >= cn
        row = {"realization": r, "defect": defect, "level": level, "pipeline": pipe, "train_cutoff": str(c.date()),
               "v2_lines_from_future": int(late.sum()), "v2_lines": int(len(v2)),
               "v2_customers_with_future_lines": int(v2.loc[late, "_cid"].nunique()),
               "n_customers": int(len(snap.tasks[c].customers))}
        if leak_features:
            X_v2 = build_features(v2, snap.tasks[c].customers, c)
            row["customers_features_differ"] = int((~np.isclose(X_v2.fillna(-9).values,
                                                                train[c].fillna(-9).values)).any(1).sum())
        leak.append(row)
    return train, test, leak


def run_temporal21(clean: pd.DataFrame, cfg: Config, c21: Config21, out: str, test_cutoff: str, train_cutoffs: tuple,
                   conds: list, n_real: int, use_automl: bool = True) -> pd.DataFrame:
    os.makedirs(out, exist_ok=True)
    pred_dir = os.path.join(out, "predictions")
    os.makedirs(pred_dir, exist_ok=True)
    raw_file, leak_file = os.path.join(out, "temporal21_raw.csv"), os.path.join(out, "v2_leakage.csv")
    cfg = replace(cfg, cutoff_date=test_cutoff, train_cutoffs=train_cutoffs, temporal_horizons=(cfg.temporal_horizons[0],))
    snap = Snapshots21(clean, cfg, c21, test_cutoff, train_cutoffs)
    T = snap.test_cutoff
    tt = snap.tasks[T]
    np.savez_compressed(os.path.join(pred_dir, "test_customers.npz"), customers=tt.customers.astype(str), y=tt.y,
                        spend=snap.spend[T], **{f"cohort_{k}": v for k, v in snap.cohorts.items()})
    rid = run_id(cfg, use_automl, design=f"temporal21-{test_cutoff}-{n_real}-" + str(sorted(c21.to_dict().items())))
    keycols = ["realization", "defect", "level", "pipeline", "task", "model", "budget_s", "cohort"]
    results, done = load_done(raw_file, rid, keycols)
    leaks = pd.read_csv(leak_file).to_dict("records") if os.path.exists(leak_file) and results else []
    automl_set = automl21_conditions(cfg, c21) if use_automl else set()
    Xs, ys, gs = {}, {}, {}
    n_tr = sum(len(snap.tasks[c].customers) for c in snap.cutoffs)
    print(f"temporal21 test {test_cutoff}: training cutoffs {', '.join(train_cutoffs)}; {n_tr:,} training rows, "
          f"{len(tt.customers):,} test customers ({snap.cohorts['unseen'].sum():,} not in any training snapshot); "
          f"{len(conds)} conditions x {n_real} realizations; already done: {len(done):,} rows")
    t0 = time.time()
    for r in range(n_real):
        for cond in conds:
            defect, level, pipe = cond
            fname = os.path.join(pred_dir, f"r{r}_{defect}_{level}_{pipe}.npz")
            if os.path.exists(fname) and any(k[:4] == (r, defect, round(level, 2), pipe) for k in done):
                continue
            results = [x for x in results if (x["realization"], x["defect"], round(x["level"], 2), x["pipeline"])
                       != (r, defect, round(level, 2), pipe)]
            leaks = [x for x in leaks if (x["realization"], x["defect"], round(x["level"], 2), x["pipeline"])
                     != (r, defect, round(level, 2), pipe)]
            train, Xte, leak = snapshot_features(snap, cfg, cond, r, c21.leak_features)
            leaks += leak
            Xtr = pd.concat([train[c] for c in snap.cutoffs], ignore_index=True)
            ytr = np.concatenate([snap.tasks[c].y for c in snap.cutoffs])
            str_ = np.concatenate([snap.spend[c] for c in snap.cutoffs])
            groups = np.concatenate([snap.tasks[c].customers for c in snap.cutoffs])
            if defect == "sample_size":   # D5: keep a random share of the training customers (as in version 2)
                pool = np.unique(groups)
                sub = np.random.default_rng([r, 7, int(round((1 - level) * 100))])
                keep = sub.choice(pool, size=int(round((1 - level) * len(pool))), replace=False)
                m = np.isin(groups, keep)
                Xtr, ytr, str_, groups = Xtr[m].reset_index(drop=True), ytr[m], str_[m], groups[m]
            yte, ste = tt.y, snap.spend[T]
            plan = [(CHURN, n, 0) for n in [DUMMY, RECENCY] + FIXED_MODELS]
            if defect in ("clean", "sample_size"):
                plan.append((CHURN, GB_SCALED, 0))
            if cond in automl_set:
                plan.append((CHURN, AUTOML, cfg.automl_seconds))
            plan += [(SPEND, n, 0) for n in make_spend_models(r, cfg)]
            cm, sm = make_models(r, cfg), make_spend_models(r, cfg)
            preds = {}
            for tk, name, budget in plan:
                if name == AUTOML:
                    model = FLAMLClassifier(budget, r)
                    model.fit(Xtr, ytr, groups=groups if c21.automl_grouped else None)
                elif name == GB_SCALED:
                    model = make_scaled_gb(len(ytr), r, cfg)
                    model.fit(Xtr, ytr)
                elif tk == CHURN:
                    model = cm[name]
                    model.fit(Xtr, ytr)
                else:
                    model = sm[name]
                    model.fit(Xtr, str_)
                p = model.predict_proba(Xte)[:, 1] if tk == CHURN else model.predict(Xte)
                preds[f"{tk}|{name}|{budget}"] = p.astype(np.float32)
                for coh, m in snap.cohorts.items():
                    if tk == CHURN:
                        if len(np.unique(yte[m])) < 2:
                            continue
                        met = scores(p[m], yte[m], cfg.top_share)
                    else:
                        met = spend_scores(p[m], ste[m], cfg.top_share)
                    row = {"run_id": rid, "test_cutoff": test_cutoff, "realization": r, "defect": defect,
                           "level": level, "pipeline": pipe, "task": tk, "model": name, "budget_s": budget,
                           "cohort": coh, "n_train": len(Xtr), "n_test": int(m.sum()), **met}
                    if hasattr(model, "best_"):
                        row["automl_best"] = model.best_
                    results.append(row)
                    done.add((r, defect, round(level, 2), pipe, tk, name, budget, coh))
            np.savez_compressed(fname, **preds)
            pd.DataFrame(results).to_csv(raw_file, index=False)
            if leaks:
                pd.DataFrame(leaks).to_csv(leak_file, index=False)
            print(f"temporal21 {test_cutoff} r{r} | {defect:17s} {level:4} {pipe:9s} | {(time.time() - t0) / 60:6.1f} min")
    res = pd.DataFrame(results)
    res["level"] = res["level"].round(2)
    return res


def load_predictions21(out: str):
    pred_dir = os.path.join(out, "predictions")
    meta = dict(np.load(os.path.join(pred_dir, "test_customers.npz")))
    preds = {}
    for f in os.listdir(pred_dir):
        if not f.startswith("r") or not f.endswith(".npz"):
            continue
        parts = f[:-4].split("_")
        r, pipe = int(parts[0][1:]), parts[-1]
        level = round(float(parts[-2]), 2)
        defect = "_".join(parts[1:-2])
        with np.load(os.path.join(pred_dir, f)) as z:
            for k in z.files:
                tk, model, budget = k.split("|")
                preds[(r, defect, level, pipe, tk, model, int(budget))] = z[k]
    return meta, preds
