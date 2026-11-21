"""Temporal design: train on earlier snapshots whose labels are closed, test on a later snapshot.

For every realization r (independent defect draw and model seed):
  1. The defect is injected once into the clean history before the test cutoff, and the history is
     handled raw or repaired (repair learns from the whole defective history, as an SME would clean
     its database).
  2. Customer features are computed from that history at each training cutoff and at the test
     cutoff. Labels always come from clean data.
  3. Models are trained on the stacked training snapshots and scored on the test snapshot, for all
     customers and for the active cohort (a purchase within `active_days` before the test cutoff).

Exceptions: D7 (stale) removes the most recent days from the test snapshot only (the training
snapshots are complete historical extracts); D5 (sample size) keeps a random share of the
customers in the training snapshots. Test-set predictions are saved for the customer-level
paired bootstrap in `temporal_analysis`.
"""
import os
import time

import numpy as np
import pandas as pd

from .config import Config
from .data import build_task
from .defects import make_lines, rng_for
from .experiment import automl_conditions, load_done, run_id, scores
from .features import build_features
from .models import AUTOML, GB_SCALED, MODEL_NAMES, FLAMLClassifier, make_models, make_scaled_gb

KEYCOLS = ["realization", "horizon", "defect", "level", "pipeline", "variant", "model", "budget_s", "cohort"]


def temporal_conditions(cfg: Config) -> list:
    conds = [("clean", 0.0, "clean", "")]
    lv = cfg.automl_level
    for d, lvls in [("fragmentation", [l for l in cfg.levels if l > 0]), ("format_drift", [lv]),
                    ("format_price", [lv]), ("format_date", [lv]), ("missing_struct", [lv]),
                    ("duplicates_struct", [lv]), ("combined", [cfg.combined_level]),
                    ("combined_nofrag", [cfg.combined_level])]:
        for l in lvls:
            conds += [(d, l, "raw", ""), (d, l, "repaired", "")]
    conds.append(("sample_size", 0.9, "raw", ""))
    conds += [("stale", float(d), "raw", "") for d in cfg.stale_days]
    return conds


def long_budget_conditions(cfg: Config) -> list:
    lv = cfg.automl_level
    return [("clean", 0.0, "clean", ""), ("fragmentation", lv, "raw", ""), ("fragmentation", lv, "repaired", "")]


def model_plan(cond: tuple, r: int, horizon: int, cfg: Config, use_automl: bool) -> list:
    """(model name, AutoML budget in seconds; 0 for the fixed models) evaluated for one condition."""
    plan = [(n, 0) for n in MODEL_NAMES if n != AUTOML]
    if cond[0] in ("clean", "sample_size"):
        plan.append((GB_SCALED, 0))
    if use_automl and horizon == cfg.temporal_horizons[0]:
        if cond in automl_conditions(cfg):
            plan.append((AUTOML, cfg.automl_seconds))
        if cond in long_budget_conditions(cfg) and r < cfg.n_realizations_long:
            plan += [(AUTOML, b) for b in cfg.automl_long_seconds]
    return plan


def n_expected(cfg: Config, use_automl: bool) -> int:
    return 2 * sum(len(model_plan(c, r, h, cfg, use_automl)) for c in temporal_conditions(cfg)
                   for r in range(cfg.n_realizations) for h in cfg.temporal_horizons)


class Snapshots:
    """Clean tasks (customers, labels, active flags) at every cutoff and horizon."""

    def __init__(self, clean: pd.DataFrame, cfg: Config):
        self.test_cutoff = pd.Timestamp(cfg.cutoff_date)
        self.cutoffs = [pd.Timestamp(c) for c in cfg.train_cutoffs]
        for c in self.cutoffs:
            if c + pd.Timedelta(days=max(cfg.temporal_horizons)) > self.test_cutoff:
                raise ValueError(f"training cutoff {c.date()}: its label window overlaps the test period")
        self.history = clean[clean["InvoiceDate"] < self.test_cutoff].reset_index(drop=True)
        self.master = set(self.history["CustomerID"].unique())
        self.tasks = {(c, h): build_task(clean, cfg, cutoff=str(c.date()), horizon_days=h)
                      for c in self.cutoffs + [self.test_cutoff] for h in cfg.temporal_horizons}

    def customers(self, c):
        return self.tasks[(c, next(h for (cc, h) in self.tasks if cc == c))].customers

    def test(self, h):
        return self.tasks[(self.test_cutoff, h)]


def condition_features(snap: Snapshots, cfg: Config, cond: tuple, r: int):
    """Training feature blocks (one per training cutoff) and the test feature block for one condition."""
    defect, level, pipe, variant = cond
    T = snap.test_cutoff
    if defect in ("clean", "sample_size", "stale"):
        lines = snap.history
    else:
        lines = make_lines(snap.history, snap.master, cfg, defect, level, pipe, rng_for(r, defect, level),
                           end=T, variant=variant)
    train = {c: build_features(lines, snap.customers(c), c) for c in snap.cutoffs}
    test_lines = lines
    if defect == "stale":
        test_lines = lines[lines["InvoiceDate"] < T - pd.Timedelta(days=int(level))]
    test = build_features(test_lines, snap.customers(T), T)
    return train, test


def stack_training(snap: Snapshots, train: dict, h: int, keep_ids=None):
    Xs, ys = [], []
    for c, X in train.items():
        t = snap.tasks[(c, h)]
        y = t.y
        if keep_ids is not None:
            m = np.isin(t.customers, keep_ids)
            X, y = X[m], y[m]
        Xs.append(X)
        ys.append(y)
    return pd.concat(Xs, ignore_index=True), np.concatenate(ys)


def run_temporal(clean: pd.DataFrame, cfg: Config, results_dir: str, use_automl: bool = True) -> pd.DataFrame:
    """Run the temporal design; rows go to `temporal_raw.csv`, predictions to `temporal_predictions/`."""
    os.makedirs(results_dir, exist_ok=True)
    pred_dir = os.path.join(results_dir, "temporal_predictions")
    os.makedirs(pred_dir, exist_ok=True)
    raw_file = os.path.join(results_dir, "temporal_raw.csv")
    snap = Snapshots(clean, cfg)
    T = snap.test_cutoff
    test_ids = snap.customers(T)
    np.savez_compressed(os.path.join(pred_dir, "test_customers.npz"), customers=test_ids.astype(str),
                        active=snap.test(cfg.temporal_horizons[0]).is_active.astype(bool),
                        **{f"y_h{h}": snap.test(h).y for h in cfg.temporal_horizons})
    rid = run_id(cfg, use_automl, design="temporal")
    results, done = load_done(raw_file, rid, KEYCOLS)
    conds = temporal_conditions(cfg)
    print(f"Temporal design: {len(conds)} conditions x {cfg.n_realizations} realizations x "
          f"{len(cfg.temporal_horizons)} horizons; {n_expected(cfg, use_automl):,} result rows; "
          f"already done: {len(done):,}")
    for h in cfg.temporal_horizons:
        n_tr = sum(len(snap.tasks[(c, h)].customers) for c in snap.cutoffs)
        print(f"  horizon {h}: {n_tr:,} training rows from {len(snap.cutoffs)} snapshots, "
              f"{len(test_ids):,} test customers, inactivity rate {snap.test(h).y.mean():.1%}")

    t0 = time.time()
    for r in range(cfg.n_realizations):
        for cond in conds:
            defect, level, pipe, variant = cond
            plans = {h: model_plan(cond, r, h, cfg, use_automl) for h in cfg.temporal_horizons}
            needed = {(r, h, defect, round(level, 2), pipe, variant, n, b, coh)
                      for h, plan in plans.items() for n, b in plan for coh in ("all", "active")}
            fname = os.path.join(pred_dir, f"r{r}_{defect}_{level}_{pipe}{'_' + variant if variant else ''}.npz")
            if needed <= done and os.path.exists(fname):
                continue
            results = [x for x in results if (x["realization"], x["horizon"], x["defect"], round(x["level"], 2),
                                              x["pipeline"], x["variant"], x["model"], x["budget_s"],
                                              x["cohort"]) not in needed]   # recompute the condition whole
            train, Xte = condition_features(snap, cfg, cond, r)
            keep_ids = None
            if defect == "sample_size":
                pool = np.unique(np.concatenate([snap.customers(c) for c in snap.cutoffs]))
                sub = np.random.default_rng([r, 7, int(round((1 - level) * 100))])
                keep_ids = sub.choice(pool, size=int(round((1 - level) * len(pool))), replace=False)
            preds = {}
            for h, plan in plans.items():
                Xtr, ytr = stack_training(snap, train, h, keep_ids)
                t = snap.test(h)
                yte, act = t.y, t.is_active.astype(bool)
                base = make_models(r, cfg)
                for name, budget in plan:
                    if name == AUTOML:
                        model = FLAMLClassifier(budget, r)
                    elif name == GB_SCALED:
                        model = make_scaled_gb(len(ytr), r, cfg)
                    else:
                        model = base[name]
                    model.fit(Xtr, ytr)
                    prob = model.predict_proba(Xte)[:, 1]
                    preds[f"h{h}|{name}|{budget}"] = prob.astype(np.float32)
                    for coh, m in [("all", np.ones(len(yte), bool)), ("active", act)]:
                        row = {"run_id": rid, "realization": r, "horizon": h, "defect": defect, "level": level,
                               "pipeline": pipe, "variant": variant, "model": name, "budget_s": budget,
                               "cohort": coh, "n_train": len(ytr), "n_test": int(m.sum()),
                               **scores(prob[m], yte[m], cfg.top_share)}
                        if hasattr(model, "best_"):
                            row["automl_best"] = model.best_
                        results.append(row)
                        done.add((r, h, defect, round(level, 2), pipe, variant, name, budget, coh))
            np.savez_compressed(fname, **preds)
            pd.DataFrame(results).to_csv(raw_file, index=False)
            print(f"realization {r} | {defect:17s} {level:5} {pipe:9s} | {(time.time() - t0) / 60:6.1f} min")

    res = pd.DataFrame(results)
    res["level"] = res["level"].round(2)
    res["variant"] = res["variant"].fillna("").astype(str)
    return res


def load_predictions(results_dir: str):
    """Test customers, labels, active flags, and every saved prediction keyed by
    (realization, defect, level, pipeline, variant, horizon, model, budget)."""
    pred_dir = os.path.join(results_dir, "temporal_predictions")
    meta = dict(np.load(os.path.join(pred_dir, "test_customers.npz")))
    preds = {}
    for f in os.listdir(pred_dir):
        if not f.startswith("r") or not f.endswith(".npz"):
            continue
        parts = f[:-4].split("_")
        r = int(parts[0][1:])
        # defect names contain underscores: the level is the first part that parses as a number
        i = next(i for i in range(1, len(parts)) if _is_number(parts[i]))
        defect, level = "_".join(parts[1:i]), round(float(parts[i]), 2)
        pipe = parts[i + 1]
        if pipe == "repaired" and i + 2 < len(parts) and parts[i + 2] == "ind":
            pipe, rest = "repaired_ind", parts[i + 3:]
        else:
            rest = parts[i + 2:]
        variant = "_".join(rest)
        with np.load(os.path.join(pred_dir, f)) as z:
            for k in z.files:
                hh, model, budget = k.split("|")
                preds[(r, defect, level, pipe, variant, int(hh[1:]), model, int(budget))] = z[k]
    return meta, preds


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False
