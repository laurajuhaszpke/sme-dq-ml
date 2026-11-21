"""Cross-validation design: every condition x seed x fold x model, paired across conditions, resumable.

All conditions of one seed use the same stratified folds, so every comparison between conditions
is paired by (seed, fold, model). Defects are injected with a generator that depends only on
(seed, defect, level), so the raw, repaired and inductively repaired versions of a condition
share one defect realization.
"""
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .config import Config
from .data import Task
from .defects import ABLATION, DEFECTS, INDUCTIVE, make_condition, rng_for, variant_name
from .features import build_features
from .models import AUTOML, DUMMY, GB_SCALED, MODEL_NAMES, FLAMLClassifier, make_models, make_scaled_gb

KEYCOLS = ["seed", "fold", "defect", "level", "pipeline", "variant", "model"]


def conditions(cfg: Config) -> list:
    """All (defect, level, pipeline, variant) conditions of the cross-validation design.

    variant is "" except for the D1 sensitivity grid ("frag_sens"), where it names the channel
    split and the unmappable share. The default parameters are the "fragmentation" condition
    itself and are not repeated. Raw handling does not depend on the unmappable share (all
    mismatched keys are lost), so the raw grid only varies the split.
    """
    conds = [("clean", 0.0, "clean", "")]
    for defect in DEFECTS + ABLATION:
        for lvl in cfg.levels:
            if lvl > 0:
                conds += [(defect, lvl, "raw", ""), (defect, lvl, "repaired", "")]
    for frac in cfg.train_fractions[1:]:
        conds.append(("sample_size", round(1 - frac, 2), "raw", ""))
    for days in cfg.stale_days:
        conds.append(("stale", float(days), "raw", ""))
    for d in ["combined", "combined_nofrag"]:
        conds += [(d, cfg.combined_level, "raw", ""), (d, cfg.combined_level, "repaired", "")]
    conds.append(("repair_on_clean", 0.0, "repaired", ""))
    base = variant_name(cfg.frag_split, cfg.frag_unmappable)
    for split in cfg.sens_splits:
        v = variant_name(split, cfg.frag_unmappable)
        if v != base:
            conds.append(("frag_sens", cfg.sensitivity_level, "raw", v))
        for u in cfg.sens_unmappable:
            v = variant_name(split, u)
            if v != base:
                conds.append(("frag_sens", cfg.sensitivity_level, "repaired", v))
    for d in INDUCTIVE:
        lvl = cfg.combined_level if d == "combined" else cfg.inductive_level
        conds.append((d, lvl, "repaired_ind", ""))
    return conds


def automl_conditions(cfg: Config) -> set:
    """Conditions on which AutoML is also evaluated (as in version 1)."""
    a = cfg.automl_level
    conds = {("clean", 0.0, "clean", ""), ("sample_size", 0.9, "raw", ""),
             ("stale", float(max(cfg.stale_days)), "raw", "")}
    for d in ["fragmentation", "format_drift", "missing_struct", "duplicates_struct"]:
        conds |= {(d, a, "raw", ""), (d, a, "repaired", "")}
    conds |= {("combined", cfg.combined_level, "raw", ""), ("combined", cfg.combined_level, "repaired", "")}
    return conds


def scaled_gb_conditions(cfg: Config) -> set:
    """Conditions on which the gradient boosting with a scaled leaf size is also evaluated."""
    return {("clean", 0.0, "clean", "")} | {("sample_size", round(1 - f, 2), "raw", "")
                                            for f in cfg.train_fractions[1:]}


def models_for(cond: tuple, cfg: Config, use_automl: bool) -> list:
    names = [n for n in MODEL_NAMES if n != AUTOML]
    if use_automl and cond in automl_conditions(cfg):
        names.append(AUTOML)
    if cond in scaled_gb_conditions(cfg):
        names.append(GB_SCALED)
    return names


def n_expected(cfg: Config, use_automl: bool) -> int:
    return len(cfg.seeds) * cfg.n_folds * sum(len(models_for(c, cfg, use_automl)) for c in conditions(cfg))


def scores(prob: np.ndarray, yte: np.ndarray, top_share: float) -> dict:
    k = max(1, int(round(top_share * len(yte))))
    top = np.argsort(-prob, kind="stable")[:k]
    prec_top = yte[top].mean()
    return {"roc_auc": roc_auc_score(yte, prob),
            "pr_auc": average_precision_score(yte, prob),
            "f1": f1_score(yte, (prob >= 0.5).astype(int), zero_division=0),
            "brier": brier_score_loss(yte, prob),
            "prec_top20": prec_top, "lift_top20": prec_top / yte.mean(), "base_rate": yte.mean()}


def evaluate(model, Xtr, ytr, Xte, yte, top_share: float) -> dict:
    """Fit on the training fold and score the test fold."""
    model.fit(Xtr, ytr)
    out = scores(model.predict_proba(Xte)[:, 1], yte, top_share)
    if hasattr(model, "best_"):
        out["automl_best"] = model.best_
    return out


def run_id(cfg: Config, use_automl: bool, design: str = "cv") -> str:
    """Fingerprint of everything that changes the results; stored in every result row."""
    from . import __version__
    blob = json.dumps({**cfg.to_dict(), "automl": use_automl, "code": __version__, "design": design},
                      sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def read_results(raw_file: str) -> pd.DataFrame:
    res = pd.read_csv(raw_file, keep_default_na=True)
    res["level"] = res["level"].round(2)
    if "variant" in res:
        res["variant"] = res["variant"].fillna("").astype(str)
    return res


def load_done(raw_file: str, rid: str, keycols: list):
    """Rows already computed by this exact configuration (an interrupted run is resumed)."""
    if not os.path.exists(raw_file):
        return [], set()
    prev = read_results(raw_file)
    if "run_id" not in prev or (prev["run_id"].astype(str) != rid).any():
        raise RuntimeError(
            f"{raw_file} contains results from a different configuration (for example a --quick test) "
            "or from an older version of the code. Resuming would mix the two runs. "
            "Use a new --results-dir, or delete the file to start again.")
    return prev.to_dict("records"), set(map(tuple, prev[keycols].values.tolist()))


def fold_table(task: Task, cfg: Config) -> pd.DataFrame:
    """Test-fold assignment of every customer for every seed (exported for reproducibility)."""
    y, rows = task.y, []
    for seed in cfg.seeds:
        f = np.empty(len(y), dtype=int)
        for k, (_, te) in enumerate(StratifiedKFold(cfg.n_folds, shuffle=True, random_state=seed)
                                    .split(np.zeros(len(y)), y)):
            f[te] = k
        rows.append(pd.DataFrame({"seed": seed, "customer": task.customers, "test_fold": f, "target": y}))
    return pd.concat(rows, ignore_index=True)


def run_experiment(task: Task, cfg: Config, results_dir: str, use_automl: bool = True) -> pd.DataFrame:
    """Run all evaluations and save them to `results_dir/results_raw.csv` after every condition.

    Results already present in that file are skipped, so an interrupted run can be resumed.
    """
    os.makedirs(results_dir, exist_ok=True)
    raw_file = os.path.join(results_dir, "results_raw.csv")
    fold_table(task, cfg).to_csv(os.path.join(results_dir, "folds.csv"), index=False)
    y = task.y
    conds = conditions(cfg)
    rid = run_id(cfg, use_automl)
    results, done = load_done(raw_file, rid, KEYCOLS)
    print(f"{len(conds)} conditions: {n_expected(cfg, use_automl):,} evaluations; already done: {len(done):,}")

    t0 = time.time()
    for seed in cfg.seeds:
        folds = list(StratifiedKFold(n_splits=cfg.n_folds, shuffle=True, random_state=seed)
                     .split(np.zeros(len(y)), y))
        for cond in conds:
            defect, level, pipe, variant = cond
            names = models_for(cond, cfg, use_automl)
            todo = {(k, n) for k in range(len(folds)) for n in names
                    if (seed, k, defect, round(level, 2), pipe, variant, n) not in done}
            if not todo:
                continue
            X = None
            if defect == "sample_size":
                X = build_features(task.obs_clean, task.customers, task.cutoff)
            elif pipe != "repaired_ind":
                lines = make_condition(task, cfg, defect, level, pipe, rng_for(seed, defect, level), variant)
                X = build_features(lines, task.customers, task.cutoff)
            for k, (tr, te) in enumerate(folds):
                if not any(kk == k for kk, _ in todo):
                    continue
                Xk = X
                if pipe == "repaired_ind":      # repair statistics from this fold's training customers only
                    lines = make_condition(task, cfg, defect, level, pipe, rng_for(seed, defect, level),
                                           variant, fit_customers=set(task.customers[tr]))
                    Xk = build_features(lines, task.customers, task.cutoff)
                if defect == "sample_size":       # D5: subsample the training fold only
                    keep = 1 - level
                    sub = np.random.default_rng([seed, k, int(round(keep * 100))])
                    tr = np.sort(sub.choice(tr, size=int(round(keep * len(tr))), replace=False))
                models = make_models(seed, cfg)
                if AUTOML in names:
                    models[AUTOML] = FLAMLClassifier(cfg.automl_seconds, seed)
                if GB_SCALED in names:
                    models[GB_SCALED] = make_scaled_gb(len(tr), seed, cfg)
                for name, model in models.items():
                    if (k, name) not in todo:
                        continue
                    m = evaluate(model, Xk.iloc[tr], y[tr], Xk.iloc[te], y[te], cfg.top_share)
                    results.append({"run_id": rid, "seed": seed, "fold": k, "defect": defect, "level": level,
                                    "pipeline": pipe, "variant": variant, "model": name,
                                    "n_train": len(tr), **m})
            pd.DataFrame(results).to_csv(raw_file, index=False)
            print(f"seed {seed} | {defect:17s} {level:5} {pipe:12s} {variant:16s} | "
                  f"{(time.time() - t0) / 60:6.1f} min")

    res = pd.DataFrame(results)
    res["level"] = res["level"].round(2)
    res["variant"] = res["variant"].fillna("").astype(str)
    return res


def dummy_signature_ok(res: pd.DataFrame) -> list:
    """The prior baseline ignores the features: within a seed and fold its metrics must be identical in
    every condition except D5 (which changes the training set). Returns a list of problems."""
    d = res[(res["model"] == DUMMY) & (res["defect"] != "sample_size")]
    sig = d[["brier", "prec_top20"]].round(9).astype(str).agg("/".join, axis=1)
    mixed = sig.groupby([d["seed"], d["fold"]]).nunique()
    if (mixed > 1).any():
        return ["baseline metrics differ between conditions in seed/fold "
                + ", ".join(map(str, mixed[mixed > 1].index.tolist()))
                + " (rows were computed on different cross-validation splits)"]
    return []
