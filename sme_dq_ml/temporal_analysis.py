"""Analysis of the temporal design: customer-level paired bootstrap on the test snapshot.

For a contrast A - B (e.g. clean - raw), the statistic is the difference of ROC-AUC averaged over
the defect realizations. Customers are resampled with replacement (the same resample for A and B,
so the comparison is paired); B = cfg.n_bootstrap. The interval is the percentile interval; the
p-value is two-sided, from the bootstrap standard error (normal approximation). The primary family (Holm) is the same three contrasts as
in the cross-validation design, for the four models, at the primary horizon on all customers.
"""
import numpy as np
import pandas as pd
from scipy import stats

from .analysis import equivalence, holm
from .config import Config
from .models import AUTOML, FIXED_MODELS, RECENCY

REAL_MODELS = FIXED_MODELS + [AUTOML]


def weighted_auc(score: np.ndarray, y: np.ndarray, W: np.ndarray) -> np.ndarray:
    """ROC-AUC of one score vector under each row of the weight matrix W (B x n), ties counted 1/2."""
    order = np.argsort(score, kind="stable")
    s, yy, Ws = score[order], y[order], W[:, order]
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]            # groups of tied scores
    pos = np.add.reduceat(Ws * yy, starts, axis=1)
    neg = np.add.reduceat(Ws * (1 - yy), starts, axis=1)
    below = np.cumsum(neg, axis=1) - neg
    return (pos * (below + 0.5 * neg)).sum(1) / (pos.sum(1) * neg.sum(1))


def bootstrap_weights(n: int, B: int, seed: int) -> np.ndarray:
    """Row 0 = the original sample (all weights 1); rows 1..B = customer resamples."""
    rng = np.random.default_rng(seed)
    W = rng.multinomial(n, np.full(n, 1 / n), size=B).astype(np.float32)
    return np.vstack([np.ones((1, n), np.float32), W])


class Bootstrap:
    def __init__(self, meta: dict, preds: dict, cfg: Config, seed: int = 2024):
        self.meta, self.preds, self.cfg = meta, preds, cfg
        self.active = meta["active"].astype(bool)
        n_all, n_act = len(self.active), int(self.active.sum())
        self.W = {"all": bootstrap_weights(n_all, cfg.n_bootstrap, seed),
                  "active": bootstrap_weights(n_act, cfg.n_bootstrap, seed + 1)}
        self._cache = {}

    def auc(self, cond: tuple, h: int, model: str, budget: int, cohort: str):
        """Bootstrap distribution (row 0 = point estimate) of the realization-averaged ROC-AUC."""
        key = (cond, h, model, budget, cohort)
        if key not in self._cache:
            d, l, p, v = cond
            y = self.meta[f"y_h{h}"]
            m = self.active if cohort == "active" else np.ones(len(y), bool)
            vals = [weighted_auc(self.preds[k][m], y[m], self.W[cohort])
                    for k in self.preds if k[1:] == (d, round(l, 2), p, v, h, model, budget)]
            self._cache[key] = np.mean(vals, axis=0) if vals else None
            self._cache[key + ("n",)] = len(vals)
        return self._cache[key]

    def contrast(self, a: tuple, b: tuple, h: int, model: str, budget: int, cohort: str):
        A, Bv = self.auc(a, h, model, budget, cohort), self.auc(b, h, model, budget, cohort)
        if A is None or Bv is None:
            return None
        d = A - Bv
        boot = d[1:]
        # p-value from the bootstrap standard error (normal approximation). The percentile p-value
        # (kept as p_percentile) cannot go below 1/B, which would cap Holm-adjusted values in a large family.
        se = boot.std(ddof=1)
        p = 2 * stats.norm.sf(abs(d[0]) / se) if se > 0 else (1.0 if d[0] == 0 else 0.0)
        p_pct = max(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())), 1 / len(boot))
        return {"estimate": d[0], "se": se, "ci95_lo": np.quantile(boot, 0.025), "ci95_hi": np.quantile(boot, 0.975),
                "ci90_lo": np.quantile(boot, 0.05), "ci90_hi": np.quantile(boot, 0.95),
                "p": p, "p_percentile": p_pct, "A": A[0], "B": Bv[0],
                "n_realizations": self._cache[(a, h, model, budget, cohort, "n")]}


def temporal_summary(tres: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD over realizations of every metric, per condition, model, budget, horizon and cohort."""
    keys = ["horizon", "cohort", "defect", "level", "pipeline", "variant", "model", "budget_s"]
    metrics = ["roc_auc", "pr_auc", "brier", "prec_top20", "lift_top20", "base_rate"]
    g = tres.groupby(keys)
    out = g[metrics].mean().add_suffix("_mean").join(g["roc_auc"].std().rename("roc_auc_sd")).join(
        g.size().rename("n_realizations"))
    return out.reset_index()


def temporal_tests(tres: pd.DataFrame, bs: Bootstrap, cfg: Config) -> pd.DataFrame:
    """Drop, gain and gap for every repairable condition, D5/D7 drops, and the D1 share of the D6 drop
    (combined vs combined without D1), for every horizon, cohort and model."""
    from .temporal import temporal_conditions
    clean = ("clean", 0.0, "clean", "")
    h0 = cfg.temporal_horizons[0]
    conds = temporal_conditions(cfg)
    rows = []
    for h in cfg.temporal_horizons:
        for cohort in ("all", "active"):
            models = [(m, 0) for m in FIXED_MODELS + [RECENCY]]
            if h == h0:
                models.append((AUTOML, cfg.automl_seconds))
            for model, budget in models:
                for d, l, p, v in conds:
                    if p == "raw" and (d, l, "repaired", v) in conds:
                        raw, rep = (d, l, "raw", v), (d, l, "repaired", v)
                        for name, a, b in [("drop", clean, raw), ("gain", rep, raw), ("gap", clean, rep)]:
                            c = bs.contrast(a, b, h, model, budget, cohort)
                            if c is not None:
                                rows.append({"horizon": h, "cohort": cohort, "model": model, "defect": d,
                                             "level": l, "contrast": name, **c})
                    elif d in ("sample_size", "stale"):
                        c = bs.contrast(clean, (d, l, p, v), h, model, budget, cohort)
                        if c is not None:
                            rows.append({"horizon": h, "cohort": cohort, "model": model, "defect": d, "level": l,
                                         "contrast": "drop", **c})
                c = bs.contrast(("combined_nofrag", cfg.combined_level, "raw", ""),
                                ("combined", cfg.combined_level, "raw", ""), h, model, budget, cohort)
                if c is not None:
                    rows.append({"horizon": h, "cohort": cohort, "model": model, "defect": "combined",
                                 "level": cfg.combined_level, "contrast": "D1 part of D6 drop", **c})
    t = pd.DataFrame(rows)
    t["verdict"] = [equivalence(lo, hi, cfg.equivalence_margin) if c == "gap" else ""
                    for lo, hi, c in zip(t.ci90_lo, t.ci90_hi, t.contrast)]
    lv = cfg.automl_level
    primary = ((t.horizon == h0) & (t.cohort == "all") & t.model.isin(REAL_MODELS) & (
        ((t.defect == "fragmentation") & (t.level == lv) & t.contrast.isin(["drop", "gain"]))
        | ((t.defect == "combined") & (t.level == cfg.combined_level) & (t.contrast == "drop"))))
    t["family"] = np.where(primary, "primary", "secondary")
    t["p_holm"] = np.nan
    t.loc[primary, "p_holm"] = holm(t.loc[primary, "p"])
    sec = ~primary & (t.horizon == h0) & (t.cohort == "all") & t.model.isin(REAL_MODELS)
    t.loc[sec, "p_holm"] = holm(t.loc[sec, "p"])
    return t


def automl_budget_table(tres: pd.DataFrame, bs: Bootstrap, cfg: Config) -> pd.DataFrame:
    """AutoML with longer search budgets (first `n_realizations_long` realizations): clean AUC, D1 raw
    and repaired AUC, the key-repair gain, and the clean-data advantage over each fixed model."""
    from .temporal import long_budget_conditions
    h = cfg.temporal_horizons[0]
    clean, raw, rep = long_budget_conditions(cfg)
    sel = tres[(tres.model == AUTOML) & (tres.horizon == h) & (tres.cohort == "all")
               & (tres.realization < cfg.n_realizations_long)]
    rows = []
    for b in (cfg.automl_seconds,) + tuple(cfg.automl_long_seconds):
        s = sel[sel.budget_s == b]
        get = lambda c: s[(s.defect == c[0]) & (s.level == round(c[1], 2)) & (s.pipeline == c[2])]["roc_auc"].mean()
        row = {"budget_s": b, "AUC_clean": get(clean), "AUC_D1_raw": get(raw), "AUC_D1_repaired": get(rep)}
        row["key_repair_gain"] = row["AUC_D1_repaired"] - row["AUC_D1_raw"]
        for m in FIXED_MODELS:
            f = tres[(tres.model == m) & (tres.horizon == h) & (tres.cohort == "all") & (tres.defect == "clean")
                     & (tres.realization < cfg.n_realizations_long)]["roc_auc"].mean()
            row[f"advantage_vs_{m}"] = row["AUC_clean"] - f
        picks = s[s.defect == "clean"]["automl_best"].value_counts().to_dict() if "automl_best" in s else {}
        row["picks_clean"] = str(picks)
        rows.append(row)
    return pd.DataFrame(rows)
