"""Statistical analysis of the cross-validation design.

Inference uses the Nadeau-Bengio corrected resampled t-test (Nadeau and Bengio 2003; Bouckaert and
Frank 2004): with J = seeds x folds paired differences, the variance of the mean difference is
s^2 * (1/J + n_test/n_train), which accounts for the overlap of training sets between folds.
Wilcoxon signed-rank p-values are kept as a secondary check. Three contrasts are pre-specified as
primary (D1 at 0.4: drop and repair gain; D6: drop); everything else is reported as an estimate
with a confidence interval, Holm-adjusted within its own family.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold

from .config import Config
from .data import Task
from .defects import ABLATION, DEFECTS, make_condition
from .features import build_features
from .models import AUTOML, DUMMY, FIXED_MODELS, GB_SCALED, RECENCY, make_models

REAL_MODELS = FIXED_MODELS + [AUTOML]
PAIR_KEY = ["seed", "fold", "model"]
COND = ["defect", "level", "pipeline", "variant"]


# ---------------------------------------------------------------- statistics helpers
def wilcoxon_r(a, b):
    """Wilcoxon signed-rank p-value and matched-pairs rank-biserial correlation for a - b."""
    d = np.asarray(a) - np.asarray(b)
    d = d[d != 0]
    if len(d) < 2:
        return 1.0, 0.0
    p = stats.wilcoxon(d).pvalue
    ranks = stats.rankdata(np.abs(d))
    return p, (ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum()


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (NaN entries are left out and stay NaN)."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.where(np.isfinite(p))[0]
    running = 0.0
    for rank, i in enumerate(ok[np.argsort(p[ok])]):
        running = max(running, (len(ok) - rank) * p[i])
        out[i] = min(1.0, running)
    return out


def corrected_t(d, n_folds: int, ratio: float = None) -> dict:
    """Nadeau-Bengio corrected resampled t-test for paired differences d (one per seed x fold).

    `ratio` is n_test / n_train; by default 1 / (n_folds - 1). Since version 2.1 the sample-size
    condition (D5) passes its actual, smaller training size, which widens its intervals."""
    d = np.asarray(d, dtype=float)
    J = len(d)
    mean = d.mean()
    ratio = 1 / (n_folds - 1) if ratio is None else ratio
    var = d.var(ddof=1) * (1 / J + ratio) if J > 1 else np.nan
    se = np.sqrt(var)
    df = J - 1
    if not np.isfinite(se) or se == 0:
        return {"mean": mean, "se": se, "t": np.nan, "p": np.nan if se != 0 else (1.0 if mean == 0 else 0.0),
                "ci95_lo": mean, "ci95_hi": mean, "ci90_lo": mean, "ci90_hi": mean}
    t = mean / se
    q95, q90 = stats.t.ppf(0.975, df), stats.t.ppf(0.95, df)
    return {"mean": mean, "se": se, "t": t, "p": 2 * stats.t.sf(abs(t), df),
            "ci95_lo": mean - q95 * se, "ci95_hi": mean + q95 * se,
            "ci90_lo": mean - q90 * se, "ci90_hi": mean + q90 * se}


def ratio_ci(num, den, n_folds: int, level: float = 0.95):
    """Ratio of mean paired differences (e.g. recovery = gain / drop) with a delta-method interval
    using the corrected variance factor."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    J = len(num)
    mn, md = num.mean(), den.mean()
    if J < 2 or md == 0:
        return np.nan, np.nan, np.nan
    f = 1 / J + 1 / (n_folds - 1)
    c = np.cov(num, den, ddof=1)
    R = mn / md
    var = f * (c[0, 0] - 2 * R * c[0, 1] + R ** 2 * c[1, 1]) / md ** 2
    q = stats.t.ppf(0.5 + level / 2, J - 1)
    return R, R - q * np.sqrt(var), R + q * np.sqrt(var)


def equivalence(lo90, hi90, margin):
    """Two one-sided tests at 5% via the 90% interval of (clean - repaired)."""
    if lo90 > -margin and hi90 < margin:
        return "equivalent"
    if lo90 > 0:
        return "gap remains"
    return "inconclusive"


def cond_series(res, defect, level, pipeline, variant="", metric="roc_auc"):
    g = res[(res.defect == defect) & (res.level == round(level, 2)) & (res.pipeline == pipeline)
            & (res.variant == variant)]
    return g.set_index(PAIR_KEY)[metric]


# ---------------------------------------------------------------- result checks
def validate_results(res: pd.DataFrame, cfg: Config, use_automl: bool = True) -> None:
    """Stop if the results are incomplete, duplicated or mixed from different runs."""
    from .experiment import KEYCOLS, dummy_signature_ok, n_expected
    problems = []
    if "run_id" in res and res["run_id"].nunique() > 1:
        problems.append(f"rows from {res['run_id'].nunique()} different runs")
    if res.duplicated(KEYCOLS).any():
        problems.append(f"{int(res.duplicated(KEYCOLS).sum())} duplicated evaluations")
    if res["roc_auc"].isna().any():
        problems.append(f"{int(res['roc_auc'].isna().sum())} evaluations without ROC-AUC")
    expected = n_expected(cfg, use_automl)
    if len(res) != expected:
        problems.append(f"{len(res):,} evaluations instead of {expected:,}")
    problems += dummy_signature_ok(res)
    if problems:
        raise ValueError("Results failed validation: " + "; ".join(problems))


# ---------------------------------------------------------------- result tables
def summary_table(res: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD of ROC-AUC per condition and model, and the difference to clean data."""
    s = res.groupby(COND + ["model"])["roc_auc"].agg(["mean", "std"]).reset_index()
    clean_mean = s[s.defect == "clean"].set_index("model")["mean"]
    s["delta_vs_clean"] = s["mean"] - s["model"].map(clean_mean)
    return s


def pretty_summary(summary: pd.DataFrame) -> pd.DataFrame:
    from .models import MODEL_NAMES
    s = summary.assign(AUC=summary["mean"].map("{:.3f}".format) + " ± " + summary["std"].map("{:.3f}".format))
    cols = MODEL_NAMES + [GB_SCALED]
    return s.pivot_table(index=COND, columns="model", values="AUC", aggfunc="first").reindex(
        columns=[c for c in cols if c in s.model.unique()])


def d5_ratio(res: pd.DataFrame, g: pd.DataFrame, n_folds: int):
    """n_test / n_train for a sample-size (D5) condition: test fold size over the subsampled training size."""
    if g["defect"].iloc[0] != "sample_size" or "n_train" not in g:
        return None
    full = res.loc[res.defect == "clean", "n_train"].mean()
    return (full / (n_folds - 1)) / g["n_train"].mean()


def _contrast_row(a, b, n_folds, ratio=None):
    """a - b, paired by (seed, fold, model)."""
    b = b.loc[a.index]
    ct = corrected_t(a.values - b.values, n_folds, ratio)
    pw, rw = wilcoxon_r(a.values, b.values)
    return ct, pw, rw


def defect_tests(res: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Drop (clean - raw), repair gain (repaired - raw) and remaining gap (clean - repaired) for every
    repairable defect, level and model, with corrected 95% CIs and p-values, the 90% CI and the
    equivalence verdict for the gap, and the recovery ratio gain/drop with its CI."""
    k, margin = cfg.n_folds, cfg.equivalence_margin
    rows = []
    sel = res[res.defect.isin(DEFECTS + ABLATION + ["combined", "combined_nofrag"])
              & res.pipeline.isin(["raw", "repaired"]) & (res.variant == "")
              & res.model.isin(REAL_MODELS + [RECENCY])]
    for (defect, level, model), _ in sel.groupby(["defect", "level", "model"]):
        raw = cond_series(res, defect, level, "raw").xs(model, level="model", drop_level=False)
        rep = cond_series(res, defect, level, "repaired").loc[raw.index]
        c = cond_series(res, "clean", 0, "clean").loc[raw.index]
        drop, p_drop_w, r_drop = _contrast_row(c, raw, k)
        gain, p_gain_w, r_gain = _contrast_row(rep, raw, k)
        gap, p_gap_w, _ = _contrast_row(c, rep, k)
        R, R_lo, R_hi = ratio_ci((rep - raw).values, (c - raw).values, k)
        row = {"defect": defect, "level": level, "model": model, "n_pairs": len(raw),
               "AUC_clean": c.mean(), "AUC_raw": raw.mean(), "AUC_repaired": rep.mean()}
        for name, ct, pw in [("drop", drop, p_drop_w), ("gain", gain, p_gain_w), ("gap", gap, p_gap_w)]:
            row.update({name: ct["mean"], f"{name}_ci95_lo": ct["ci95_lo"], f"{name}_ci95_hi": ct["ci95_hi"],
                        f"p_{name}": ct["p"], f"p_{name}_wilcoxon": pw})
        row.update({"gap_ci90_lo": gap["ci90_lo"], "gap_ci90_hi": gap["ci90_hi"],
                    "gap_verdict": equivalence(gap["ci90_lo"], gap["ci90_hi"], margin),
                    "drop_%_of_skill": 100 * drop["mean"] / (c.mean() - 0.5), "r_drop": r_drop, "r_gain": r_gain,
                    "recovery": R if drop["ci95_lo"] > 0 else np.nan,
                    "recovery_ci95_lo": R_lo if drop["ci95_lo"] > 0 else np.nan,
                    "recovery_ci95_hi": R_hi if drop["ci95_lo"] > 0 else np.nan})
        rows.append(row)
    t = pd.DataFrame(rows)
    primary = (((t.defect == "fragmentation") & (t.level == cfg.automl_level))
               | ((t.defect == "combined") & (t.level == cfg.combined_level))) & t.model.isin(REAL_MODELS)
    t["family"] = np.where(primary, "primary", "secondary")
    # Holm within each family: primary = D1 drop + D1 gain + D6 drop (x 4 models); secondary = all other tests
    for name in ["drop", "gain", "gap"]:
        t[f"p_{name}_holm"] = np.nan
    prim = [(i, "drop") for i in t.index[primary & (t.defect == "fragmentation")]] + \
           [(i, "gain") for i in t.index[primary & (t.defect == "fragmentation")]] + \
           [(i, "drop") for i in t.index[primary & (t.defect == "combined")]]
    sec = [(i, n) for i in t.index for n in ["drop", "gain", "gap"] if (i, n) not in set(prim)
           and t.at[i, "model"] in REAL_MODELS]
    for fam in (prim, sec):
        adj = holm([t.at[i, f"p_{n}"] for i, n in fam])
        for (i, n), a in zip(fam, adj):
            t.at[i, f"p_{n}_holm"] = a
    return t


def primary_contrasts(tests: pd.DataFrame) -> pd.DataFrame:
    """The pre-specified primary family (12 tests), in long format."""
    p = tests[tests.family == "primary"]
    rows = []
    for _, r in p.iterrows():
        names = ["drop", "gain"] if r.defect == "fragmentation" else ["drop"]
        for n in names:
            rows.append({"contrast": f"{'D1' if r.defect == 'fragmentation' else 'D6'} {r.level:g} {n}",
                         "model": r.model, "estimate": r[n], "ci95_lo": r[f"{n}_ci95_lo"],
                         "ci95_hi": r[f"{n}_ci95_hi"], "p": r[f"p_{n}"], "p_holm": r[f"p_{n}_holm"]})
    out = pd.DataFrame(rows)
    order = {c: i for i, c in enumerate(sorted(out.contrast.unique(), key=lambda c: (c[:2], " gain" in c)))}
    return out.assign(_o=out.contrast.map(order), _m=out.model.map(REAL_MODELS.index)).sort_values(
        ["_o", "_m"]).drop(columns=["_o", "_m"]).reset_index(drop=True)


def reference_tests(res: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """D5, D7 and the repairs applied to clean data: clean - condition, a separate Holm family.
    The scaled gradient boosting is compared with its own clean result."""
    rows = []
    sel = res[res.defect.isin(["sample_size", "stale", "repair_on_clean"])
              & res.model.isin(REAL_MODELS + [RECENCY, GB_SCALED])]
    clean = cond_series(res, "clean", 0, "clean")
    for (defect, level, pipe, model), g in sel.groupby(["defect", "level", "pipeline", "model"]):
        a = g.set_index(PAIR_KEY)["roc_auc"]
        c = clean.loc[a.index]
        ct, pw, r = _contrast_row(c, a, cfg.n_folds, d5_ratio(res, g, cfg.n_folds))
        rows.append({"defect": defect, "level": level, "model": model, "AUC_clean": c.mean(), "AUC_cond": a.mean(),
                     "drop": ct["mean"], "ci95_lo": ct["ci95_lo"], "ci95_hi": ct["ci95_hi"],
                     "ci90_lo": ct["ci90_lo"], "ci90_hi": ct["ci90_hi"],
                     "verdict": equivalence(ct["ci90_lo"], ct["ci90_hi"], cfg.equivalence_margin),
                     "drop_%_of_skill": 100 * ct["mean"] / (c.mean() - 0.5), "p": ct["p"], "p_wilcoxon": pw, "r": r,
                     "n_train_mean": g["n_train"].mean() if "n_train" in g else np.nan})
    t = pd.DataFrame(rows)
    fam = t.model.isin(REAL_MODELS) & t.defect.isin(["sample_size", "stale"])
    t["p_holm"] = np.nan
    t.loc[fam, "p_holm"] = holm(t.loc[fam, "p"])
    return t


def sensitivity_table(res: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """D1 sensitivity grid: AUC and repair gain for every channel split and unmappable share.
    The gain is measured against the raw result of the same split (raw handling does not depend on
    the unmappable share); the default parameters are the main D1 condition."""
    from .defects import parse_variant, variant_name
    lv, base = cfg.sensitivity_level, variant_name(cfg.frag_split, cfg.frag_unmappable)
    clean = cond_series(res, "clean", 0, "clean")

    def get(pipe, v):
        if v == base:
            return cond_series(res, "fragmentation", lv, pipe)
        return cond_series(res, "frag_sens", lv, pipe, v)

    rows = []
    for split in cfg.sens_splits:
        raw = get("raw", variant_name(split, cfg.frag_unmappable))
        raw = raw[raw.index.get_level_values("model").isin(REAL_MODELS)]
        for u in cfg.sens_unmappable:
            rep = get("repaired", variant_name(split, u))
            for model in raw.index.get_level_values("model").unique():
                a = raw.xs(model, level="model", drop_level=False)
                if not len(rep) or model not in rep.index.get_level_values("model"):
                    continue
                b = rep.loc[a.index]
                c = clean.loc[a.index]
                g = corrected_t((b - a).values, cfg.n_folds)
                gap = corrected_t((c - b).values, cfg.n_folds)
                rows.append({"split": "/".join(f"{int(round(x * 100))}" for x in split), "unmappable": u,
                             "model": model, "AUC_raw": a.mean(), "AUC_repaired": b.mean(),
                             "drop": (c - a).mean(), "gain": g["mean"], "gain_ci95_lo": g["ci95_lo"],
                             "gain_ci95_hi": g["ci95_hi"], "gap": gap["mean"], "gap_ci95_lo": gap["ci95_lo"],
                             "gap_ci95_hi": gap["ci95_hi"], "is_default": variant_name(split, u) == base})
    return pd.DataFrame(rows)


def inductive_table(res: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Repair statistics learned from all customers (transductive) vs from the training fold only
    (inductive): the difference in ROC-AUC, with an equivalence verdict."""
    rows = []
    for (defect, level), g in res[res.pipeline == "repaired_ind"].groupby(["defect", "level"]):
        ind = g.set_index(PAIR_KEY)["roc_auc"]
        tr = cond_series(res, defect, level, "repaired")
        for model in ind.index.get_level_values("model").unique():
            a = ind.xs(model, level="model", drop_level=False)
            ct = corrected_t((tr.loc[a.index] - a).values, cfg.n_folds)
            rows.append({"defect": defect, "level": level, "model": model, "AUC_transductive": tr.loc[a.index].mean(),
                         "AUC_inductive": a.mean(), "difference": ct["mean"], "ci95_lo": ct["ci95_lo"],
                         "ci95_hi": ct["ci95_hi"], "ci90_lo": ct["ci90_lo"], "ci90_hi": ct["ci90_hi"], "p": ct["p"],
                         "verdict": equivalence(ct["ci90_lo"], ct["ci90_hi"], cfg.equivalence_margin)})
    return pd.DataFrame(rows)


def model_contrasts(res: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Model differences within a condition: each model vs the recency-only baseline, and AutoML vs
    each fixed model (the AutoML advantage), with corrected CIs."""
    from .experiment import automl_conditions
    rows = []
    for cond in sorted(automl_conditions(cfg)):
        d, l, p, v = cond
        s = cond_series(res, d, l, p, v)
        wide = s.unstack("model")
        pairs = [(m, RECENCY) for m in REAL_MODELS] + [(AUTOML, m) for m in FIXED_MODELS]
        for a, b in pairs:
            if a not in wide or b not in wide:
                continue
            ct = corrected_t((wide[a] - wide[b]).values, cfg.n_folds)
            rows.append({"defect": d, "level": l, "pipeline": p, "model": a, "versus": b,
                         "difference": ct["mean"], "ci95_lo": ct["ci95_lo"], "ci95_hi": ct["ci95_hi"], "p": ct["p"]})
    return pd.DataFrame(rows)


def repair_vs_automl(tests: pd.DataFrame, contrasts: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Key-repair gain at D1 0.4 divided by AutoML's clean-data advantage over each fixed model."""
    gain = tests[(tests.defect == "fragmentation") & (tests.level == cfg.automl_level)].set_index("model")["gain"]
    adv = contrasts[(contrasts.defect == "clean") & (contrasts.versus.isin(FIXED_MODELS))].set_index("versus")
    rows = []
    for m in FIXED_MODELS:
        if m in adv.index and AUTOML in gain.index:
            rows.append({"fixed_model": m, "automl_advantage_clean": adv.at[m, "difference"],
                         "advantage_ci95_lo": adv.at[m, "ci95_lo"], "advantage_ci95_hi": adv.at[m, "ci95_hi"],
                         "key_repair_gain_automl": gain[AUTOML], "key_repair_gain_fixed": gain.get(m, np.nan),
                         "gain_over_advantage": gain[AUTOML] / adv.at[m, "difference"]})
    return pd.DataFrame(rows)


def friedman_ranks(res: pd.DataFrame) -> pd.DataFrame:
    """Friedman test and average ranks of the models within each condition."""
    rows = []
    sel = res[res.model.isin(REAL_MODELS) & (res.variant == "") & (res.pipeline != "repaired_ind")]
    for (defect, level, pipe), g in sel.groupby(["defect", "level", "pipeline"]):
        w = g.pivot_table(index=["seed", "fold"], columns="model", values="roc_auc")
        cols = [c for c in REAL_MODELS if c in w.columns]
        w = w[cols].dropna()
        if len(cols) < 3:
            continue
        ranks = w.rank(axis=1, ascending=False)
        p = stats.friedmanchisquare(*[w[c] for c in cols]).pvalue if len(w) > 2 else np.nan
        rows.append({"defect": defect, "level": level, "pipeline": pipe, "n_models": len(cols), "friedman_p": p,
                     **{f"rank_{c}": ranks[c].mean() for c in cols}})
    return pd.DataFrame(rows)


def nemenyi_cd(k: int, n: int) -> float:
    """Nemenyi critical difference at alpha = 0.05 (Demsar 2006)."""
    q = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728}[k]
    return q * np.sqrt(k * (k + 1) / (6 * n))


def variance_decomposition(sub: pd.DataFrame) -> pd.DataFrame:
    """Two-way decomposition of ROC-AUC (data condition x model) after removing the fold effect.

    Each seed x fold is a block; its mean is subtracted first. Reports each factor's share of the
    within-fold variance and partial eta squared = SS_factor / (SS_factor + SS_residual).
    """
    sub = sub.copy()
    sub["condition"] = sub["defect"] + "_" + sub["level"].astype(str) + "_" + sub["pipeline"]
    sub["block"] = sub["seed"].astype(str) + "_" + sub["fold"].astype(str)
    grand = sub["roc_auc"].mean()
    yw = sub["roc_auc"] - sub.groupby("block")["roc_auc"].transform("mean") + grand
    cond_m = yw.groupby(sub["condition"]).transform("mean")
    model_m = yw.groupby(sub["model"]).transform("mean")
    cell = yw.groupby([sub["condition"], sub["model"]]).transform("mean")
    ss = {"Data condition": ((cond_m - grand) ** 2).sum(), "Model choice": ((model_m - grand) ** 2).sum(),
          "Interaction": ((cell - cond_m - model_m + grand) ** 2).sum(), "Residual": ((yw - cell) ** 2).sum()}
    total = sum(ss.values())
    return pd.DataFrame({
        "share_of_within_fold_variance_%": {k: 100 * v / total for k, v in ss.items()},
        "partial_eta2": {k: (v / (v + ss["Residual"]) if k != "Residual" else np.nan) for k, v in ss.items()},
        "n_conditions": sub["condition"].nunique(), "n_models": sub["model"].nunique()})


def decompositions(res: pd.DataFrame, automl_conds: set) -> pd.DataFrame:
    """Four versions, so that the data-vs-model comparison can be checked for its dependence on the
    condition set and the model set:
      fixed_all        3 fixed models, clean + D1-D4 (all levels, raw and repaired)  [version 1]
      fixed_noD1       as fixed_all without D1
      fixed_automlset  3 fixed models on the AutoML condition set
      with_automl      4 models on the AutoML condition set                          [version 1]
    """
    base = res[(res.variant == "") & res.pipeline.isin(["clean", "raw", "repaired"])]
    main = base[base.defect.isin(["clean"] + DEFECTS)]
    conds = {c for c in automl_conds if c[0] != "sample_size"}
    mask = np.array([(d, l, p, v) in conds for d, l, p, v in zip(base.defect, base.level, base.pipeline,
                                                                  base.variant)])
    return pd.concat({
        "fixed_all": variance_decomposition(main[main.model.isin(FIXED_MODELS)]),
        "fixed_noD1": variance_decomposition(main[main.model.isin(FIXED_MODELS) & (main.defect != "fragmentation")]),
        "fixed_automlset": variance_decomposition(base[mask & base.model.isin(FIXED_MODELS)]),
        "with_automl": variance_decomposition(base[mask & base.model.isin(REAL_MODELS)]),
    })


def focus_conditions(cfg: Config) -> list:
    lv = cfg.automl_level
    return [("clean", 0.0, "clean"), ("fragmentation", lv, "raw"), ("fragmentation", lv, "repaired"),
            ("missing_struct", lv, "raw"), ("missing_struct", lv, "repaired"),
            ("duplicates_struct", lv, "raw"), ("duplicates_struct", lv, "repaired"),
            ("format_drift", lv, "raw"), ("format_drift", lv, "repaired"),
            ("combined", cfg.combined_level, "raw"), ("combined", cfg.combined_level, "repaired"),
            ("sample_size", 0.9, "raw"), ("stale", float(max(cfg.stale_days)), "raw")]


def business_table(res: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Precision among the top 20% by predicted risk (real inactive customers per 100 contacted),
    the base rate (what random contact achieves), lift, and the change vs clean with a corrected CI."""
    rows = []
    clean = cond_series(res, "clean", 0, "clean", metric="prec_top20")
    for d, l, p in focus_conditions(cfg):
        s = cond_series(res, d, l, p, metric="prec_top20")
        base = cond_series(res, d, l, p, metric="base_rate") if "base_rate" in res else None
        for m in REAL_MODELS + [RECENCY]:
            if m not in s.index.get_level_values("model"):
                continue
            a = s.xs(m, level="model", drop_level=False)
            g = res[(res.defect == d) & (res.level == round(l, 2)) & (res.pipeline == p) & (res.model == m)]
            ct = corrected_t((a - clean.loc[a.index]).values * 100, cfg.n_folds, d5_ratio(res, g, cfg.n_folds))
            br = base.loc[a.index].mean() * 100 if base is not None else np.nan
            rows.append({"condition": f"{d} {l:g} {p}", "model": m, "precision_top20_%": a.mean() * 100,
                         "base_rate_%": br, "lift": a.mean() * 100 / br if br else np.nan,
                         "change_vs_clean_pp": ct["mean"], "ci95_lo": ct["ci95_lo"], "ci95_hi": ct["ci95_hi"]})
    return pd.DataFrame(rows)


def calibration_table(res: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Brier score per focus condition and model, and its change vs clean (positive = worse)."""
    rows = []
    clean = cond_series(res, "clean", 0, "clean", metric="brier")
    for d, l, p in focus_conditions(cfg):
        s = cond_series(res, d, l, p, metric="brier")
        for m in [DUMMY, RECENCY] + REAL_MODELS:
            if m not in s.index.get_level_values("model"):
                continue
            a = s.xs(m, level="model", drop_level=False)
            g = res[(res.defect == d) & (res.level == round(l, 2)) & (res.pipeline == p) & (res.model == m)]
            ct = corrected_t((a - clean.loc[a.index]).values, cfg.n_folds, d5_ratio(res, g, cfg.n_folds))
            rows.append({"condition": f"{d} {l:g} {p}", "model": m, "brier": a.mean(),
                         "change_vs_clean": ct["mean"], "ci95_lo": ct["ci95_lo"], "ci95_hi": ct["ci95_hi"]})
    return pd.DataFrame(rows)


def automl_picks(res: pd.DataFrame) -> pd.Series:
    """How often AutoML selected each model type, per condition."""
    if "automl_best" not in res.columns:
        return pd.Series(dtype=object)
    return (res[res.model == AUTOML].groupby(["defect", "pipeline"])["automl_best"]
            .agg(lambda s: s.value_counts().to_dict()))


def permutation_importances(task: Task, cfg: Config, seed: int = 0) -> pd.DataFrame:
    """Permutation importance (drop in ROC-AUC) of the gradient boosting model, averaged over folds,
    on clean data and on the combined raw scenario."""
    y = task.y

    def imp(X):
        vals = []
        for tr, te in StratifiedKFold(n_splits=cfg.n_folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y):
            model = make_models(seed, cfg)["Gradient Boosting"].fit(X.iloc[tr], y[tr])
            pi = permutation_importance(model, X.iloc[te], y[te], scoring="roc_auc", n_repeats=10, random_state=seed)
            vals.append(pi.importances_mean)
        return pd.Series(np.mean(vals, axis=0), index=X.columns)

    X_clean = build_features(task.obs_clean, task.customers, task.cutoff)
    messy = make_condition(task, cfg, "combined", cfg.combined_level, "raw", np.random.default_rng(0))
    X_messy = build_features(messy, task.customers, task.cutoff)
    return pd.DataFrame({"Clean": imp(X_clean), "Combined defects (raw)": imp(X_messy)}).sort_values("Clean")
