"""Figures for the paper (PNG at 300 dpi and PDF)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import Config
from .defects import DEFECTS
from .models import AUTOML, FIXED_MODELS, GB_SCALED, RECENCY

# colour-blind-checked categorical palette, fixed order
PALETTE = {"Logistic Regression": "#2a78d6", "Random Forest": "#eb6834",
           "Gradient Boosting": "#1baf7a", AUTOML: "#6250d6", RECENCY: "#8a8984", GB_SCALED: "#0f6e4c"}
TITLES = {"fragmentation": "D1 Fragmentation", "missing": "D2 Missing values (random)",
          "missing_struct": "D2s Missing values (structured)", "duplicates": "D3 Duplicates (random)",
          "duplicates_struct": "D3s Duplicates (structured)", "format_drift": "D4 Format drift",
          "format_price": "D4 price only", "format_date": "D4 date only",
          "combined": "D6 Combined", "combined_nofrag": "D6 without D1"}
DEFECT_COLORS = {"fragmentation": "#2a78d6", "missing": "#9ec5f0", "missing_struct": "#eb6834",
                 "duplicates": "#f2b48f", "duplicates_struct": "#1baf7a", "format_drift": "#6250d6",
                 "format_price": "#a99ee8", "format_date": "#3d2fa0", "combined": "#0b0b0b",
                 "combined_nofrag": "#8a8984"}


def _main(summary):
    """Rows of the main conditions (no sensitivity variants, no inductive repair)."""
    return summary[(summary["variant"] == "") & summary["pipeline"].isin(["clean", "raw", "repaired"])]

# Journals typeset their own figure captions, so the "Figure N." titles are off by default.
SHOW_TITLES = False

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#52514e", "savefig.dpi": 300})


def _save(fig, fig_dir, name):
    os.makedirs(fig_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(fig_dir, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def fig_distortion(distortion: pd.DataFrame, fig_dir: str):
    fig, ax = plt.subplots(figsize=(10, 0.3 * len(distortion) + 1.6))
    im = ax.imshow(distortion.values, cmap="Blues", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(distortion.shape[1]), distortion.columns, rotation=40, ha="right")
    ax.set_yticks(range(distortion.shape[0]), distortion.index)
    ax.grid(False)
    for i in range(distortion.shape[0]):
        for j in range(distortion.shape[1]):
            v = distortion.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 60 else "#0b0b0b")
    fig.colorbar(im, ax=ax, label="Customers with distorted value (%)")
    if SHOW_TITLES:
        ax.set_title("Figure 2. Feature distortion by defect", loc="left")
    _save(fig, fig_dir, "fig2_feature_distortion")


def fig_degradation(summary: pd.DataFrame, cfg: Config, fig_dir: str):
    summary = _main(summary)
    clean_mean = summary[summary.defect == "clean"].set_index("model")["mean"]
    plt.rcParams.update({"font.size": 13})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4), sharey=True)
    for ax, defect in zip(axes.ravel(), DEFECTS):
        first = defect == DEFECTS[0]
        for model in FIXED_MODELS:
            for pipe, ls, mk in [("raw", "-", "o"), ("repaired", "--", "s")]:
                s = summary[(summary.defect == defect) & (summary.pipeline == pipe) & (summary.model == model)]
                ax.plot([0.0] + list(s["level"]), [clean_mean[model]] + list(s["mean"]), ls, marker=mk, ms=6, lw=2,
                        color=PALETTE[model], label=f"{model} ({pipe})" if first else None)
        if AUTOML in clean_mean:
            ax.plot([0.0], [clean_mean[AUTOML]], "o", ms=9, color=PALETTE[AUTOML], markeredgecolor="white",
                    label=f"{AUTOML} (clean)" if first else None)
        for pipe, mk in [("raw", "D"), ("repaired", "s")]:
            s = summary[(summary.defect == defect) & (summary.pipeline == pipe) & (summary.model == AUTOML)]
            if len(s):
                ax.plot(s["level"], s["mean"], mk, ms=9, color=PALETTE[AUTOML], markeredgecolor="white",
                        label=f"{AUTOML} ({pipe})" if first else None)
        ax.set_title(TITLES[defect]); ax.set_xlabel("Defect severity")
        ax.set_xticks([0.0] + [l for l in cfg.levels if l > 0])
    for ax in axes[:, 0]:
        ax.set_ylabel("ROC-AUC (mean over seeds × folds)")
    if SHOW_TITLES:
        fig.suptitle("Figure 3. Performance degradation and recovery by defect type", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.legend(loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))
    _save(fig, fig_dir, "fig3_degradation_curves")
    plt.rcParams.update({"font.size": 10})


def fig_reference_conditions(summary: pd.DataFrame, cfg: Config, n_customers: int, fig_dir: str):
    summary = _main(summary)
    clean_mean = summary[summary.defect == "clean"].set_index("model")["mean"]
    n_train = lambda fr: [int(f * n_customers * (cfg.n_folds - 1) / cfg.n_folds) for f in fr]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for model in FIXED_MODELS:
        s = summary[(summary.defect == "sample_size") & (summary.model == model)].sort_values("level")
        fr = [1.0] + list(1 - s["level"])
        ax.plot(n_train(fr), [clean_mean[model]] + list(s["mean"]), "-o", ms=6, lw=2, color=PALETTE[model], label=model)
    s = summary[(summary.defect == "sample_size") & (summary.model == AUTOML)]
    if len(s) and AUTOML in clean_mean:
        ax.plot(n_train([1.0] + list(1 - s["level"])), [clean_mean[AUTOML]] + list(s["mean"]), "D", ms=9,
                color=PALETTE[AUTOML], markeredgecolor="white", label=AUTOML)
    ticks = n_train(cfg.train_fractions)
    ax.set_xscale("log"); ax.set_xticks(ticks, [f"{n:,}" for n in ticks]); ax.minorticks_off()
    ax.set_xlabel("Number of training customers (log scale)"); ax.set_ylabel("ROC-AUC")
    ax.set_title("(a) Training sample size (D5)", loc="left")
    for model in FIXED_MODELS + [AUTOML]:
        s = summary[(summary.defect == "stale") & (summary.model == model)].sort_values("level")
        if not len(s) or model not in clean_mean:
            continue
        xs, ys = [0] + list(s["level"]), [clean_mean[model]] + list(s["mean"])
        if model == AUTOML:
            ax2.plot([xs[0], xs[-1]], [ys[0], ys[-1]], "D", ms=9, color=PALETTE[model], markeredgecolor="white")
        else:
            ax2.plot(xs, ys, "-o", ms=6, lw=2, color=PALETTE[model])
    ax2.set_xticks([0] + list(cfg.stale_days)); ax2.set_xlabel("Days missing before the cutoff (refresh lag)")
    ax2.set_title("(b) Stale data (D7)", loc="left")
    if SHOW_TITLES:
        fig.suptitle("Figure 4. Reference conditions without a cleaning repair", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))
    _save(fig, fig_dir, "fig4_sample_size_and_stale")


def fig_combined(summary: pd.DataFrame, cfg: Config, fig_dir: str):
    summary = _main(summary)
    comb = summary[summary.defect.isin(["clean", "combined"]) & summary.model.isin(FIXED_MODELS + [AUTOML])]
    comb = comb.assign(cond=np.where(comb.defect == "clean", "Clean data",
                                     np.where(comb.pipeline == "raw", "Combined defects, raw", "Combined defects, repaired")))
    order = ["Clean data", "Combined defects, raw", "Combined defects, repaired"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, model in enumerate(FIXED_MODELS + [AUTOML]):      # dot plot: the y-axis is zoomed in
        vals = comb[comb.model == model].set_index("cond").reindex(order)
        ax.errorbar(np.arange(3) + (i - 1.5) * 0.16, vals["mean"], yerr=vals["std"], fmt="o", ms=8, capsize=3,
                    lw=1.5, color=PALETTE[model], label=model)
    ax.set_xticks(range(3), order); ax.set_xlim(-0.5, 2.5); ax.set_ylabel("ROC-AUC")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    if SHOW_TITLES:
        ax.set_title(f"Figure 5. Combined defects at severity {cfg.combined_level}", loc="left")
    _save(fig, fig_dir, "fig5_combined_scenario")


def fig_importance(imp: pd.DataFrame, fig_dir: str):
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ys = np.arange(len(imp))
    ax.barh(ys + 0.2, imp["Clean"], height=0.38, color="#2a78d6", label="Clean data")
    raw = imp["Combined defects (raw)"] if "Combined defects (raw)" in imp else imp["Messy SME (raw)"]
    ax.barh(ys - 0.2, raw, height=0.38, color="#eb6834", label="Combined defects, D6 (raw)")
    ax.set_yticks(ys, imp.index); ax.set_xlabel("Permutation importance (drop in ROC-AUC)")
    ax.legend(frameon=False, loc="lower right")
    if SHOW_TITLES:
        ax.set_title("Figure 6. Feature importance, gradient boosting", loc="left")
    _save(fig, fig_dir, "fig6_feature_importance")


def fig_pipeline(cfg: Config, fig_dir: str, n_customers: int = 5224):
    """Figure 1: the experimental pipeline (drawn from the configuration, no results needed)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    lv = ", ".join(f"{l:g}" for l in cfg.levels if l > 0)
    stale = "/".join(str(d) for d in cfg.stale_days)
    frac = "/".join(f"{int(f * 100)}" for f in sorted(cfg.train_fractions)[:-1])
    steps = [
        ("1  Clean data", [f"Online Retail II, {n_customers:,} customers",
                           f"cutoff {cfg.cutoff_date}, {cfg.horizon_days}-day horizon",
                           "inactivity and spend labels from clean data"]),
        ("2  Defect injection", [f"D1–D4 (+ structured D2s, D3s)",
                                 f"severity p = {lv}; D6 combined p = {cfg.combined_level:g}",
                                 f"D5 sample {frac}%, D7 stale {stale} days"]),
        ("3  Optional repair", ["key normalization, imputation,",
                                "(near-)duplicate removal,",
                                "price and date rules"]),
        ("4  Feature engineering", ["12 RFM-based features per customer",
                                    "computed from the observation period",
                                    "(Table 2)"]),
        ("5  Model training", ["logistic regression, random forest,",
                               "LightGBM, FLAML AutoML; prior and recency baselines",
                               f"CV: {len(cfg.seeds)} seeds × {cfg.n_folds}-fold stratified",
                               f"temporal: {len(cfg.train_cutoffs)} training cutoffs, {cfg.n_realizations} realizations"]),
        ("6  Paired evaluation", ["ROC-AUC, average precision, Brier, prec.@20%;",
                                  "spend: Spearman correlation",
                                  "CV: corrected t-test CIs + Holm",
                                  "temporal: customer × realization bootstrap"]),
    ]
    W, H, GX, GY = 3.3, 1.8, 0.55, 0.95            # box size and gaps (inches = data units)
    fig = plt.figure(figsize=(3 * W + 2 * GX + 0.2, 2 * H + GY + 0.55))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-0.1, 3 * W + 2 * GX + 0.1); ax.set_ylim(-0.1, 2 * H + GY + 0.45)
    ax.axis("off")
    ink, line, fill, accent = "#0b0b0b", "#52514e", "#f4f3ef", "#2a78d6"
    pos = {}
    for i, (title, lines) in enumerate(steps):
        r, c = divmod(i, 3)
        x, y = c * (W + GX), (1 - r) * (H + GY)
        pos[i] = (x, y)
        dashed = i == 2
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc="white" if dashed else fill, ec=accent if dashed else line,
                                    lw=1.3, ls=(0, (4, 2.5)) if dashed else "-"))
        ax.text(x + 0.14, y + H - 0.2, title, ha="left", va="top", fontsize=10.5, fontweight="bold", color=ink)
        for k, t in enumerate(lines):
            ax.text(x + 0.14, y + H - 0.58 - 0.29 * k, t, ha="left", va="top", fontsize=8.6, color="#333230")

    def arrow(p, q, **kw):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, lw=1.3,
                                     color=kw.pop("color", line), shrinkA=0, shrinkB=0, **kw))

    for i in (0, 3, 4):                                      # straight arrows within each row
        (x, y), (x2, _) = pos[i], pos[i + 1]
        arrow((x + W, y + H / 2), (x2, y + H / 2))
    (x2b, yrow1), (x3b, _) = pos[1], pos[2]
    arrow((x2b + W, yrow1 + H / 2), (x3b, yrow1 + H / 2), color=accent)          # defective data -> repair
    # the three conditions leave row 1 and meet on one bar above feature engineering
    yb, x4c = yrow1 - GY / 2, pos[3][0] + W / 2
    paths = [(pos[0][0] + W / 2, dict(color=line, ls=(0, (1.5, 1.5))), "clean"),
             (pos[1][0] + W / 2, dict(color=line, ls="-"), "raw"),
             (pos[2][0] + W / 2, dict(color=accent, ls="-"), "repaired")]
    ax.plot([x4c, pos[2][0] + W / 2], [yb, yb], color=line, lw=1.3)
    for xc, style, label in paths[1:]:
        ax.plot([xc, xc], [yrow1, yb], lw=1.3, **style)
        ax.text(xc + 0.08, yrow1 - 0.16, label, ha="left", va="top", fontsize=8.6, style="italic",
                color=style["color"])
    ax.plot([x4c, x4c], [yrow1, yb], lw=1.3, **paths[0][1])
    ax.text(x4c + 0.08, yrow1 - 0.16, "clean", ha="left", va="top", fontsize=8.6, style="italic", color=line)
    arrow((x4c, yb), (x4c, pos[3][1] + H))
    if SHOW_TITLES:
        fig.text(0.01, 0.985, "Figure 1. Experimental pipeline", ha="left", va="top", fontsize=11)
    _save(fig, fig_dir, "fig1_pipeline")


def fig_mechanism(distortion: pd.DataFrame, summary: pd.DataFrame, fig_dir: str, model: str = "Gradient Boosting",
                  x: str = "recency_distortion_%"):
    """ROC-AUC change vs clean against the share of customers whose recency is distorted (the feature
    whose distortion tracks the loss best), every repairable condition, with the Pearson correlation."""
    s = _main(summary)
    s = s[s.model == model].set_index(["defect", "level", "pipeline"])["delta_vs_clean"]
    d = distortion.set_index(["defect", "level", "pipeline"]).join(s, how="inner").reset_index()
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for defect, g in d.groupby("defect"):
        for pipe, mk in [("raw", "o"), ("repaired", "s")]:
            gg = g[g.pipeline == pipe]
            ax.scatter(gg[x], gg["delta_vs_clean"], marker=mk, s=46,
                       color=DEFECT_COLORS.get(defect, "#52514e"), edgecolor="white", linewidth=0.6,
                       label=TITLES.get(defect, defect) if pipe == "raw" else None, zorder=3)
    ax.axhline(0, color="#52514e", lw=0.8)
    r = np.corrcoef(d[x], d["delta_vs_clean"])[0, 1]
    r_mean = np.corrcoef(d["mean_distortion_%"], d["delta_vs_clean"])[0, 1]
    ax.text(0.98, 0.95, f"r = {r:.2f}  (mean distortion of all features: r = {r_mean:.2f})",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color="#52514e")
    ax.set_xlabel("Customers whose recency is distorted (%)" if x.startswith("recency")
                  else "Mean share of customers with a distorted feature (%)")
    ax.set_ylabel(f"ROC-AUC change vs clean ({model})")
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5),
              title="circle = raw, square = repaired", title_fontsize=8)
    _save(fig, fig_dir, "fig7_mechanism")


def fig_forest(cv: pd.DataFrame, temporal: pd.DataFrame, fig_dir: str):
    """Primary contrasts with 95% intervals: CV (corrected t) and temporal hold-out (bootstrap)."""
    rows = cv[["contrast", "model"]].drop_duplicates().reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.5, 0.36 * len(rows) + 1.2))
    for i, (c, m) in rows.iterrows():
        y = len(rows) - 1 - i
        a = cv[(cv.contrast == c) & (cv.model == m)].iloc[0]
        ax.errorbar(a.estimate, y + 0.13, xerr=[[a.estimate - a.ci95_lo], [a.ci95_hi - a.estimate]], fmt="o",
                    color=PALETTE[m], ms=6, capsize=2, lw=1.4)
        if temporal is not None and len(temporal):
            t = temporal[(temporal.contrast == c) & (temporal.model == m)]
            if len(t):
                t = t.iloc[0]
                ax.errorbar(t.estimate, y - 0.13, xerr=[[t.estimate - t.ci95_lo], [t.ci95_hi - t.estimate]],
                            fmt="D", mfc="white", color=PALETTE[m], ms=5, capsize=2, lw=1.4)
    ax.set_yticks(range(len(rows)), [f"{c}  ·  {m}" for c, m in rows.values[::-1]], fontsize=8.5)
    ax.axvline(0, color="#52514e", lw=0.8)
    ax.set_xlabel("ROC-AUC difference (95% interval)")
    ax.plot([], [], "o", color="#52514e", label="Cross-validation (corrected t)")
    ax.plot([], [], "D", mfc="white", color="#52514e", label="Temporal hold-out (bootstrap)")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    _save(fig, fig_dir, "fig8_primary_contrasts")


def fig_sensitivity(sens: pd.DataFrame, fig_dir: str, model: str = "Gradient Boosting"):
    """D1 sensitivity: AUC after key repair vs the share of unmappable keys, one line per channel split."""
    s = sens[sens.model == model]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for (split, g), color in zip(s.groupby("split", sort=False), ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]):
        g = g.sort_values("unmappable")
        ax.plot(g.unmappable * 100, g.AUC_repaired, "-o", color=color, lw=2, ms=6, label=f"split {split} (repaired)")
        ax.axhline(g.AUC_raw.iloc[0], color=color, ls=":", lw=1.3)
    ax.set_xlabel("Affected customers whose keys cannot be mapped (%)")
    ax.set_ylabel(f"ROC-AUC ({model})")
    ax.plot([], [], ":", color="#52514e", label="raw (same split)")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    _save(fig, fig_dir, "fig9_fragmentation_sensitivity")
