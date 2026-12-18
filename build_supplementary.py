"""Build the Supplementary Materials (LaTeX -> PDF) from the final results folder."""
import math, os, sys
import pandas as pd

R = sys.argv[1] if len(sys.argv) > 1 else "/tmp/claude-0/final/results_final"
S1 = sys.argv[2] if len(sys.argv) > 2 else ""
POS = sys.argv[3] if len(sys.argv) > 3 else ""          # folder with tableS1_customer_profile.csv + figS1
OUT = os.path.dirname(os.path.abspath(__file__))

CODE = {"fragmentation": "D1", "missing": "D2", "missing_struct": "D2s", "duplicates": "D3",
        "duplicates_struct": "D3s", "format_drift": "D4", "format_price": "D4 price only",
        "format_date": "D4 date only", "sample_size": "D5", "stale": "D7", "combined": "D6",
        "combined_nofrag": "D6 without D1", "repair_on_clean": "Repairs on clean data", "clean": "Clean"}
ORDER = ["clean", "fragmentation", "missing", "missing_struct", "duplicates", "duplicates_struct", "format_drift",
         "format_price", "format_date", "combined", "combined_nofrag", "sample_size", "stale", "repair_on_clean"]
PIPE = {"clean": "", "raw": "raw", "repaired": "repaired", "repaired_ind": "repaired (inductive)"}
SHORT = {"Logistic Regression": "LR", "Random Forest": "RF", "Gradient Boosting": "GB",
         "Gradient Boosting (scaled)": "GB (scaled)", "AutoML (FLAML)": "AutoML", "Recency only": "Recency only",
         "Dummy (prior)": "Prior", "Linear Regression (ridge)": "Ridge", "Mean (spend)": "Mean",
         "Logistic Regression vs AutoML (FLAML)": "LR vs AutoML", "AutoML (FLAML) vs Logistic Regression": "AutoML vs LR"}
MODEL_ORDER = list(SHORT)


def isnan(x):
    try:
        return x is None or (isinstance(x, float) and math.isnan(x)) or pd.isna(x)
    except Exception:
        return False


def n(x, d=3):
    if isnan(x):
        return "--"
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = f"{0:.{d}f}"
    return s.replace("-", "$-$")


def ci(lo, hi, d=3):
    if isnan(lo) or isnan(hi):
        return "--"
    return f"[{n(lo, d)}, {n(hi, d)}]"


def est(e, lo, hi, d=3):
    return f"{n(e, d)} {ci(lo, hi, d)}"


def pv(p):
    if isnan(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def lvl(defect, level):
    if defect == "sample_size":
        return f"{round((1 - level) * 100)}\\% of training customers"
    if defect == "stale":
        return f"{int(level)}-day lag"
    if defect in ("clean", "repair_on_clean"):
        return ""
    return f"$p = {level:g}$"


def cond(defect, level, pipeline, variant=""):
    parts = [CODE.get(defect, defect)]
    l = lvl(defect, level)
    if l:
        parts.append(l)
    if PIPE.get(pipeline, pipeline):
        parts.append(PIPE.get(pipeline, pipeline))
    s = ", ".join(parts)
    if isinstance(variant, str) and variant:
        s += f" [{variant.replace('_', ' ')}]"
    return s


def label_from_code(c):
    """'D1 0.4 raw [restore_recency]' -> readable."""
    c = str(c)
    c = c.replace("_", " ")
    return c


CODE_ORDER = ["clean", "D1", "D2", "D2s", "D3", "D3s", "D4", "D4 price", "D4 date", "D6", "D6 without D1", "D5", "D7"]


def ckey(c):
    """Sort key for code labels such as 'D1 0.4 repaired [restore_recency]'."""
    c = str(c)
    var = ""
    if "[" in c:
        c, var = c.split("[", 1)
        c = c.strip()
    toks = c.split()
    pipe = toks[-1] if toks and toks[-1] in ("raw", "repaired") else ""
    if pipe:
        toks = toks[:-1]
    lv = 0.0
    if toks and toks[-1].replace(".", "").isdigit():
        lv = float(toks[-1]); toks = toks[:-1]
    code = " ".join(toks)
    o = CODE_ORDER.index(code) if code in CODE_ORDER else 98
    return (o, lv, {"": 0, "raw": 1, "repaired": 2}[pipe], var)


def mk(m):
    return SHORT.get(m, m)


def morder(m):
    return MODEL_ORDER.index(m) if m in MODEL_ORDER else 99


def dorder(d):
    return ORDER.index(d) if d in ORDER else 99


def esc(s):
    return str(s).replace("%", "\\%").replace("&", "\\&")


def longtable(colspec, header, rows, caption, label, landscape=False, size="\\scriptsize", group_rule=None,
              notes="", sep="3.5pt"):
    ncol = len(header)
    def wrap(x):
        if "shortstack" in x or "$" in x or len(x) <= 16 or " " not in x:
            return f"\\textbf{{{x}}}"
        w = x.split(" ")
        best = min(range(1, len(w)), key=lambda i: abs(len(" ".join(w[:i])) - len(" ".join(w[i:]))))
        return "\\textbf{\\shortstack[l]{" + " ".join(w[:best]) + "\\\\{}" + " ".join(w[best:]) + "}}"
    h = " & ".join(wrap(x) for x in header) + " \\\\"
    out = []
    if landscape:
        out.append("\\begin{landscape}")
    out.append("{" + size + "\\setlength{\\tabcolsep}{" + sep + "}")
    out.append(f"\\renewcommand{{\\thetable}}{{{label[3:]}}}")
    out.append(f"\\begin{{longtable}}{{{colspec}}}")
    short = caption.split(". ")[0].rstrip(".")
    if len(short.split(" (")[0]) >= 40:
        short = short.split(" (")[0]
    out.append(f"\\caption[{short}]{{{caption}}}\\label{{{label}}}\\\\")
    out.append("\\toprule " + h + " \\midrule\\endfirsthead")
    out.append(f"\\multicolumn{{{ncol}}}{{l}}{{\\textit{{Table \\ref{{{label}}} (continued)}}}}\\\\ \\toprule " + h +
               " \\midrule\\endhead")
    out.append(f"\\midrule\\multicolumn{{{ncol}}}{{r}}{{\\textit{{continued on next page}}}}\\\\ \\endfoot")
    out.append("\\bottomrule" + (f"\\multicolumn{{{ncol}}}{{p{{{'22cm' if landscape else '16cm'}}}}}{{\\footnotesize {notes}}}\\\\" if notes else "") + "\\endlastfoot")
    prev = None
    for r in rows:
        if r == "MID":
            out.append("\\midrule")
            continue
        if isinstance(r, tuple) and r[0] == "SEC":
            out.append(f"\\midrule\\multicolumn{{{ncol}}}{{l}}{{\\textbf{{{r[1]}}}}}\\\\")
            continue
        if group_rule is not None:
            g = r[group_rule]
            if prev is not None and g != prev and g != "":
                out.append("\\addlinespace[2pt]")
            if g != "":
                prev = g
        out.append(" & ".join(str(x) for x in r) + " \\\\")
    out.append("\\end{longtable}}")
    if landscape:
        out.append("\\end{landscape}")
    return "\n".join(out)


def rd(p):
    return pd.read_csv(os.path.join(R, p), keep_default_na=True)


parts = []

# ---------------------------------------------------------------- S1
s1csv = os.path.join(S1, "tableS1_customer_profile.csv") if S1 else ""
if S1 and os.path.exists(s1csv):
    t = pd.read_csv(s1csv)
    rows = []
    pg, pv_ = None, None
    t = t.assign(go=t.group.map(list(dict.fromkeys(t.group)).index), vo=t.variable.map(list(dict.fromkeys(t.variable)).index),
                 lo=t.label.map(list(dict.fromkeys(t.label)).index)).sort_values(["go", "vo", "lo"])
    for _, r in t.iterrows():
        rows.append([r["group"] if r["group"] != pg else "", r["variable"] if (r["group"], r["variable"]) != (pg, pv_) else "",
                     r["label"].replace(" (1)", "").replace(" (0)", ""), f"{int(r['n']):,}", n(r["mean"], 1),
                     *(f"{r[c]:.0f}" for c in ["p10", "p25", "median", "p75", "p90", "max"])])
        pg, pv_ = r["group"], r["variable"]
    fig = [f for f in os.listdir(S1) if f.startswith("figS1") and f.endswith(".pdf")]
    figtex = ""
    if fig:
        import shutil
        shutil.copy(os.path.join(S1, fig[0]), os.path.join(OUT, "figS1.pdf"))
        figtex = ("\\begin{figure}[H]\\centering\\includegraphics[width=\\textwidth]{figS1.pdf}\n"
                  "\\caption[Distributions of recency, history length and invoices per customer at the cutoff]{Distributions of (a) recency, (b) history length and (c) invoices per customer at the cutoff "
                  "(1 September 2011, clean data, 5,224 customers), by the 90-day inactivity label. The dashed line in (a) marks "
                  "the 365-day limit of the active cohort.}\\label{figS1}\\end{figure}")
    parts.append("\\section*{S1. Recency and history length at the cutoff}\\addcontentsline{toc}{section}{S1. Recency and history length at the cutoff}\n" + figtex + "\n" + longtable(
        "lllrrrrrrrr", ["Group", "Variable", "Customers", "n", "Mean", "P10", "P25", "Median", "P75", "P90", "Max"],
        [r[:2] + r[2:] for r in rows],
        "Distribution of recency (days since the last purchase), history length (days since the first purchase) and the "
        "number of invoices per customer at the cutoff, for all customers and for the active cohort (purchase within the "
        "last 365 days), by the 90-day inactivity label (inactive: no purchase in the 90 days after the cutoff; clean data).", "tabS1", size="\\footnotesize"))
else:
    parts.append("\\section*{S1. Recency and history length at the cutoff}\\addcontentsline{toc}{section}{S1. Recency and history length at the cutoff}\n\\fbox{\\parbox{0.95\\textwidth}{\\centering "
                 "\\vspace{1em}Figure S1 and Table S1: to be inserted from \\texttt{supplementary\\_customer\\_profile.py}."
                 "\\vspace{1em}}}")

# ---------------------------------------------------------------- S2
vd = pd.read_csv(os.path.join(R, "cv/cv_variance_decomposition.csv"))
vd.columns = ["set", "component", "share", "eta", "nc", "nm"]
SETDESC = {"fixed_all": "Three fixed models; clean data and D1--D4 at all severities, raw and repaired",
           "fixed_noD1": "As above, without the fragmentation conditions (D1)",
           "fixed_automlset": "Three fixed models; the conditions also run with AutoML",
           "with_automl": "Four models (with AutoML); the conditions run with AutoML"}
rows = []
for s, sub in vd.groupby("set", sort=False):
    first = True
    for _, r in sub.iterrows():
        rows.append([("\\parbox[t]{6.3cm}{" + SETDESC[s] + "}") if first else "", f"{int(r.nc)}" if first else "",
                     f"{int(r.nm)}" if first else "", r.component, f"{r.share:.1f}", n(r.eta, 2)])
        first = False
    rows.append("MID")
rows = rows[:-1]
parts.append("\\section*{S2. Descriptive variance decomposition of ROC-AUC}\\addcontentsline{toc}{section}{S2. Descriptive variance decomposition of ROC-AUC}\n"
             "ROC-AUC values of the cross-validation design were decomposed into data condition, model choice, their "
             "interaction and a residual, after removing the mean of each seed $\\times$ fold block. The decomposition is "
             "descriptive: its shares depend on which conditions and models are included, which is why four versions are "
             "shown. Partial $\\eta^2$ = SS\\textsubscript{factor} / (SS\\textsubscript{factor} + SS\\textsubscript{residual}).\n" +
             longtable("p{6.3cm}rrlrr", ["Condition and model set", "Conditions", "Models", "Component",
                                         "\\shortstack[r]{Share of within-fold\\\\variance (\\%)}", "Partial $\\eta^2$"], rows,
                       "Variance decomposition of ROC-AUC in the cross-validation design (5 seeds $\\times$ 5 folds). The AutoML condition set has 12 conditions in this table: AutoML was run on 13 conditions (325 searches), but the small-sample condition (D5, 10\\% of the training customers) was left out of the decomposition by design, because its training sets are a tenth of the size of all others and would mix sample size into the share of the data condition.",
                       "tabS2", size="\\footnotesize"))

# ---------------------------------------------------------------- S3 cross-validation
parts.append("\\section*{S3. Cross-validation design: full results}\\addcontentsline{toc}{section}{S3. Cross-validation design: full results}\n"
             "Inactivity task, 5 seeds $\\times$ 5 folds (25 paired results per model and condition). Drop = clean $-$ raw, "
             "gain = repaired $-$ raw, gap = clean $-$ repaired, in ROC-AUC. Intervals: corrected resampled t-test (95\\%; "
             "90\\% for the equivalence test of the gap, margin $\\pm$0.005); $p_t$: corrected resampled t-test; "
             "$p_W$: Wilcoxon signed-rank test (secondary check); $p_{\\text{Holm}}$ within the family stated. "
             "Recovery = gain / drop, reported when the interval of the drop excludes zero.")

s = rd("cv/cv_summary_long.csv")
s["variant"] = s["variant"].fillna("")
s = s[(s.variant == "") & (s.defect != "frag_sens")]
cols = ["Recency only", "Logistic Regression", "Random Forest", "Gradient Boosting", "AutoML (FLAML)"]
rows = []
keys = s[["defect", "level", "pipeline"]].drop_duplicates()
keys = keys.assign(o=keys.defect.map(dorder), po=keys.pipeline.map({"clean": 0, "raw": 1, "repaired": 2, "repaired_ind": 3})).sort_values(["o", "level", "po"])
for _, k in keys.iterrows():
    sub = s[(s.defect == k.defect) & (s.level == k.level) & (s.pipeline == k.pipeline)].set_index("model")
    row = [cond(k.defect, k.level, k.pipeline)]
    for m in cols:
        row.append(f"{n(sub.loc[m, 'mean'])} ({n(sub.loc[m, 'std'])})" if m in sub.index else "--")
    gbs = sub.loc["Gradient Boosting (scaled)", "mean"] if "Gradient Boosting (scaled)" in sub.index else None
    row.append(f"{n(gbs)} ({n(sub.loc['Gradient Boosting (scaled)', 'std'])})" if gbs is not None else "--")
    rows.append(row)
parts.append(longtable("lllllll", ["Condition", "Recency only", "LR", "RF", "GB", "AutoML", "GB (scaled)"], rows,
                       "Mean ROC-AUC (standard deviation) over 5 seeds $\\times$ 5 folds for every condition of the "
                       "cross-validation design. The prior baseline scored 0.500 throughout. GB (scaled): gradient boosting "
                       "with the minimum leaf size scaled to the training-set size, run for clean data and D5. AutoML was run "
                       "on a subset of conditions.", "tabS3a", size="\\scriptsize"))

d = rd("cv/cv_defect_tests.csv")
d = d.assign(o=d.defect.map(dorder), mo=d.model.map(morder)).sort_values(["o", "level", "mo"])
rows = []
for _, r in d.iterrows():
    rec = "--"
    if not isnan(r.recovery) and r.drop_ci95_lo > 0:
        rec = f"{r.recovery*100:.0f} [{r.recovery_ci95_lo*100:.0f}, {r.recovery_ci95_hi*100:.0f}]".replace("-", "$-$")
    rows.append([cond(r.defect, r.level, ""), mk(r.model), n(r.AUC_clean), n(r.AUC_raw), n(r.AUC_repaired),
                 est(r["drop"], r.drop_ci95_lo, r.drop_ci95_hi), pv(r.p_drop), pv(r.p_drop_wilcoxon), pv(r.p_drop_holm),
                 est(r.gain, r.gain_ci95_lo, r.gain_ci95_hi), pv(r.p_gain), pv(r.p_gain_wilcoxon), pv(r.p_gain_holm),
                 f"{n(r.gap)} {ci(r.gap_ci90_lo, r.gap_ci90_hi)}", r.gap_verdict, rec])
parts.append(longtable("llrrrlrrrlrrrlll", ["Condition", "Model", "Clean", "Raw", "Repaired", "Drop [95\\% CI]", "$p_t$",
                                            "$p_W$", "$p_{\\text{Holm}}$", "Gain [95\\% CI]", "$p_t$", "$p_W$",
                                            "$p_{\\text{Holm}}$", "Gap [90\\% CI]", "Gap verdict", "Recovery \\% [95\\% CI]"],
                       rows, "Paired contrasts for every defect, severity and model in the cross-validation design "
                       "(ROC-AUC). $p_{\\text{Holm}}$: within the primary family (D1 at $p = 0.4$: drop and gain; D6: "
                       "drop; 12 tests) or within the secondary family (all other defect contrasts).", "tabS3b",
                       landscape=True, size="\\scriptsize", group_rule=0, sep="2pt"))

rf = rd("cv/cv_reference_tests.csv")
rf = rf.assign(o=rf.defect.map(dorder), mo=rf.model.map(morder)).sort_values(["o", "level", "mo"])
rows = [[cond(r.defect, r.level, ""), mk(r.model), n(r.AUC_clean), n(r.AUC_cond),
         est(r["drop"], r.ci95_lo, r.ci95_hi), ci(r.ci90_lo, r.ci90_hi), r.verdict, n(r["drop_%_of_skill"], 1), pv(r.p),
         pv(r.p_wilcoxon), pv(r.p_holm), f"{r.n_train_mean:,.0f}"] for _, r in rf.iterrows()]
parts.append(longtable("llrrlllrrrrr", ["Condition", "Model", "Clean", "Condition", "Drop [95\\% CI]", "90\\% CI",
                                        "Verdict", "\\% of skill", "$p_t$", "$p_W$", "$p_{\\text{Holm}}$",
                                        "Training customers"], rows,
                       "Reference conditions (D5 small sample, D7 stale data) and the repairs applied to clean data in "
                       "the cross-validation design (ROC-AUC). For D5 the corrected t-test uses the actual ratio of test to "
                       "training size. $p_{\\text{Holm}}$ within the D5/D7 family (20 tests). \\% of skill: drop as a "
                       "share of the clean model's ROC-AUC above 0.5.", "tabS3c", landscape=True, size="\\scriptsize", group_rule=0))

ir = rd("cv/cv_inductive_repair.csv")
ir = ir[~ir.model.isin(["Dummy (prior)"])]
ir = ir.assign(o=ir.defect.map(dorder), mo=ir.model.map(morder)).sort_values(["o", "level", "mo"])
rows = [[cond(r.defect, r.level, ""), mk(r.model), n(r.AUC_transductive, 4), n(r.AUC_inductive, 4),
         est(r.difference, r.ci95_lo, r.ci95_hi, 4), ci(r.ci90_lo, r.ci90_hi, 4), pv(r.p), r.verdict]
        for _, r in ir.iterrows()]
parts.append(longtable("llrrllrl", ["Condition", "Model", "Transductive", "Inductive", "Difference [95\\% CI]",
                                    "90\\% CI", "$p_t$", "Verdict"], rows,
                       "Repair statistics fitted on all customers (transductive, as in the main analysis) versus on the "
                       "training customers of each fold only (inductive), for the defects whose repair learns statistics "
                       "(ROC-AUC).", "tabS3d", size="\\scriptsize", group_rule=0))

fs = rd("cv/cv_fragmentation_sensitivity.csv")
fs = fs.assign(mo=fs.model.map(morder)).sort_values(["split", "unmappable", "mo"])
rows = [[r.split, f"{r.unmappable*100:.0f}\\%" + (" (default)" if r.is_default else ""), mk(r.model), n(r.AUC_raw),
         n(r.AUC_repaired), n(r["drop"]), est(r.gain, r.gain_ci95_lo, r.gain_ci95_hi),
         est(r.gap, r.gap_ci95_lo, r.gap_ci95_hi)] for _, r in fs.iterrows()]
parts.append(longtable("lllrrrll", ["Source split", "Unmappable keys", "Model", "Raw", "Repaired", "Drop",
                                    "Gain [95\\% CI]", "Gap [95\\% CI]"], rows,
                       "Sensitivity of fragmentation (D1, $p = 0.4$) to the split of invoices across the three source "
                       "systems (webshop/point of sale/ERP, \\%) and to the share of altered keys that cannot be mapped "
                       "back (ROC-AUC).", "tabS3e", size="\\scriptsize", group_rule=1))

mc = rd("cv/cv_model_contrasts.csv")
mc["variant"] = ""
mc = mc.assign(o=mc.defect.map(dorder), mo=mc.model.map(morder),
               po=mc.pipeline.map({"clean": 0, "raw": 1, "repaired": 2})).sort_values(["o", "level", "po", "mo"])
rows = [[cond(r.defect, r.level, r.pipeline), mk(r.model), r.versus.replace("AutoML (FLAML)", "AutoML"),
         est(r.difference, r.ci95_lo, r.ci95_hi), pv(r.p)] for _, r in mc.iterrows()]
rv = rd("cv/cv_repair_vs_automl.csv")
parts.append(longtable("llllr", ["Condition", "Model", "Versus", "Difference [95\\% CI]", "$p_t$ (unadjusted)"], rows,
                       "Comparisons between models within each condition in the cross-validation design (ROC-AUC; "
                       "corrected resampled t-test, unadjusted).", "tabS3f", size="\\scriptsize", group_rule=0))

fr = rd("cv/cv_friedman_ranks.csv")
fr = fr.assign(o=fr.defect.map(dorder), po=fr.pipeline.map({"clean": 0, "raw": 1, "repaired": 2, "repaired_ind": 3})).sort_values(["o", "level", "po"])
rows = [[cond(r.defect, r.level, r.pipeline), int(r.n_models), n(r["rank_Logistic Regression"], 2),
         n(r["rank_Random Forest"], 2), n(r["rank_Gradient Boosting"], 2), n(r["rank_AutoML (FLAML)"], 2)]
        for _, r in fr.iterrows()]
parts.append(longtable("lrrrrr", ["Condition", "Models", "LR", "RF", "GB", "AutoML"], rows,
                       "Average ranks of the models over the 25 seed $\\times$ fold pairs (1 = best) and the Friedman test, "
                       "as a description only. No rank test is reported, because the 25 results of one model and condition are not independent (overlapping training sets, reused customers and shared defect realizations); inference rests on the corrected paired comparisons (Tables S3b and S3f).", "tabS3g", size="\\scriptsize"))

# spend + extra metrics from the controls run (no variant)
c21 = rd("cv21/cv21_summary.csv")
c21["variant"] = c21["variant"].fillna("")
base = c21[c21.variant == ""]
base = base.assign(o=base.defect.map(dorder), mo=base.model.map(morder),
                   po=base.pipeline.map({"clean": 0, "raw": 1, "repaired": 2})).sort_values(["o", "level", "po", "mo"])
raw21 = rd("cv21/cv21_raw.csv")
raw21["variant"] = raw21["variant"].fillna("")
f1cv = raw21[(raw21.variant == "") & (raw21.task == "inactivity")].groupby(["defect", "level", "pipeline", "model"])["f1"].mean()
rows = []
for _, r in base[base.task == "inactivity"].iterrows():
    rows.append([cond(r.defect, r.level, r.pipeline), mk(r.model), n(r.roc_auc), n(r.average_precision),
                 n(f1cv.get((r.defect, r.level, r.pipeline, r.model))), n(r.brier), n(r.prec_top20)])
parts.append(longtable("llrrrrr", ["Condition", "Model", "ROC-AUC", "Average precision", "F1 (threshold 0.5)",
                                   "Brier score", "Precision in top 20\\%"], rows,
                       "Inactivity task, additional metrics in the cross-validation design (means over 5 seeds $\\times$ 5 "
                       "folds; conditions of the control run). A model that labels every customer as inactive reaches an F1 of about "
                       "0.73.", "tabS3h", size="\\scriptsize", group_rule=0))
rows = []
for _, r in base[base.task == "spend"].iterrows():
    rows.append([cond(r.defect, r.level, r.pipeline), mk(r.model), n(r.spearman), n(r.r2_log), n(r.capture_top20)])
parts.append(longtable("llrrr", ["Condition", "Model", "Spearman", "$R^2$ (log)", "Revenue share in top 20\\%"], rows,
                       "Spend task (log(1 + 90-day revenue)) in the cross-validation design (means over 5 seeds $\\times$ "
                       "5 folds).", "tabS3i", size="\\scriptsize", group_rule=0))

cc = rd("cv21/cv21_contrasts.csv")
sp = cc[(cc.task == "spend") & (cc.family != "controls")].copy()
sp["cname"] = [r.B if r.contrast == "drop" else r.A for _, r in sp.iterrows()]
sp["ck"] = sp.cname.map(ckey)
sp = sp.assign(mo=sp.model.map(morder)).sort_values(["ck", "contrast", "mo"])
rows = []
for _, r in sp.iterrows():
    rows.append([r.contrast, label_from_code(r.cname), mk(r.model),
                 est(r["mean"], r.ci95_lo, r.ci95_hi), pv(r.p), ci(r.seed_ci95_lo, r.seed_ci95_hi), pv(r.p_holm),
                 r.family.replace("_", " ")])
parts.append(longtable("lllllllr", ["Contrast", "Condition", "Model", "Difference [95\\% CI]", "$p_t$",
                                    "Seed-level 95\\% CI", "$p_{\\text{Holm}}$", "Family"], rows,
                       "Spend task, paired contrasts in Spearman correlation in the cross-validation design (drop = "
                       "clean $-$ raw; repair gain = repaired $-$ raw). Seed-level CI: t-interval over the 5 seed means, "
                       "as a robustness check.", "tabS3j", size="\\scriptsize", group_rule=1))

# ---------------------------------------------------------------- S4 temporal
parts.append("\\section*{S4. Temporal hold-out designs: full results}\\addcontentsline{toc}{section}{S4. Temporal hold-out designs: full results}\n"
             "Availability-correct snapshots; training on four quarterly cutoffs, test on all customers at the test "
             "cutoff; 10 defect realizations (5 for the alternative test cutoffs). Metrics are averaged over realizations. "
             "Intervals: paired bootstrap over customers and realizations (1,000 resamples); customer-only bootstrap "
             "intervals and the realization minimum are given as robustness checks. AutoML time budget 20 s per search "
             "unless stated.")

for task, f, mcols, hdr in [
    ("inactivity", "temporal/temporal_multi_metric_inactivity.csv",
     ["roc_auc", "average_precision", "f1", "brier", "prec_top20", "lift_top20"],
     ["ROC-AUC", "Average precision", "F1 (threshold 0.5)", "Brier score", "Precision top 20\\%", "Lift top 20\\%"]),
    ("spend", "temporal/temporal_multi_metric_spend.csv", ["spearman", "r2_log", "mae_log", "capture_top20"],
     ["Spearman", "$R^2$ (log)", "MAE (log)", "Revenue share top 20\\%"])]:
    m = rd(f)
    if task == "inactivity":
        traw = rd("temporal/temporal21_raw.csv")
        f1t = traw[(traw.cohort == "all") & (traw.task == "inactivity")].groupby(
            ["defect", "level", "pipeline", "model", "budget_s"])["f1"].mean().rename("f1").reset_index()
        m = m.merge(f1t, on=["defect", "level", "pipeline", "model", "budget_s"], how="left")
    m = m.assign(o=m.defect.map(dorder), mo=m.model.map(morder),
                 po=m.pipeline.map({"clean": 0, "raw": 1, "repaired": 2})).sort_values(["o", "level", "po", "mo"])
    rows = [[cond(r.defect, r.level, r.pipeline), mk(r.model)] + [n(r[c]) for c in mcols] for _, r in m.iterrows()]
    parts.append(longtable("ll" + "r" * len(mcols), ["Condition", "Model"] + hdr, rows,
                           f"{task.capitalize()} task, temporal hold-out test at 1 September 2011 (90-day horizon, all "
                           f"5,224 customers; means over 10 realizations).", f"tabS4{'a' if task == 'inactivity' else 'b'}",
                           size="\\scriptsize", group_rule=0))

tc = rd("temporal/temporal_contrasts.csv")


def crow(r):
    cname = r.B if r.contrast == "drop" else (r.A if r.contrast == "repair gain" else "")
    return cname


for task, lab in [("inactivity", "c"), ("spend", "d")]:
    t = tc[(tc.task == task) & (tc.cohort == "all")].copy()
    t["ck"] = [ckey(crow(r)) if crow(r) else (97, 0, 0, r.A) for _, r in t.iterrows()]
    t = t.assign(mo=t.model.map(morder)).sort_values(["ck", "contrast", "mo"])
    rows = []
    for _, r in t.iterrows():
        rows.append([r.contrast, label_from_code(crow(r)) if crow(r) else label_from_code(f"{r.A} vs {r.B}"), mk(r.model),
                     n(r.value_A), n(r.value_B), est(r.estimate, r.ci95_lo, r.ci95_hi), ci(r.ci90_lo, r.ci90_hi),
                     ci(r.cust_ci95_lo, r.cust_ci95_hi), n(r.realization_min), pv(r.p), pv(r.p_holm),
                     r.family.replace("_", " ")])
    metric = "ROC-AUC" if task == "inactivity" else "Spearman correlation"
    parts.append(longtable("lllrrlllrrrl", ["Contrast", "Condition", "Model", "A", "B", "Difference [95\\% CI]",
                                            "90\\% CI", "Customer-only 95\\% CI", "Min. over realizations", "$p$",
                                            "$p_{\\text{Holm}}$", "Family"], rows,
                           f"{task.capitalize()} task, paired contrasts in {metric} in the temporal hold-out test at "
                           f"1 September 2011 (all customers). Difference = A $-$ B; drop: A = clean, B = raw; repair gain: "
                           f"A = repaired, B = raw. Min. over realizations: smallest difference among the 10 realizations.",
                           f"tabS4{lab}", landscape=True, size="\\scriptsize", group_rule=1))

# cohorts: pivot
for task, lab in [("inactivity", "e"), ("spend", "f")]:
    t = tc[(tc.task == task) & tc.contrast.isin(["drop", "repair gain"])].copy()
    t["cname"] = [crow(r) for _, r in t.iterrows()]
    t["cell"] = [est(r.estimate, r.ci95_lo, r.ci95_hi) for _, r in t.iterrows()]
    piv = t.pivot_table(index=["contrast", "cname", "model"], columns="cohort", values="cell", aggfunc="first")
    piv = piv.reset_index()
    piv["mo"] = piv.model.map(morder)
    piv["co"] = piv.cname.map(ckey)
    piv = piv.sort_values(["co", "contrast", "mo"])
    rows = [[r.contrast, label_from_code(r.cname), mk(r.model)] + [r.get(c, "--") if isinstance(r.get(c), str) else "--"
                                                                   for c in ["all", "active", "seen", "unseen"]]
            for _, r in piv.iterrows()]
    metric = "ROC-AUC" if task == "inactivity" else "Spearman correlation"
    parts.append(longtable("lllllll", ["Contrast", "Condition", "Model", "All customers", "Active cohort",
                                      "Seen in training", "Not seen in training"], rows,
                           f"{task.capitalize()} task, drops and repair gains in {metric} by customer group in the "
                           f"temporal hold-out test at 1 September 2011 (difference [95\\% CI]). Active cohort: purchase "
                           f"within the last 365 days; seen/not seen: test customers who appear / do not appear in at "
                           f"least one training snapshot.", f"tabS4{lab}", landscape=True, size="\\scriptsize", group_rule=1))

# sensitivity designs pivot (all customers)
designs = [("Main (2011-09-01)", "temporal/temporal_contrasts.csv"), ("60-day horizon", "horizon_60/horizon_60_contrasts.csv"),
           ("Budget 120 s", "budget_120/budget_120_contrasts.csv"), ("Budget 300 s", "budget_300/budget_300_contrasts.csv"),
           ("Test 2011-03-01", "cutoff_2011-03-01/cutoff_2011-03-01_contrasts.csv"),
           ("Test 2011-06-01", "cutoff_2011-06-01/cutoff_2011-06-01_contrasts.csv")]
allc = []
for name, f in designs:
    t = rd(f)
    t = t[t.cohort == "all"].copy()
    t["design"] = name
    allc.append(t)
allc = pd.concat(allc)
for task, lab in [("inactivity", "g"), ("spend", "h")]:
    t = allc[allc.task == task].copy()
    t["cname"] = [crow(r) or f"{r.A} vs {r.B}" for _, r in t.iterrows()]
    t["cell"] = ["\\shortstack[l]{" + n(r.estimate) + ("$^{*}$" if r.family.startswith("primary") else "") + "\\\\{}"
                 + ci(r.ci95_lo, r.ci95_hi) + "}" for _, r in t.iterrows()]
    # keep contrasts that appear in at least one non-main design
    keep = set(map(tuple, t[t.design != designs[0][0]][["contrast", "cname", "model"]].values))
    t = t[[k in keep for k in map(tuple, t[["contrast", "cname", "model"]].values)]]
    piv = t.pivot_table(index=["contrast", "cname", "model"], columns="design", values="cell", aggfunc="first").reset_index()
    piv["mo"] = piv.model.map(morder)
    order_c = list(dict.fromkeys(t.cname))
    piv["co"] = piv.cname.map(ckey)
    piv = piv.sort_values(["co", "contrast", "mo"])
    rows = [[r.contrast, label_from_code(r.cname), mk(r.model)] +
            [("n/a" if (task == "spend" and d == "60-day horizon") else (r[d] if isinstance(r.get(d), str) else "--"))
             for d, _ in designs] for _, r in piv.iterrows()]
    metric = "ROC-AUC" if task == "inactivity" else "Spearman correlation"
    parts.append(longtable("lll" + "l" * len(designs), ["Contrast", "Condition", "Model"] + [d for d, _ in designs], rows,
                           f"{task.capitalize()} task, contrasts in {metric} across the temporal designs (all customers; "
                           f"difference [95\\% CI]). $^{{*}}$ primary contrast (Holm-adjusted within its "
                           f"design; adjusted p-values in Tables S4c--S4d and in the result files). Budget designs: AutoML "
                           f"with 120 s or 300 s per search. Alternative test cutoffs: 5 realizations, clean, D1 and D6 only."
                           + (" The 60-day horizon changes only the inactivity label; the spend target is the revenue in "
                              "the next 90 days in every design, so the spend results of that run repeat the main design "
                              "and are not shown (n/a)." if task == "spend" else ""),
                           f"tabS4{lab}", landscape=True, size="\\scriptsize", group_rule=1))

if POS and os.path.exists(POS):
    ps = pd.read_csv(POS)
    ps = ps[ps.contrast != "clean value"].copy()
    ps["cname"] = [r.B for _, r in ps.iterrows()]
    ps["cell"] = [est(r.estimate, r.ci95_lo, r.ci95_hi) for _, r in ps.iterrows()]
    piv = ps.pivot_table(index=["contrast", "cname", "model"], columns="cohort", values="cell", aggfunc="first").reset_index()
    pvh = ps.pivot_table(index=["contrast", "cname", "model"], columns="cohort", values="p_holm", aggfunc="first").reset_index()
    piv = piv.merge(pvh, on=["contrast", "cname", "model"], suffixes=("", "_ph"))
    piv["mo"] = piv.model.map(morder)
    piv["co"] = piv.cname.map(ckey)
    piv = piv.sort_values(["co", "contrast", "mo"])
    cv = pd.read_csv(POS)
    cv = cv[cv.contrast == "clean value"].set_index(["cohort", "model"])["estimate"]
    clean_rows = [["clean value", "Clean", mk(mm), n(cv.get(("all", mm))), "", n(cv.get(("positive", mm))), ""]
                  for mm in sorted(cv.index.get_level_values(1).unique(), key=morder)]
    rows = clean_rows + ["MID"] + [[r.contrast, label_from_code(r.cname), mk(r.model), r["all"], pv(r["all_ph"]),
                                    r["positive"], pv(r["positive_ph"])] for _, r in piv.iterrows()]
    parts.append(longtable("llllrlr", ["Contrast", "Condition", "Model", "All customers (5,224)", "$p_{\\text{Holm}}$",
                                       "Customers with positive spend (2,236)", "$p_{\\text{Holm}}$"], rows,
                           "Spend task, temporal hold-out test at 1 September 2011: Spearman correlation among all "
                           "customers and among the customers with positive 90-day spend only (difference [95\\% CI]; "
                           "paired bootstrap over customers and 10 realizations; Holm adjustment over all contrasts of "
                           "each column). Computed from the saved held-out predictions without refitting any model "
                           "(script positive\\_spend.py). For all customers the correlation reflects both whether a "
                           "customer buys and how much; among buyers, it reflects the amounts only.", "tabS4i",
                           landscape=True, size="\\scriptsize", group_rule=1))

# ---------------------------------------------------------------- S5 controls
parts.append("\\section*{S5. Control experiments}\\addcontentsline{toc}{section}{S5. Control experiments}\n"
             "Cross-validation design with the same folds and defect realizations as the main run. Controls for "
             "fragmentation (D1): \\emph{restore recency}, fragmented data with the clean recency put back; \\emph{restore "
             "recency window}, together with the two 90-day window features; \\emph{only recency}, clean data with only the "
             "fragmented recency; \\emph{keep last invoice}, fragmented data with each customer's last invoice put back "
             "(history lost, recency kept); \\emph{random invoice loss}, the same number of lines removed as random whole "
             "invoices of any customer. Controls for format drift (D4): \\emph{restore monetary}, the clean monetary "
             "features put back; \\emph{only monetary}, clean data with only the defective monetary features. The controls "
             "use the clean data and are diagnostics of the mechanism, not repair methods.")
ctl = cc[cc.family == "controls"].copy()
for task, lab in [("inactivity", "a"), ("spend", "b")]:
    t = ctl[ctl.task == task].copy()
    t["what"] = [r.B if r.contrast == "drop" else r.A for _, r in t.iterrows()]
    t["ck"] = t.what.map(ckey)
    t = t.assign(mo=t.model.map(morder)).sort_values(["ck", "contrast", "mo"])
    rows = []
    for _, r in t.iterrows():
        what = r.B if r.contrast == "drop" else r.A
        rows.append(["drop (clean $-$ condition)" if r.contrast == "drop" else "control $-$ D1/D4 raw",
                     label_from_code(what), mk(r.model), est(r["mean"], r.ci95_lo, r.ci95_hi), pv(r.p),
                     ci(r.seed_ci95_lo, r.seed_ci95_hi)])
    metric = "ROC-AUC" if task == "inactivity" else "Spearman correlation"
    parts.append(longtable("llllrl", ["Contrast", "Condition", "Model", "Difference [95\\% CI]", "$p_t$",
                                      "Seed-level 95\\% CI"], rows,
                           f"{task.capitalize()} task, control experiments ({metric}; corrected resampled t-test, "
                           f"unadjusted).", f"tabS5{lab}", landscape=True, size="\\scriptsize", group_rule=1))

sh = rd("cv21/cv21_recency_shares.csv")
sh["mo"] = sh.model.map(morder)
sh = sh.sort_values(["task", "level", "mo"], kind="stable")
QTY = {"restore_recency": "removed", "restore_recency_window": "removed", "only_recency": "reproduced",
       "keep_last_invoice": "remaining", "random_invoice_loss": "relative loss"}
rows = [[r.task, f"$p = {r.level:g}$", mk(r.model), r.control.replace("_", " "), QTY[r.control], n(r.D1_drop),
         n(r.numerator), f"{r.share*100:.0f} [{r.ci95_lo*100:.0f}, {r.ci95_hi*100:.0f}]".replace("-", "$-$")]
        for _, r in sh.iterrows()]
parts.append(longtable("llllllrl", ["Task", "D1 severity", "Model", "Control", "Quantity", "D1 drop", "Numerator",
                                    "Share of D1 drop \\% [95\\% CI]"], rows,
                       "Shares of the fragmentation loss in the control experiments, with the same definitions as main "
                       "Table 8 (ratio of mean paired differences; delta-method interval). D1 drop = clean $-$ D1 raw. "
                       "\\emph{Removed} (restore recency, restore recency window): numerator = control $-$ D1 raw, the "
                       "part of the loss removed by putting the clean features back. \\emph{Reproduced} (only recency): "
                       "numerator = clean $-$ control, the part of the loss caused by the fragmented recency alone. "
                       "\\emph{Remaining} (keep last invoice): numerator = clean $-$ control, the loss that remains when "
                       "recency is kept but the rest of the history is lost. \\emph{Relative loss} (random invoice loss): "
                       "numerator = clean $-$ control, the loss from removing the same number of lines as random whole "
                       "invoices, relative to the D1 loss.", "tabS5c", size="\\scriptsize", group_rule=1))

fp = rd("cv21/cv21_footprint.csv")
fp["variant"] = fp["variant"].fillna("")
fp = fp.assign(o=fp.defect.map(dorder), po=fp.pipeline.map({"clean": 0, "raw": 1, "repaired": 2})).sort_values(["o", "level", "po"])
rows = [[cond(r.defect, r.level, r.pipeline, r.variant)] +
        [f"{r[c]*100:.1f}" for c in ["share_lines_lost", "share_customers_recency_changed",
                                    "share_customers_history_lost", "share_customers_monetary_changed"]]
        for _, r in fp.iterrows()]
parts.append(longtable("lrrrr", ["Condition", "Lines lost (\\%)", "Customers with recency changed (\\%)",
                                 "Customers with history lost (\\%)", "Customers with monetary changed (\\%)"], rows,
                       "Footprint of each condition and control on the observation-period data (averaged over seeds).",
                       "tabS5d", size="\\scriptsize"))

TITLE = ("The Predictive Value of Customer Data Consolidation: A Controlled Study of Identity Fragmentation and Data "
         "Repair in SME Retail")
doc = r"""\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}\usepackage{lmodern}
\usepackage[a4paper,margin=1.6cm]{geometry}
\usepackage{booktabs,longtable,pdflscape,graphicx,float,amsmath,xcolor,hyperref}
\hypersetup{colorlinks,linkcolor=black,urlcolor=blue}
\renewcommand{\tablename}{Table}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\figurename}{Figure}\renewcommand{\thefigure}{S\arabic{figure}}
\setlength{\LTcapwidth}{\linewidth}
\makeatletter\renewcommand{\@seccntformat}[1]{}\makeatother
\usepackage{caption}\captionsetup{font=footnotesize,labelfont=bf,justification=raggedright,singlelinecheck=false}
\begin{document}
\begin{center}
{\large\textbf{Supplementary Materials}}\\[4pt]
{\normalsize """ + TITLE + r"""}\\[6pt]
Laura Juhász and Szabolcs Szilágyi\\[2pt]
{\small Department of IT Systems and Networks, Faculty of Informatics, University of Debrecen, Hungary}
\end{center}
\noindent\small All values are computed from the final run of the experiment code (version 2.2.0, \url{https://github.com/laurajuhaszpke/sme-dq-ml}; doi:10.5281/zenodo.24659943). The complete result files, from which every table below was generated, are archived at doi:10.5281/zenodo.24660319. Defect codes: D1 fragmentation (customer keys), D2/D2s missing values (random/structured), D3/D3s duplicates (random/structured), D4 format drift (with price-only and date-only ablations), D5 small sample, D6 combined, D7 stale data; $p$ = severity. Models: LR logistic regression, RF random forest, GB gradient boosting, Ridge ridge regression (spend task).
\normalsize
\setcounter{tocdepth}{1}\tableofcontents\listoftables""" + ("\\listoffigures" if S1 else "") + r"""
"""
# custom numbering: use explicit tags
body = "\n\n".join(parts)
doc += body + "\n\\end{document}\n"
open(os.path.join(OUT, "supplementary.tex"), "w").write(doc)
print("written")
