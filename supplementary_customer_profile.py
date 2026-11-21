"""Supplementary figure and table: distributions of recency and history length at the cutoff.

Run from the root of the sme-dq-ml folder (the dataset is read from, or downloaded to, data/):

    python supplementary_customer_profile.py
    python supplementary_customer_profile.py --data-dir data --out-dir results/supplementary

Writes:
    figS1_recency_history.png / .pdf     (a) recency, (b) history length, (c) invoices per customer,
                                         split by the 90-day inactivity label
    tableS1_customer_profile.csv / .xlsx quantiles of recency, history length and invoices, for all
                                         customers and the active cohort, by label
Uses the same cleaning, cutoff, labels and features as the experiment (clean data only).
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from sme_dq_ml.config import Config
from sme_dq_ml.data import base_clean, build_task, load_online_retail
from sme_dq_ml.features import build_features

COL = {"Inactive (label 1)": "#eb6834", "Active (label 0)": "#2a78d6"}


def profile(X: pd.DataFrame, y: np.ndarray, active: np.ndarray) -> pd.DataFrame:
    rows = []
    groups = {"All customers": np.ones(len(y), bool), "Active cohort": active}
    for gname, gm in groups.items():
        for lname, lm in [("all", np.ones(len(y), bool)), ("inactive (1)", y == 1), ("active (0)", y == 0)]:
            m = gm & lm
            for var, label in [("recency_days", "Recency (days)"), ("tenure_days", "History length (days)"),
                               ("frequency", "Invoices")]:
                v = X.loc[m, var].dropna()
                rows.append({"group": gname, "label": lname, "variable": label, "n": int(m.sum()),
                             "mean": v.mean(), "p10": v.quantile(0.10), "p25": v.quantile(0.25), "median": v.median(),
                             "p75": v.quantile(0.75), "p90": v.quantile(0.90), "max": v.max()})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default=os.path.join("results", "supplementary"))
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    cfg = Config()
    task = build_task(base_clean(load_online_retail(args.data_dir)), cfg)
    X = build_features(task.obs_clean, task.customers, task.cutoff)
    y, active = task.y, task.is_active.astype(bool)
    print(f"{len(y):,} customers at {task.cutoff.date()}; inactivity rate {y.mean():.1%}; "
          f"active cohort {active.sum():,} ({active.mean():.1%}), inactivity rate {y[active].mean():.1%}")

    tab = profile(X, y, active)
    tab.round(1).to_csv(os.path.join(args.out_dir, "tableS1_customer_profile.csv"), index=False)
    tab.round(1).to_excel(os.path.join(args.out_dir, "tableS1_customer_profile.xlsx"), index=False)
    print(tab[tab.label != "all"].round(0).to_string(index=False))

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    panels = [("recency_days", "Recency: days since last purchase", np.arange(0, X["recency_days"].max() + 15, 15), False),
              ("tenure_days", "History length: days since first purchase", np.arange(0, X["tenure_days"].max() + 15, 15), False),
              ("frequency", "Invoices per customer (log scale)", np.unique(np.round(np.logspace(0, np.log10(X["frequency"].max() + 1), 30))), True)]
    for ax, (var, title, bins, logx) in zip(axes, panels):
        for (name, color), m in zip(COL.items(), [y == 1, y == 0]):
            ax.hist(X.loc[m, var].dropna(), bins=bins, color=color, alpha=0.55, label=f"{name}, n = {m.sum():,}")
        if logx:
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylabel("Customers")
    axes[0].axvline(cfg.active_days, color="#52514e", ls="--", lw=1)
    axes[0].text(cfg.active_days + 8, axes[0].get_ylim()[1] * 0.92, "active cohort\nlimit (365 days)", fontsize=8, color="#52514e")
    for i, ax in enumerate(axes):
        ax.text(-0.12, 1.06, f"({'abc'[i]})", transform=ax.transAxes, fontweight="bold")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.out_dir, f"figS1_recency_history.{ext}"), dpi=300, bbox_inches="tight")
    print(f"Written to {args.out_dir}/")


if __name__ == "__main__":
    main()
