"""Supplementary diagnostic (reviewer request): spend ranking among customers with positive future spend.

Uses the saved held-out predictions of the temporal design; no model is refitted. The spend target of
customers with no purchase in the 90 days is zero for 57.2% of customers, so the overall Spearman
correlation mixes purchase occurrence with amounts. Here the correlation is computed only among
customers with positive 90-day spend, with the same customer x realization bootstrap as the main design.

    python positive_spend.py <results_dir>/temporal  [B]
"""
import os
import sys

import numpy as np
import pandas as pd

from sme_dq_ml.analysis import holm
from sme_dq_ml.v21 import SPEND, load_predictions21
from sme_dq_ml.v21_analysis import Boot21, label

out = sys.argv[1]
B = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
meta, preds = load_predictions21(out)
spend = meta["spend"]
m = {k: v for k, v in meta.items() if not k.startswith("cohort_")}
m["cohort_all"] = np.ones(len(spend), bool)
m["cohort_positive"] = spend > 0
bs = Boot21(m, {k: v for k, v in preds.items() if k[4] == SPEND}, B)

conds = sorted({(k[1], k[2], k[3]) for k in preds if k[4] == SPEND})
models = sorted({k[5] for k in preds if k[4] == SPEND and not k[5].startswith("Mean")})
clean = ("clean", 0.0, "clean")
rows = []
for cohort in ("all", "positive"):
    for model in models:
        base = bs.metric(clean, SPEND, model, 0, cohort)
        rows.append({"cohort": cohort, "model": model, "contrast": "clean value", "A": "clean", "B": "",
                     "estimate": base[:, 0].mean(), "n_customers": int(bs.cohorts[cohort].sum())})
        for c in conds:
            if c == clean or c[2] != "raw":
                continue
            for kind, a, b in (("drop", clean, c), ("repair gain", (c[0], c[1], "repaired"), c)):
                if a not in conds:
                    continue
                r = bs.contrast((a, SPEND, model, 0, cohort), (b, SPEND, model, 0, cohort))
                if r is None:
                    continue
                rows.append({"cohort": cohort, "model": model, "contrast": kind, "A": label(a), "B": label(b),
                             "n_customers": int(bs.cohorts[cohort].sum()), **r})
res = pd.DataFrame(rows)
res["p_holm"] = np.nan
for coh, g in res[res.contrast != "clean value"].groupby("cohort"):
    res.loc[g.index, "p_holm"] = holm(g["p"].values)
dest = os.path.join(out, "positive_spend_contrasts.csv")
res.to_csv(dest, index=False)
print("written", dest, len(res))
