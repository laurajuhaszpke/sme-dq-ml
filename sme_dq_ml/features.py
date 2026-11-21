"""Customer-level behavioural features (RFM-based) computed from transaction lines."""
import numpy as np
import pandas as pd

FEATURES = ["recency_days", "frequency", "monetary", "avg_order_value", "n_products", "total_quantity",
            "tenure_days", "avg_gap_days", "revenue_last90", "orders_last90", "avg_unit_price", "is_uk"]


def build_features(tx: pd.DataFrame, customers: np.ndarray, cutoff: pd.Timestamp) -> pd.DataFrame:
    """One row per customer in `customers`, computed from lines before `cutoff`.

    The same function is applied to clean and defective data. Customers whose history was
    lost stay in the table with frequency 0 and missing values elsewhere. Missing line values
    are skipped by the sums, as in typical BI tools.
    """
    t = tx[tx["InvoiceDate"] < cutoff].copy()
    t["Revenue"] = t["Quantity"] * t["Price"]
    recent = t["InvoiceDate"] >= cutoff - pd.Timedelta(days=90)
    g = t.groupby("CustomerID")
    inv = t.groupby(["CustomerID", "Invoice"])["InvoiceDate"].min().reset_index()
    gaps = inv.sort_values("InvoiceDate").groupby("CustomerID")["InvoiceDate"].agg(
        lambda s: s.diff().dt.days.mean() if len(s) > 1 else np.nan)
    f = pd.DataFrame({
        "recency_days": (cutoff - g["InvoiceDate"].max()).dt.days,
        "frequency": g["Invoice"].nunique(),
        "monetary": g["Revenue"].sum(),
        "n_products": g["StockCode"].nunique(),
        "total_quantity": g["Quantity"].sum(),
        "tenure_days": (cutoff - g["InvoiceDate"].min()).dt.days,
        "avg_gap_days": gaps,
        "revenue_last90": t[recent].groupby("CustomerID")["Revenue"].sum(),
        "orders_last90": t[recent].groupby("CustomerID")["Invoice"].nunique(),
        "avg_unit_price": g["Price"].mean(),
        "is_uk": g["Country"].agg(lambda s: float((s == "United Kingdom").mean() > 0.5)),
    })
    f["avg_order_value"] = f["monetary"] / f["frequency"]
    f = f.reindex(customers)
    for c in ["frequency", "revenue_last90", "orders_last90"]:
        f[c] = f[c].fillna(0)
    return f[FEATURES]
