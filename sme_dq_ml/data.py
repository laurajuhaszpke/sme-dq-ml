"""Loading the Online Retail II dataset, cleaning it, and defining the churn prediction task."""
import os
import urllib.request
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config

DATA_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
COLUMNS = ["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price", "CustomerID", "Country"]


def load_online_retail(data_dir: str = "data") -> pd.DataFrame:
    """Download (once) and read the UCI Online Retail II dataset (Chen 2012, doi:10.24432/C5CG6D).

    The Excel file is cached as a pickle after the first read. If the download is blocked,
    place `online_retail_II.xlsx` in `data_dir` manually.
    """
    os.makedirs(data_dir, exist_ok=True)
    cache = os.path.join(data_dir, "online_retail_II.pkl")
    xlsx = os.path.join(data_dir, "online_retail_II.xlsx")
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    if not os.path.exists(xlsx):
        zpath = os.path.join(data_dir, "online_retail_II.zip")
        print("Downloading Online Retail II (about 45 MB)...")
        urllib.request.urlretrieve(DATA_URL, zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(data_dir)
    print("Reading Excel file (a few minutes the first time)...")
    sheets = pd.read_excel(xlsx, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
    df = pd.concat(sheets.values(), ignore_index=True)
    df.to_pickle(cache)
    return df


# hidden columns that travel with every line so that defects and repairs can be checked against
# the truth; features and repairs never read them
TRUTH_COLUMNS = ["_rid", "_cid", "_dup"]


def base_clean(df: pd.DataFrame, steps: list = None) -> pd.DataFrame:
    """Reference ("clean, centralized") data: real product sales to identified customers.

    Removes lines without a customer ID, cancelled invoices (prefix "C"), non-positive quantity
    or price, non-product lines (real products have a five-digit stock code, optionally followed
    by a letter), and exact duplicate lines. If `steps` is a list, the number of lines and
    customers after each step is appended to it.
    """
    def log(name, x):
        if steps is not None:
            cid = x["Customer ID"] if "Customer ID" in x else x["CustomerID"]
            steps.append({"step": name, "lines": int(len(x)), "customers": int(cid.nunique())})
    log("raw data", df)
    d = df.rename(columns={"Customer ID": "CustomerID"}).dropna(subset=["CustomerID"]).copy()
    log("customer ID present", d)
    d["Invoice"] = d["Invoice"].astype(str)
    d = d[~d["Invoice"].str.startswith("C")]
    log("not a cancellation", d)
    d = d[(d["Quantity"] > 0) & (d["Price"] > 0)]
    log("positive quantity and price", d)
    d = d[d["StockCode"].astype(str).str.match(r"^\d{5}")]
    log("product line (5-digit stock code)", d)
    d["CustomerID"] = d["CustomerID"].astype(float).astype(int).astype(str)
    d["StockCode"] = d["StockCode"].astype(str)
    # fixed nanosecond resolution: pandas >= 3 reads Excel dates as microseconds by default
    d["InvoiceDate"] = pd.to_datetime(d["InvoiceDate"]).astype("datetime64[ns]")
    d = d.drop_duplicates()
    log("exact duplicates removed", d)
    d = d[COLUMNS].reset_index(drop=True)
    d["_rid"] = np.arange(len(d))          # line identity
    d["_cid"] = d["CustomerID"]            # true customer
    d["_dup"] = 0                          # 1 = an injected duplicate
    return d


@dataclass
class Task:
    """The prediction task at one cutoff, built from the clean data."""
    clean: pd.DataFrame          # all clean transaction lines
    obs_clean: pd.DataFrame      # clean lines before the cutoff (feature source)
    customers: np.ndarray        # customers with at least one purchase before the cutoff
    labels: pd.Series            # 1 = no purchase within the horizon (from clean data)
    cutoff: pd.Timestamp
    active: pd.Series = None     # True = a purchase within `active_days` before the cutoff

    @property
    def y(self) -> np.ndarray:
        return self.labels.loc[self.customers].values

    @property
    def is_active(self) -> np.ndarray:
        return self.active.loc[self.customers].values


def build_task(clean: pd.DataFrame, cfg: Config, cutoff: str = None, horizon_days: int = None) -> Task:
    """Split at the cutoff and label the target. Labels always come from clean future data.

    The target is 90-day purchase inactivity (an operational proxy for churn in a
    non-contractual setting): 1 if the customer makes no purchase within the horizon.
    """
    cutoff = pd.Timestamp(cutoff or cfg.cutoff_date)
    horizon = horizon_days or cfg.horizon_days
    horizon_end = cutoff + pd.Timedelta(days=horizon)
    if horizon_end > clean["InvoiceDate"].max() + pd.Timedelta(days=1):
        raise ValueError(f"label window {cutoff.date()} + {horizon} days is not closed in the data")
    obs = clean[clean["InvoiceDate"] < cutoff].reset_index(drop=True)
    future = clean[(clean["InvoiceDate"] >= cutoff) & (clean["InvoiceDate"] < horizon_end)]
    customers = np.sort(obs["CustomerID"].unique())
    active_buyers = set(future["CustomerID"].unique())
    labels = pd.Series([0 if c in active_buyers else 1 for c in customers], index=customers, name="target")
    last = obs.groupby("CustomerID")["InvoiceDate"].max()
    active = (cutoff - last).dt.days.le(cfg.active_days).reindex(customers)
    return Task(clean=clean, obs_clean=obs, customers=customers, labels=labels, cutoff=cutoff, active=active)
