"""Simulation of SME data-integration defects and their simple rule-based repairs.

Defect types (severity p = share of records, invoices or customers affected):
  D1  fragmentation      customer keys differ across three source systems
  D2  missing            random missing prices and quantities
  D2s missing_struct     missing values concentrated in some customers (one channel)
  D3  duplicates         random duplicated lines (faulty synchronization)
  D3s duplicates_struct  all invoices of some customers re-imported once
  D4  format_drift       prices in pence instead of pounds AND day/month swapped in dates
      format_price       D4 price component only (ablation)
      format_date        D4 date component only (ablation)
  D5  sample_size        fewer training customers (handled in the experiment loop)
  D6  combined           D1-D4 together;  combined_nofrag: D2-D4 together (ablation)
  D7  stale              the most recent days are missing from the analytics copy
      frag_sens          D1 with other channel splits / unmappable shares (sensitivity)
      repair_on_clean    all repairs applied to the clean data (false-change check)

Each injector takes clean lines and a numpy Generator. Injection order in D6: D1, D2, D3, D4.
Repair order: duplicates, format, missing values, keys.

Repairs that learn statistics across customers (product price quantiles and medians, the
invoice-date reference) use all lines by default (transductive cleaning of the whole customer
base, as an SME would clean its database). With `fit` (a boolean mask of lines), those
statistics are learned from the masked lines only (inductive repair, used per training fold).
"""
import zlib

import numpy as np
import pandas as pd

from .config import Config
from .data import Task

DEFECTS = ["fragmentation", "missing", "missing_struct", "duplicates", "duplicates_struct", "format_drift"]
ABLATION = ["format_price", "format_date"]
INDUCTIVE = ["missing", "missing_struct", "format_drift", "combined"]   # defects with learned repair statistics


def variant_name(split, unmappable) -> str:
    return "s" + "-".join(str(int(round(x * 100))) for x in split) + f"_u{unmappable:.2f}"


def parse_variant(v: str):
    s, u = v.split("_u")
    return tuple(int(x) / 100 for x in s[1:].split("-")), float(u)


# ---------------------------------------------------------------- D1 fragmentation
def inject_fragmentation(tx, p, rng, split=(0.5, 0.3, 0.2), unmappable=0.25):
    """Assign invoices to webshop/POS/ERP (`split`, default 50/30/20%); for a share p of customers,
    POS and ERP keys are written differently: formatting variants, or (share `unmappable` of the
    affected customers) unrelated internal IDs with no mapping."""
    t = tx.copy()
    inv = t["Invoice"].unique()
    silo_of_inv = pd.Series(rng.choice(3, size=len(inv), p=list(split)), index=inv)
    t["silo"] = t["Invoice"].map(silo_of_inv).values
    cust = t["CustomerID"].unique()
    chosen = rng.choice(cust, size=int(round(p * len(cust))), replace=False)
    affected = set(chosen)
    unmapped = set(chosen[rng.random(len(chosen)) < unmappable])   # array order, not set order: reproducible
    m = t["CustomerID"].isin(affected) & (t["silo"] > 0)
    new_ids = []
    for cid, silo in zip(t.loc[m, "CustomerID"], t.loc[m, "silo"]):
        if cid in unmapped:
            new_ids.append(f"N{900000 + zlib.crc32(f'{cid}-{silo}'.encode()) % 90000}")
        elif silo == 1:
            new_ids.append(f"CUST-{cid}")
        else:
            new_ids.append(f"{cid}.0 ")
    t.loc[m, "CustomerID"] = new_ids
    return t


def integrate_naive(t, master_ids):
    """Exact-match join on the customer key: unmatched lines are lost."""
    return t[t["CustomerID"].isin(master_ids)]


def repair_keys(t, master_ids):
    """Key normalization: extract the numeric identifier. Unmappable keys stay lost."""
    t = t.copy()
    digits = t["CustomerID"].str.extract(r"(\d+)")[0]
    t["CustomerID"] = digits.astype(float).astype("Int64").astype(str)
    return t[t["CustomerID"].isin(master_ids)]


# ---------------------------------------------------------------- D2 missing values
def inject_missing(tx, p, rng):
    t = tx.copy()
    t.loc[rng.random(len(t)) < p, "Price"] = np.nan
    t.loc[rng.random(len(t)) < p, "Quantity"] = np.nan
    return t


def _affected_customers(tx, p, rng):
    cust = tx["CustomerID"].unique()
    return set(rng.choice(cust, size=int(round(p * len(cust))), replace=False))


def inject_missing_struct(tx, p, rng, share=0.8):
    """For a share p of customers, `share` of their lines lose both price and quantity."""
    t = tx.copy()
    aff = _affected_customers(t, p, rng)
    m = t["CustomerID"].isin(aff).values & (rng.random(len(t)) < share)
    t.loc[m, ["Price", "Quantity"]] = np.nan
    return t


def repair_missing(t, fit=None):
    """Impute from the customer's usual value for the product, then the customer's, then the product's.

    The customer-level medians use the customer's own lines; the product medians and the global
    fallback are cross-customer statistics, learned from the `fit` lines when given. Each statistic
    is computed after the previous step (so it includes the values imputed so far), as in version 1."""
    t = t.copy()
    F = lambda: t if fit is None else t[fit]
    for keys in (["CustomerID", "StockCode"], ["CustomerID"]):
        t["Quantity"] = t["Quantity"].fillna(t.groupby(keys)["Quantity"].transform("median"))
    t["Quantity"] = t["Quantity"].fillna(t["StockCode"].map(F().groupby("StockCode")["Quantity"].median()))
    t["Price"] = t["Price"].fillna(t.groupby(["CustomerID", "StockCode"])["Price"].transform("median"))
    t["Price"] = t["Price"].fillna(t["StockCode"].map(F().groupby("StockCode")["Price"].median()))
    t["Quantity"] = t["Quantity"].fillna(F()["Quantity"].median())
    t["Price"] = t["Price"].fillna(F()["Price"].median())
    return t


# ---------------------------------------------------------------- D3 duplicates
def inject_duplicates(tx, p, rng):
    """A share p of lines duplicated; half exact copies, half shifted by 1-119 seconds."""
    dup = tx.sample(frac=p, random_state=int(rng.integers(1e9))).copy()
    if "_dup" in dup:
        dup["_dup"] = 1
    shift = rng.random(len(dup)) < 0.5
    dup.loc[shift, "InvoiceDate"] += pd.to_timedelta(rng.integers(1, 120, shift.sum()), unit="s")
    return pd.concat([tx, dup], ignore_index=True)


def repair_duplicates(t):
    return t.drop_duplicates(subset=["Invoice", "StockCode", "Quantity", "Price", "CustomerID"])


def inject_duplicates_struct(tx, p, rng):
    """All invoices of a share p of customers re-imported once; half get a new invoice number
    (prefix "R") and a timestamp shifted by 1-119 seconds."""
    aff = _affected_customers(tx, p, rng)
    dup = tx[tx["CustomerID"].isin(aff)].copy()
    if "_dup" in dup:
        dup["_dup"] = 1
    inv = dup["Invoice"].unique()
    renum = set(inv[rng.random(len(inv)) < 0.5])
    m = dup["Invoice"].isin(renum)
    dup.loc[m, "Invoice"] = "R" + dup.loc[m, "Invoice"]
    shift_s = pd.Series(rng.integers(1, 120, len(inv)), index=inv)
    dup.loc[m, "InvoiceDate"] += pd.to_timedelta(dup.loc[m, "Invoice"].str[1:].map(shift_s).values, unit="s")
    return pd.concat([tx, dup], ignore_index=True)


def repair_near_duplicates(t, window_s=300):
    """Same customer, product, quantity and price within `window_s` seconds = one purchase."""
    key = ["CustomerID", "StockCode", "Quantity", "Price"]
    s = t.sort_values(key + ["InvoiceDate"])
    same = (s[key] == s[key].shift()).all(axis=1)
    close = s["InvoiceDate"].diff().dt.total_seconds().le(window_s)
    return s[~(same & close)].sort_index()


# ---------------------------------------------------------------- D4 format drift
def inject_format_price(tx, p, rng):
    """A share p of lines priced in pence instead of pounds (x100)."""
    t = tx.copy()
    t.loc[rng.random(len(t)) < p, "Price"] *= 100
    return t


def inject_format_date(tx, p, rng):
    """A share p of invoices with day and month swapped (only where the day is 12 or less)."""
    t = tx.copy()
    inv = t["Invoice"].unique()
    swap_inv = set(inv[rng.random(len(inv)) < p])
    d = t["InvoiceDate"]
    can = t["Invoice"].isin(swap_inv) & (d.dt.day <= 12) & (d.dt.day != d.dt.month)
    t.loc[can, "InvoiceDate"] = pd.to_datetime(dict(
        year=d[can].dt.year, month=d[can].dt.day, day=d[can].dt.month,
        hour=d[can].dt.hour, minute=d[can].dt.minute))
    return t


def inject_format_drift(tx, p, rng):
    """Both D4 components: prices in pence, then swapped dates."""
    return inject_format_date(inject_format_price(tx, p, rng), p, rng)


def repair_format_price(t, fit=None):
    """Prices above 15x the product's 25th-percentile price are divided by 100."""
    t = t.copy()
    f = t if fit is None else t[fit]
    q25 = f.groupby("StockCode")["Price"].quantile(0.25)
    ref = t["StockCode"].map(q25)
    t.loc[t["Price"] > 15 * ref, "Price"] /= 100
    return t


def date_reference(t, fit=None, window=301, min_periods=25):
    """Reference date per invoice: the median date of the `window` invoices around it in invoice-number
    order (invoices are numbered sequentially). With `fit`, only invoices with fit lines are used as
    neighbours, and other invoices take the reference of the nearest fit invoice number."""
    inv = t.groupby("Invoice")["InvoiceDate"].min().reset_index()
    inv["num"] = inv["Invoice"].str.extract(r"(\d+)")[0].astype(float)
    inv = inv.sort_values("num")
    src = inv if fit is None else inv[inv["Invoice"].isin(set(t.loc[fit, "Invoice"]))]
    ts = src["InvoiceDate"].astype("datetime64[ns]").astype("int64")     # resolution-independent
    ref = pd.to_datetime(ts.rolling(window, center=True, min_periods=min_periods).median(), unit="ns")
    if fit is None:
        inv["ref"] = ref.values
    else:
        r = pd.DataFrame({"num": src["num"].values, "ref": ref.values}).dropna().sort_values("num")
        inv = pd.merge_asof(inv, r, on="num", direction="nearest")
    return inv


def repair_format_date(t, fit=None, max_gap_days=20):
    """Invoice dates more than `max_gap_days` from their reference date (see `date_reference`), with a
    day of 12 or less, are swapped back if the swapped date is closer to the reference. The whole
    invoice is shifted. Lines that end up after the cutoff fall out of the observation window."""
    t = t.copy()
    inv = date_reference(t, fit)
    d, ref = inv["InvoiceDate"], inv["ref"]
    cand = ((d - ref).abs() > pd.Timedelta(days=max_gap_days)) & (d.dt.day <= 12)
    swapped = pd.to_datetime(dict(year=d.dt.year, month=d.dt.day.where(cand, d.dt.month),
                                  day=d.dt.month.where(cand, d.dt.day), hour=d.dt.hour,
                                  minute=d.dt.minute, second=d.dt.second), errors="coerce")
    better = cand & ((swapped - ref).abs() < (d - ref).abs())
    fix = dict(zip(inv.loc[better, "Invoice"], (swapped - d)[better]))
    if fix:
        delta = t["Invoice"].map(fix)
        t.loc[delta.notna(), "InvoiceDate"] += delta[delta.notna()]
    return t


def repair_format_drift(t, fit=None):
    """Both D4 repairs: prices, then dates."""
    return repair_format_date(repair_format_price(t, fit), fit)


# ---------------------------------------------------------------- one experimental condition
def condition_rng(seed: int, defect: str, level: float) -> np.random.Generator:
    """Deterministic random generator for one (seed, defect, level) combination."""
    return np.random.default_rng([seed, zlib.crc32(f"{defect}-{level}".encode())])


def rng_for(seed: int, defect: str, level: float) -> np.random.Generator:
    """As `condition_rng`; the D1 sensitivity grid reuses the D1 stream, so every variant affects the
    same customers and invoices and differs only in its parameters (a paired comparison)."""
    return condition_rng(seed, "fragmentation" if defect == "frag_sens" else defect, level)


def make_lines(lines: pd.DataFrame, master: set, cfg: Config, defect: str, level: float, pipeline: str, rng,
               end: pd.Timestamp = None, variant: str = None, fit=None) -> pd.DataFrame:
    """Lines for one condition: defect injected into clean `lines`, then raw handling or repair.

    pipeline: "clean", "raw", "repaired" (transductive repair) or "repaired_ind" (repair statistics
    learned from the lines selected by the boolean mask `fit`). `end` is the cutoff (used by D7).
    """
    t = lines
    if defect == "clean" or (level == 0 and defect != "repair_on_clean"):
        return t
    if defect == "stale":
        return t[t["InvoiceDate"] < end - pd.Timedelta(days=int(level))]
    if defect == "repair_on_clean":
        t = repair_near_duplicates(repair_duplicates(t), cfg.near_duplicate_window_s)
        return repair_keys(repair_missing(repair_format_drift(t)), master)
    split, unm = cfg.frag_split, cfg.frag_unmappable
    if defect == "frag_sens":
        split, unm = parse_variant(variant)
    if defect in ("fragmentation", "frag_sens", "combined"):
        t = inject_fragmentation(t, level, rng, split, unm)
    if defect in ("missing", "combined", "combined_nofrag"):
        t = inject_missing(t, level, rng)
    if defect == "missing_struct":
        t = inject_missing_struct(t, level, rng, cfg.struct_share)
    if defect in ("duplicates", "combined", "combined_nofrag"):
        t = inject_duplicates(t, level, rng)
    if defect == "duplicates_struct":
        t = inject_duplicates_struct(t, level, rng)
    if defect in ("format_drift", "combined", "combined_nofrag"):
        t = inject_format_drift(t, level, rng)
    if defect == "format_price":
        t = inject_format_price(t, level, rng)
    if defect == "format_date":
        t = inject_format_date(t, level, rng)
    if pipeline == "injected":          # defect only, before any handling (used by the diagnostics)
        return t
    return handle_lines(t, master, cfg, defect, pipeline, fit)


def handle_lines(t: pd.DataFrame, master: set, cfg: Config, defect: str, pipeline: str, fit=None) -> pd.DataFrame:
    """Raw handling (exact-key integration) or repair of lines into which `defect` was injected.

    Separated from the injection in version 2.1 so that the temporal design can repair each training
    snapshot with statistics from that snapshot only (availability-correct snapshots)."""
    keyed = defect in ("fragmentation", "frag_sens", "combined")
    if pipeline in ("repaired", "repaired_ind"):
        f = None if pipeline == "repaired" else fit(t)
        if defect in ("duplicates", "combined", "combined_nofrag"):
            t = repair_duplicates(t)
            f = None if f is None else fit(t)
        if defect == "duplicates_struct":
            t = repair_near_duplicates(t, cfg.near_duplicate_window_s)
        if defect in ("format_drift", "combined", "combined_nofrag"):
            t = repair_format_drift(t, f)
        if defect == "format_price":
            t = repair_format_price(t, f)
        if defect == "format_date":
            t = repair_format_date(t, f)
        if defect in ("missing", "missing_struct", "combined", "combined_nofrag"):
            t = repair_missing(t, f)
        if keyed:
            t = repair_keys(t, master)
    elif keyed:
        t = integrate_naive(t, master)
    return t

def make_condition(task: Task, cfg: Config, defect: str, level: float, pipeline: str, rng,
                   variant: str = None, fit_customers: set = None) -> pd.DataFrame:
    """Observation-period lines of `task` for one condition (cross-validation design).

    For pipeline "repaired_ind", `fit_customers` are the (true) training customers whose lines
    provide the repair statistics."""
    fit = None
    if pipeline == "repaired_ind":
        fit = lambda x: x["_cid"].isin(fit_customers).values
    return make_lines(task.obs_clean, set(task.customers), cfg, defect, level, pipeline, rng,
                      end=task.cutoff, variant=variant, fit=fit)
