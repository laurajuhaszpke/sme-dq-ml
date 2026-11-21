"""Experiment configuration.

All parameters of the experiment live here, so that the full design can be read in one place.
`Config()` is the configuration used for the paper; `Config.quick()` is a small configuration
for checking that the pipeline runs (minutes instead of hours).

Two designs share these settings:
  cv        repeated stratified k-fold cross-validation at one cutoff (seeds x folds)
  temporal  models trained on earlier cutoffs whose labels are closed, tested at a later cutoff
"""
from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class Config:
    # ---------------------------------------------------------------- cross-validation design
    seeds: tuple = (0, 1, 2, 3, 4)            # independent repetitions (defect realization + folds)
    n_folds: int = 5                           # stratified k-fold cross-validation per seed
    levels: tuple = (0.0, 0.1, 0.2, 0.4)       # defect severity p (share of records/customers affected)
    train_fractions: tuple = (1.0, 0.5, 0.25, 0.10)   # D5: share of training customers kept
    stale_days: tuple = (14, 30, 60)           # D7: days before the cutoff missing from the analytics copy
    combined_level: float = 0.2                # D6: severity of the combined scenario
    cutoff_date: str = "2011-09-01"            # end of the observation period (CV design and temporal test)
    horizon_days: int = 90                     # target: no purchase within this many days after the cutoff
    n_trees: int = 300                         # trees in random forest and LightGBM
    automl_seconds: int = 20                   # time budget of one AutoML search
    automl_level: float = 0.4                  # severity at which AutoML is evaluated
    struct_share: float = 0.8                  # D2s: share of an affected customer's lines that lose their values
    top_share: float = 0.2                     # precision@top: share of customers ranked highest by risk
    near_duplicate_window_s: int = 300         # D3s repair: same purchase recorded twice within this window

    # ---------------------------------------------------------------- D1 fragmentation parameters
    frag_split: tuple = (0.5, 0.3, 0.2)        # share of invoices in webshop / point of sale / ERP
    frag_unmappable: float = 0.25              # share of affected customers whose keys cannot be mapped
    sensitivity_level: float = 0.4             # severity of the D1 sensitivity grid
    sens_splits: tuple = ((0.5, 0.3, 0.2), (0.7, 0.2, 0.1), (0.34, 0.33, 0.33))
    sens_unmappable: tuple = (0.0, 0.1, 0.25, 0.5, 0.75)
    inductive_level: float = 0.4               # severity of the inductive-repair comparison (D6 uses combined_level)

    # ---------------------------------------------------------------- temporal design
    train_cutoffs: tuple = ("2010-09-01", "2010-12-01", "2011-03-01", "2011-06-01")
    temporal_horizons: tuple = (90, 60)        # first = primary horizon
    n_realizations: int = 10                   # independent defect realizations (and model seeds)
    active_days: int = 365                     # active cohort: a purchase within this many days before the cutoff
    n_bootstrap: int = 2000                    # customer-level paired bootstrap resamples
    automl_long_seconds: tuple = (120, 300)    # longer AutoML budgets (sensitivity)
    n_realizations_long: int = 5               # realizations used for the longer AutoML budgets
    equivalence_margin: float = 0.005          # ROC-AUC margin for the equivalence check of repaired vs clean

    @classmethod
    def quick(cls) -> "Config":
        """A small configuration for a functional test (not for reporting results)."""
        return replace(cls(), seeds=(0, 1), n_folds=3, levels=(0.0, 0.2, 0.4), n_trees=150, automl_seconds=8,
                       sens_splits=((0.5, 0.3, 0.2), (0.7, 0.2, 0.1)), sens_unmappable=(0.0, 0.25),
                       n_realizations=2, n_bootstrap=200, automl_long_seconds=(15,), n_realizations_long=1)

    def to_dict(self) -> dict:
        return asdict(self)
