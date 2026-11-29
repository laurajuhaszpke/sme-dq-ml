"""Models compared in the experiment. Hyperparameters of the fixed models are identical in all conditions."""
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .config import Config

AUTOML = "AutoML (FLAML)"
DUMMY = "Dummy (prior)"
RECENCY = "Recency only"
GB_SCALED = "Gradient Boosting (scaled)"
FIXED_MODELS = ["Logistic Regression", "Random Forest", "Gradient Boosting"]
BASELINES = [DUMMY, RECENCY]
MODEL_NAMES = BASELINES + FIXED_MODELS + [AUTOML]
SPEND_MEAN = "Mean (spend)"
SPEND_RECENCY = "Recency only"
SPEND_MODELS = ["Linear Regression (ridge)", "Random Forest", "Gradient Boosting"]


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def recency_column(X):
    """Only the recency feature (days since the last purchase)."""
    return X[["recency_days"]]


def make_models(seed: int, cfg: Config) -> dict:
    """The two baselines and the three fixed models (fresh, unfitted instances).

    "Recency only" is logistic regression on days since the last purchase: the simple heuristic
    an SME could apply without any model, and a check of how much the other features add."""
    return {
        DUMMY: DummyClassifier(strategy="prior"),
        RECENCY: make_pipeline(FunctionTransformer(recency_column), SimpleImputer(strategy="median"),
                               FunctionTransformer(signed_log), StandardScaler(), LogisticRegression(max_iter=2000)),
        "Logistic Regression": make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(signed_log),
                                             StandardScaler(), LogisticRegression(max_iter=2000)),
        "Random Forest": make_pipeline(SimpleImputer(strategy="median"),
                                       RandomForestClassifier(n_estimators=cfg.n_trees, min_samples_leaf=5,
                                                              n_jobs=-1, random_state=seed)),
        "Gradient Boosting": LGBMClassifier(n_estimators=cfg.n_trees, learning_rate=0.05, num_leaves=15,
                                            min_child_samples=40, reg_lambda=1.0, subsample=0.8, subsample_freq=1,
                                            colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=-1),
    }


def make_spend_models(seed: int, cfg: Config) -> dict:
    """Regressors for the second downstream task (version 2.1): log(1 + spend in the next 90 days).
    Same preprocessing and hyperparameters as the corresponding classifiers."""
    from lightgbm import LGBMRegressor
    from sklearn.dummy import DummyRegressor
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    return {
        SPEND_MEAN: DummyRegressor(strategy="mean"),
        SPEND_RECENCY: make_pipeline(FunctionTransformer(recency_column), SimpleImputer(strategy="median"),
                                     FunctionTransformer(signed_log), StandardScaler(), Ridge(alpha=1.0)),
        "Linear Regression (ridge)": make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(signed_log),
                                                   StandardScaler(), Ridge(alpha=1.0)),
        "Random Forest": make_pipeline(SimpleImputer(strategy="median"),
                                       RandomForestRegressor(n_estimators=cfg.n_trees, min_samples_leaf=5,
                                                             n_jobs=-1, random_state=seed)),
        "Gradient Boosting": LGBMRegressor(n_estimators=cfg.n_trees, learning_rate=0.05, num_leaves=15,
                                           min_child_samples=40, reg_lambda=1.0, subsample=0.8, subsample_freq=1,
                                           colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=-1),
    }


def make_scaled_gb(n_train: int, seed: int, cfg: Config) -> LGBMClassifier:
    """Gradient boosting whose minimum leaf size scales with the training set (1% of rows, at least 5),
    as a check that the D5 (sample size) result is not caused by a leaf size tuned for the full data."""
    return LGBMClassifier(n_estimators=cfg.n_trees, learning_rate=0.05, num_leaves=15,
                          min_child_samples=max(5, int(round(0.01 * n_train))), reg_lambda=1.0, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=-1)


class FLAMLClassifier(BaseEstimator, ClassifierMixin):
    """FLAML AutoML (Wang et al., MLSys 2021) wrapped as a scikit-learn classifier.

    Searches LightGBM, random forest, extra trees and L1-regularized logistic regression,
    selecting by ROC-AUC in 3-fold CV on the training data only, within `seconds`.
    The selected model type is stored in `best_`. With `groups` (version 2.1), the internal folds
    are grouped (all rows of one customer in the same fold), which matters when several snapshots
    of the same customers are stacked in the training data.
    """

    def __init__(self, seconds: int = 20, seed: int = 0):
        self.seconds = seconds
        self.seed = seed

    def fit(self, X, y, groups=None):
        from flaml import AutoML
        self.automl_ = AutoML()
        extra = {} if groups is None else {"split_type": "group", "groups": np.asarray(groups)}
        self.automl_.fit(X_train=X, y_train=y, task="classification", metric="roc_auc",
                         time_budget=self.seconds, estimator_list=["lgbm", "rf", "extra_tree", "lrl1"],
                         eval_method="cv", n_splits=3, seed=self.seed, n_jobs=-1, verbose=0, **extra)
        self.classes_ = self.automl_.classes_
        self.best_ = self.automl_.best_estimator
        return self

    def predict_proba(self, X):
        return self.automl_.predict_proba(X)
