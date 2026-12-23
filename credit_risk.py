"""Core PD-model code: cleaning, features, models, metrics and the model tests."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "credit_risk_dataset.csv"
SEED = 42
GRADES = ["A", "B", "C", "D", "E", "F", "G"]
TARGET = "loan_status"
CAT = ["person_home_ownership", "loan_intent", "cb_person_default_on_file"]
NUM = ["person_age", "log_income", "person_emp_length", "emp_missing", "loan_amnt",
       "loan_percent_income", "cb_person_cred_hist_length"]
LABELS = {"person_age": "age", "log_income": "income", "person_emp_length": "employment length",
          "emp_missing": "employment length missing", "loan_amnt": "loan amount",
          "loan_percent_income": "loan-to-income ratio", "cb_person_cred_hist_length": "credit history length",
          "loan_int_rate": "interest rate", "loan_grade": "lender grade",
          "person_home_ownership": "home ownership", "loan_intent": "loan purpose",
          "cb_person_default_on_file": "previous default on file"}


def load_raw():
    return pd.read_csv(DATA)


def clean(df):
    """Guide section 3 steps 1-2. Returns the cleaned frame and a log of rows removed."""
    log = {"raw_rows": len(df)}
    df = df.drop_duplicates()
    log["duplicates_removed"] = log["raw_rows"] - len(df)
    n = len(df)
    df = df[(df["person_age"] <= 100) & (df["person_emp_length"].fillna(0) <= 60)]
    log["impossible_removed"] = n - len(df)
    log["clean_rows"] = len(df)
    return df.reset_index(drop=True), log


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """log income, employment-missing flag, and interest rate imputed with the median of its grade.
    The grade medians are learned on the training rows only."""

    def fit(self, X, y=None):
        self.grade_median_ = X.groupby("loan_grade")["loan_int_rate"].median().to_dict()
        self.rate_median_ = float(X["loan_int_rate"].median())
        self.emp_median_ = float(X["person_emp_length"].median())
        return self

    def transform(self, X):
        X = X.copy()
        X["log_income"] = np.log(X["person_income"])
        X["emp_missing"] = X["person_emp_length"].isna().astype(int)
        X["person_emp_length"] = X["person_emp_length"].fillna(self.emp_median_)
        if "loan_int_rate" in X:
            fill = X["loan_grade"].map(self.grade_median_).fillna(self.rate_median_)
            X["loan_int_rate"] = X["loan_int_rate"].fillna(fill)
        return X.drop(columns=["person_income"])


def make_pipeline(kind="gb", with_grade=True):
    num = NUM + (["loan_int_rate"] if with_grade else [])
    parts = [("num", StandardScaler() if kind == "lr" else "passthrough", num),
             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)]
    if with_grade:
        parts.append(("grade", OrdinalEncoder(categories=[GRADES]), ["loan_grade"]))
    model = (LogisticRegression(class_weight="balanced", max_iter=3000) if kind == "lr"
             else HistGradientBoostingClassifier(random_state=SEED))
    return Pipeline([("features", FeatureBuilder()),
                     ("prep", ColumnTransformer(parts)), ("model", model)])


def feature_names(pipe):
    return [n.split("__", 1)[1] for n in pipe.named_steps["prep"].get_feature_names_out()]


def split(df):
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def ks_stat(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def metrics(y, p):
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p), "ks": ks_stat(y, p)}


def psi(expected, actual, bins=10):
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def best_threshold(y, p, fn_cost=5.0, fp_cost=1.0):
    """Threshold that minimises expected cost (missed default = 5x a rejected good loan)."""
    grid = np.round(np.arange(0.02, 0.98, 0.01), 2)
    y = np.asarray(y)
    cost = [fn_cost * np.sum((p < t) & (y == 1)) + fp_cost * np.sum((p >= t) & (y == 0)) for t in grid]
    i = int(np.argmin(cost))
    return float(grid[i]), float(cost[i]), grid, np.array(cost)
