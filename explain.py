"""SHAP explanations grouped back to the original columns, and the top factors given to the LLM."""
import numpy as np
import pandas as pd
import shap
import credit_risk as cr
from genai import fmt_money

EXCLUDE = {"person_age"}      # protected attribute: never offered to the LLM as a reason


def group_of(name):
    for c in cr.CAT:
        if name.startswith(c + "_"):
            return c
    return "loan_grade" if name == "loan_grade" else name


def shap_matrix(pipe, X, background, evals_per_feature=12, seed=0):
    """SHAP values (probability scale) of the final model, one column per transformed feature."""
    prep, model = pipe[:-1], pipe[-1]
    Z, B = prep.transform(X), prep.transform(background)
    f = lambda z: model.predict_proba(z)[:, 1]
    ex = shap.Explainer(f, B, algorithm="permutation", seed=seed)
    return ex(Z, max_evals=evals_per_feature * Z.shape[1]).values


def grouped(sv, names):
    """Sum one-hot columns back into their original feature -> DataFrame (rows x original features)."""
    g = pd.DataFrame(sv, columns=names)
    return g.T.groupby([group_of(n) for n in names]).sum().T


def display_value(col, raw):
    if col == "log_income":
        return fmt_money(raw["person_income"])
    if col == "loan_amnt":
        return fmt_money(raw["loan_amnt"])
    if col == "loan_percent_income":
        return f"{raw['loan_percent_income']:.2f}"
    if col == "loan_int_rate":
        return "not reported" if pd.isna(raw["loan_int_rate"]) else f"{raw['loan_int_rate']:.1f}%"
    if col == "person_emp_length":
        return "not reported" if pd.isna(raw["person_emp_length"]) else f"{raw['person_emp_length']:g} years"
    if col == "emp_missing":
        return "yes" if pd.isna(raw["person_emp_length"]) else "no"
    if col == "cb_person_cred_hist_length":
        return f"{raw['cb_person_cred_hist_length']} years"
    if col == "cb_person_default_on_file":
        return "yes" if raw[col] == "Y" else "no"
    if col == "loan_intent":
        return {"DEBTCONSOLIDATION": "debt consolidation", "HOMEIMPROVEMENT": "home improvement"}.get(raw[col], str(raw[col]).lower())
    return str(raw[col]).lower() if col != "loan_grade" else str(raw[col])


def top_factors(grow, raw, k=5):
    """grow: grouped SHAP row (Series); raw: original applicant row. Returns k factors, age excluded."""
    g = grow.drop(labels=[c for c in EXCLUDE if c in grow.index]).drop(labels=["emp_missing"], errors="ignore")
    top = g.reindex(g.abs().sort_values(ascending=False).index)[:k]
    return [{"name": cr.LABELS[c], "value": display_value(c, raw), "direction": "raises risk" if v > 0 else "lowers risk",
             "shap": float(v)} for c, v in top.items()]
