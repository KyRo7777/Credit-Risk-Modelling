"""EDA, WoE/IV and every number the guide quotes in sections 2-4 and 6. Importable by analysis.py."""
import numpy as np
import pandas as pd
import credit_risk as cr

LTI_BINS = [-0.001, 0.10, 0.20, 0.30, 0.40, 1.0]
LTI_LABELS = ["<=10%", "10-20%", "20-30%", "30-40%", ">40%"]
AGE_BINS = [19, 25, 30, 35, 40, 50, 100]
AGE_LABELS = ["20-25", "26-30", "31-35", "36-40", "41-50", "51+"]


def add_bands(df):
    d = df.copy()
    d["lti_band"] = pd.cut(d["loan_percent_income"], LTI_BINS, labels=LTI_LABELS)
    d["income_quintile"] = pd.qcut(d["person_income"], 5, labels=["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"])
    d["age_band"] = pd.cut(d["person_age"], AGE_BINS, labels=AGE_LABELS)
    return d


def rate_by(d, col):
    g = d.groupby(col, observed=True)["loan_status"].agg(["mean", "size"])
    g.columns = ["default_rate", "loans"]
    return g


def woe_iv(d, col):
    t = d.groupby(col, observed=True)["loan_status"].agg(bad="sum", n="size")
    t["good"] = t["n"] - t["bad"]
    pg, pb = (t["good"] / t["good"].sum()).clip(lower=1e-6), (t["bad"] / t["bad"].sum()).clip(lower=1e-6)
    t["woe"] = np.log(pg / pb)
    return t, float(((pg - pb) * t["woe"]).sum())


def iv_table(d):
    x = d.copy()
    x["rate_band"] = pd.qcut(x["loan_int_rate"], 10, duplicates="drop")
    x["emp_band"] = pd.cut(x["person_emp_length"], [-1, 1, 3, 5, 8, 60])
    x["hist_band"] = pd.cut(x["cb_person_cred_hist_length"], [0, 3, 5, 8, 12, 40])
    x["amount_band"] = pd.qcut(x["loan_amnt"], 5)
    cols = {"loan_grade": "lender grade", "rate_band": "interest rate", "lti_band": "loan-to-income ratio",
            "income_quintile": "income", "person_home_ownership": "home ownership", "loan_intent": "loan purpose",
            "cb_person_default_on_file": "previous default", "amount_band": "loan amount", "emp_band": "employment length",
            "age_band": "age", "hist_band": "credit history length"}
    rows = [{"feature": v, "iv": woe_iv(x, c)[1]} for c, v in cols.items()]
    out = pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)
    out["strength"] = pd.cut(out["iv"], [-1, 0.02, 0.1, 0.3, 0.5, 99], labels=["useless", "weak", "medium", "strong", "very strong (suspect)"])
    return out


class Checks:
    """Collects 'guide says X, we computed Y' rows with a match / close / differ verdict."""

    def __init__(self):
        self.rows = []

    def add(self, section, claim, guide, got, dec=1, close=None):
        diff = abs(round(got, dec) - guide)
        close = close if close is not None else 10 ** -dec * 10
        status = "match" if diff < 1e-9 else ("close" if abs(got - guide) <= close else "differ")
        self.rows.append({"section": section, "claim": claim, "guide": guide, "computed": round(got, dec + 1), "status": status})

    def frame(self):
        return pd.DataFrame(self.rows)

    def counts(self):
        return self.frame()["status"].value_counts().reindex(["match", "close", "differ"]).fillna(0).astype(int).to_dict()


def eda_checks(raw, d, log, ck):
    """Numbers quoted in guide sections 2, 3, 4 and 6 (not the model table)."""
    ck.add("2 Dataset", "rows", 32581, len(raw), 0, 0)
    ck.add("2 Dataset", "columns", 12, raw.shape[1], 0, 0)
    ck.add("2 Dataset", "rows with age over 100", 5, int((raw.person_age > 100).sum()), 0, 0)
    ck.add("2 Dataset", "maximum age", 144, raw.person_age.max(), 0, 0)
    ck.add("2 Dataset", "rows with employment length over 60", 2, int((raw.person_emp_length > 60).sum()), 0, 0)
    ck.add("2 Dataset", "employment length missing %", 2.7, 100 * raw.person_emp_length.isna().mean())
    ck.add("2 Dataset", "interest rate missing %", 9.6, 100 * raw.loan_int_rate.isna().mean())
    ck.add("2 Dataset", "default rate raw %", 21.8, 100 * raw.loan_status.mean())
    ck.add("2 Dataset", "income minimum", 4000, raw.person_income.min(), 0, 0)
    ck.add("2 Dataset", "income maximum", 6000000, raw.person_income.max(), 0, 0)
    ck.add("2 Dataset", "loan amount minimum", 500, raw.loan_amnt.min(), 0, 0)
    ck.add("2 Dataset", "loan amount maximum", 35000, raw.loan_amnt.max(), 0, 0)
    ck.add("3 Cleaning", "exact duplicates removed", 165, log["duplicates_removed"], 0, 0)
    ck.add("3 Cleaning", "impossible age / employment rows removed", 7, log["impossible_removed"], 0, 0)
    ck.add("3 Cleaning", "rows after cleaning", 32409, log["clean_rows"], 0, 0)
    ck.add("3 Cleaning", "minimum interest rate in grades C-E", 6.0, float(raw[raw.loan_grade.isin(list("CDE"))].loan_int_rate.min()), 1, 0.05)
    ck.add("6 Observations", "default rate after cleaning %", 21.9, 100 * d.loan_status.mean())
    g = rate_by(d, "loan_grade")["default_rate"] * 100
    for k, v in zip("ABCDEFG", [10, 16, 21, 59, 65, 71, 98]):
        ck.add("6 Observations", f"default rate grade {k} %", v, g[k], 0, 1.0)
    b = rate_by(d, "lti_band")["default_rate"] * 100
    for k, v in [("<=10%", 12), ("20-30%", 22), ("30-40%", 69), (">40%", 74)]:
        ck.add("6 Observations", f"default rate loan-to-income {k} %", v, b[k], 0, 1.0)
    q = rate_by(d, "income_quintile")["default_rate"] * 100
    ck.add("6 Observations", "default rate lowest income quintile %", 43, q.iloc[0], 0, 1.0)
    ck.add("6 Observations", "default rate highest income quintile %", 9, q.iloc[-1], 0, 1.0)
    ck.add("6 Observations", "income cut-off of lowest quintile ($k)", 35, d.person_income.quantile(0.2) / 1000, 0, 1.0)
    h = rate_by(d, "person_home_ownership")["default_rate"] * 100
    for k, v in [("RENT", 31.6), ("OTHER", 31.1), ("MORTGAGE", 12.6), ("OWN", 7.5)]:
        ck.add("6 Observations", f"default rate home ownership {k} %", v, h[k])
    p = rate_by(d, "cb_person_default_on_file")["default_rate"] * 100
    ck.add("6 Observations", "default rate with previous default %", 37.9, p["Y"])
    ck.add("6 Observations", "default rate without previous default %", 18.4, p["N"])
    i = rate_by(d, "loan_intent")["default_rate"] * 100
    for k, v in [("DEBTCONSOLIDATION", 28.7), ("MEDICAL", 26.8), ("HOMEIMPROVEMENT", 26.2), ("VENTURE", 14.9), ("EDUCATION", 17.3)]:
        ck.add("6 Observations", f"default rate purpose {k} %", v, i[k])
    a = rate_by(d, "age_band")["default_rate"] * 100
    ck.add("6 Observations", "lowest default rate across age bands % (guide: 21)", 21, a.min(), 0, 1.0)
    ck.add("6 Observations", "highest default rate across age bands % (guide: 26)", 26, a.max(), 0, 1.0)
