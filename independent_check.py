"""Independent check: csv module + numpy only (no pandas, no scikit-learn). Recomputes the cleaning counts,
default rates and the model metrics from raw files and compares them with what analysis.py wrote to reports/."""
import csv
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
REP = ROOT / "reports"
results = []


def ok(name, cond):
    results.append((name, bool(cond)))


def near(a, b, tol):
    return abs(a - b) <= tol


def auc(y, p):
    u, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def curve_points(y, p):
    o = np.argsort(-p, kind="mergesort"); ps, ys = p[o], y[o]
    ends = np.r_[np.where(np.diff(ps) != 0)[0], len(ps) - 1]
    tp = np.cumsum(ys)[ends]; fp = (ends + 1) - tp
    return tp, fp


def ks(y, p):
    tp, fp = curve_points(y, p)
    return float(np.max(tp / y.sum() - fp / (len(y) - y.sum())))


def avg_precision(y, p):
    tp, fp = curve_points(y, p)
    prec, rec = tp / (tp + fp), tp / y.sum()
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))


def read(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def main():
    raw = read(ROOT / "data" / "credit_risk_dataset.csv")
    ok("raw rows 32,581", len(raw) == 32581)
    seen, uniq = set(), []
    for r in raw:
        k = tuple(r.values())
        if k not in seen:
            seen.add(k); uniq.append(r)
    ok("duplicates removed 165", len(raw) - len(uniq) == 165)
    rows = [r for r in uniq if int(r["person_age"]) <= 100 and (r["person_emp_length"] == "" or float(r["person_emp_length"]) <= 60)]
    ok("impossible rows removed 7", len(uniq) - len(rows) == 7)
    ok("clean rows 32,409", len(rows) == 32409)
    y = np.array([int(r["loan_status"]) for r in rows])
    ok("default rate 21.87%", near(100 * y.mean(), 21.87, 0.01))

    def rate(pred):
        m = np.array([pred(r) for r in rows]); return 100 * y[m].mean(), int(m.sum())
    checks = {f"default rate grade {g} %": rate(lambda r, g=g: r["loan_grade"] == g)[0] for g in "ABCDEFG"}
    checks |= {f"default rate home ownership {h} %": rate(lambda r, h=h: r["person_home_ownership"] == h)[0] for h in ("RENT", "OWN", "MORTGAGE", "OTHER")}
    checks |= {f"default rate purpose {i} %": rate(lambda r, i=i: r["loan_intent"] == i)[0] for i in ("DEBTCONSOLIDATION", "MEDICAL", "HOMEIMPROVEMENT", "VENTURE", "EDUCATION")}
    checks["default rate with previous default %"] = rate(lambda r: r["cb_person_default_on_file"] == "Y")[0]
    checks["default rate without previous default %"] = rate(lambda r: r["cb_person_default_on_file"] == "N")[0]
    lti = [(-1, .10, "<=10%"), (.10, .20, "10-20%"), (.20, .30, "20-30%"), (.30, .40, "30-40%"), (.40, 9, ">40%")]
    for lo, hi, n in lti:
        checks[f"default rate loan-to-income {n} %"] = rate(lambda r, lo=lo, hi=hi: lo < float(r["loan_percent_income"]) <= hi if lo >= 0 else float(r["loan_percent_income"]) <= hi)[0]
    inc = np.array([float(r["person_income"]) for r in rows]); e = np.quantile(inc, [0, .2, .4, .6, .8, 1])
    checks["default rate lowest income quintile %"] = 100 * y[inc <= e[1]].mean()
    checks["default rate highest income quintile %"] = 100 * y[inc > e[4]].mean()
    guide = {r["claim"]: float(r["computed"]) for r in read(REP / "guide_checks.csv")}
    for claim, v in checks.items():
        if claim in guide:          # only the bands the guide quotes are in guide_checks.csv
            ok(f"{claim} matches analysis ({v:.2f})", near(v, guide[claim], 0.06))

    pred = read(REP / "test_predictions.csv")
    yt = np.array([int(r["loan_status"]) for r in pred])
    ok("test labels equal the cleaned data rows", all(int(rows[int(r["row"])]["loan_status"]) == int(r["loan_status"]) for r in pred))
    ok("test rows 6,482 (20%)", len(pred) == 6482)
    ok("test default rate equals train within 0.1 pt", near(100 * yt.mean(), 100 * y.mean(), 0.1))
    mm = {r["model"]: r for r in read(REP / "model_metrics.csv")}
    for col, name in zip(["lr_with", "gb_with", "lr_without", "gb_without"], list(mm)):
        p = np.array([float(r[col]) for r in pred])
        ok(f"{col} ROC-AUC {auc(yt, p):.4f}", near(auc(yt, p), float(mm[name]["roc_auc"]), 2e-4))
        ok(f"{col} KS {ks(yt, p):.4f}", near(ks(yt, p), float(mm[name]["ks"]), 2e-4))
        ok(f"{col} PR-AUC {avg_precision(yt, p):.4f}", near(avg_precision(yt, p), float(mm[name]["pr_auc"]), 2e-4))
    th = json.load(open(REP / "results.json"))["threshold"]
    p = np.array([float(r["gb_without"]) for r in pred]); flag = p >= th["t_decline"]
    cost = 5 * int(((~flag) & (yt == 1)).sum()) + int((flag & (yt == 0)).sum())
    ok(f"expected cost at the threshold {cost}", cost == th["at_threshold"]["cost"])
    ok(f"approve-all cost {5 * int(yt.sum())}", 5 * int(yt.sum()) == th["approve_all_cost"])
    ok("recall at the threshold", near(float((flag & (yt == 1)).sum() / yt.sum()), th["at_threshold"]["recall"], 1e-9))
    # a tiny Newton-Raphson logistic regression on four columns, to confirm the direction of the main drivers
    X = np.c_[np.ones(len(rows)), [float(r["loan_percent_income"]) for r in rows], ["ABCDEFG".index(r["loan_grade"]) for r in rows],
              [r["cb_person_default_on_file"] == "Y" for r in rows], [r["person_home_ownership"] == "RENT" for r in rows]].astype(float)
    b = np.zeros(X.shape[1])
    for _ in range(25):
        q = 1 / (1 + np.exp(-X @ b)); W = q * (1 - q)
        b += np.linalg.solve(X.T @ (X * W[:, None]) + 1e-8 * np.eye(len(b)), X.T @ (y - q))
    print("Newton coefficients [const, LTI, grade, prior default, rent]:", np.round(b, 3))
    ok("Newton logit: loan-to-income, grade and renting raise default odds (previous default adds nothing once grade is in: its grade already prices it)", (b[[1, 2, 4]] > 0).all() and abs(b[3]) < 0.2)
    ok(f"Newton logit AUC {auc(y, X @ b):.3f} above 0.80", auc(y, X @ b) > 0.80)
    bad = [n for n, c in results if not c]
    print(f"independent check: {len(results) - len(bad)} of {len(results)} pass")
    for n in bad:
        print("  FAIL", n)
    return len(bad) == 0


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
