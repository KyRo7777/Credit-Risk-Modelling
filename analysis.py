"""Runs the whole analysis: guide checks, models, model tests, SHAP. Writes reports/*. Charts: charts.py."""
import json
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.metrics import brier_score_loss
import credit_risk as cr
import analysis_eda as eda
import explain

warnings.filterwarnings("ignore")
REP = cr.ROOT / "reports"
REP.mkdir(exist_ok=True)
GUIDE = {  # guide section 5A: ROC-AUC, PR-AUC, KS
    "Logistic Regression (balanced), with grade and rate": ("lr", True, (0.876, 0.710, 0.61)),
    "Gradient Boosting (HistGB), with grade and rate": ("gb", True, (0.948, 0.906, 0.76)),
    "Logistic Regression, without grade and rate": ("lr", False, (0.818, 0.630, 0.49)),
    "Gradient Boosting (HistGB), without grade and rate": ("gb", False, (0.904, 0.821, 0.65)),
}
PRODUCTION = "Gradient Boosting (HistGB), without grade and rate"


def run_models(df, Xtr, Xte, ytr, yte, ck):
    X, y = df.drop(columns=[cr.TARGET]), df[cr.TARGET]
    cv5 = StratifiedKFold(5, shuffle=True, random_state=cr.SEED)
    pipes, rows, tests, probs = {}, [], [], {}
    for name, (kind, wg, g) in GUIDE.items():
        pipe = cr.make_pipeline(kind, wg).fit(Xtr, ytr)
        p_te, p_tr = pipe.predict_proba(Xte)[:, 1], pipe.predict_proba(Xtr)[:, 1]
        m, mt = cr.metrics(yte, p_te), cr.metrics(ytr, p_tr)
        cv = cross_val_score(cr.make_pipeline(kind, wg), X, y, cv=cv5, scoring="roc_auc")
        pipes[name], probs[name] = pipe, p_te
        rows.append({"model": name, "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"], "ks": m["ks"], "train_auc": mt["roc_auc"],
                     "cv_auc_mean": cv.mean(), "cv_auc_std": cv.std(), "brier": brier_score_loss(yte, p_te)})
        ck.add("5A Models", f"ROC-AUC {name}", g[0], m["roc_auc"], 3, 0.01)
        ck.add("5A Models", f"PR-AUC {name}", g[1], m["pr_auc"], 3, 0.02)
        ck.add("5A Models", f"KS {name}", g[2], m["ks"], 2, 0.03)
        tests += [("Generalisation (5-fold CV AUC std < 0.01)", name, cv.std(), cv.std() < 0.01),
                  ("Overfitting (train - test AUC < 0.03)", name, mt["roc_auc"] - m["roc_auc"], mt["roc_auc"] - m["roc_auc"] < 0.03),
                  ("Stability (PSI train vs test < 0.1)", name, cr.psi(p_tr, p_te), cr.psi(p_tr, p_te) < 0.1)]
    t = pd.DataFrame(rows).set_index("model")
    ck.add("5A Models", "grade+rate gain, gradient boosting (AUC points)", 4.4, 100 * (t.loc[list(GUIDE)[1], "roc_auc"] - t.loc[list(GUIDE)[3], "roc_auc"]), 1, 1.0)
    ck.add("5A Models", "grade+rate gain, logistic regression (AUC points)", 5.8, 100 * (t.loc[list(GUIDE)[0], "roc_auc"] - t.loc[list(GUIDE)[2], "roc_auc"]), 1, 1.0)
    return pipes, t, tests, probs


def calibration_table(y, p):
    d = pd.DataFrame({"y": np.asarray(y), "p": p})
    d["decile"] = pd.qcut(d["p"].rank(method="first"), 10, labels=range(1, 11))
    t = d.groupby("decile", observed=True).agg(predicted=("p", "mean"), observed=("y", "mean"), loans=("y", "size"))
    t["gap"] = t["predicted"] - t["observed"]
    return t


def threshold_report(pipe, Xtr, ytr, Xte, yte):
    oof = cross_val_predict(cr.make_pipeline("gb", False), Xtr, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=cr.SEED), method="predict_proba")[:, 1]
    t_dec, _, grid, cost_tr = cr.best_threshold(ytr, oof)       # chosen on out-of-fold training scores only
    t_app = round(t_dec / 2, 2)
    p, y = pipe.predict_proba(Xte)[:, 1], np.asarray(yte)

    def at(t):
        flag = p >= t
        tp, fp, fn = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum()), int((~flag & (y == 1)).sum())
        return {"threshold": t, "recall": tp / (tp + fn), "precision": tp / max(tp + fp, 1), "cost": 5 * fn + fp,
                "declined_share": float(flag.mean())}
    bands = pd.cut(p, [-1, t_app, t_dec, 2], labels=["Approve", "Review", "Decline"], right=False)
    bt = pd.DataFrame({"band": bands, "y": y}).groupby("band", observed=True)["y"].agg(loans="size", default_rate="mean")
    return {"t_decline": t_dec, "t_approve": t_app, "at_threshold": at(t_dec), "at_0.5": at(0.5), "approve_all_cost": int(5 * y.sum()),
            "grid": grid.tolist(), "cost_train": cost_tr.tolist(), "bands": bt.reset_index().to_dict("records")}


def fairness_table(df_te, p, t_dec):
    d = eda.add_bands(df_te.assign(p=p))
    d["flag"] = d["p"] >= t_dec
    rows = []
    for b, g in d.groupby("age_band", observed=True):
        bad, good = g[g.loan_status == 1], g[g.loan_status == 0]
        rows.append({"age_band": b, "loans": len(g), "approval_rate": 1 - g["flag"].mean(), "default_rate": g.loan_status.mean(),
                     "tpr_defaulters_flagged": bad["flag"].mean() if len(bad) else np.nan, "fpr_good_flagged": good["flag"].mean()})
    return pd.DataFrame(rows)


def shap_report(pipe, Xtr, Xte, n=400):
    Xs = Xte.sample(n, random_state=cr.SEED)
    sv = explain.shap_matrix(pipe, Xs, Xtr.sample(100, random_state=cr.SEED))
    g = explain.grouped(sv, cr.feature_names(pipe))
    imp = g.abs().mean().sort_values(ascending=False)
    chk = []
    for col, name in [("loan_percent_income", "higher loan-to-income -> higher PD"), ("loan_amnt", "larger loan amount -> higher PD"),
                      ("person_income", "higher income -> lower PD"), ("cb_person_cred_hist_length", "longer credit history -> lower or flat PD")]:
        gcol = "log_income" if col == "person_income" else col
        r = spearmanr(Xs[col].values, g[gcol].values)[0]
        ok = r < 0 if col == "person_income" else (r > 0 if col != "cb_person_cred_hist_length" else r <= 0.05)
        chk.append({"sign_check": name, "spearman": float(r), "pass": bool(ok)})
    py = g["cb_person_default_on_file"].groupby(Xs["cb_person_default_on_file"].values).mean()
    chk.append({"sign_check": "previous default Y -> higher PD than N", "spearman": float(py["Y"] - py["N"]), "pass": bool(py["Y"] > py["N"])})
    ho = g["person_home_ownership"].groupby(Xs["person_home_ownership"].values).mean()
    chk.append({"sign_check": "renting -> higher PD than owning", "spearman": float(ho["RENT"] - ho["OWN"]), "pass": bool(ho["RENT"] > ho["OWN"])})
    return imp, chk, Xs, g


def main(make_charts=True):
    raw = cr.load_raw()
    df, log = cr.clean(raw)
    d = eda.add_bands(df)
    ck = eda.Checks()
    eda.eda_checks(raw, d, log, ck)
    Xtr, Xte, ytr, yte = cr.split(df)
    pipes, mt, tests, probs = run_models(df, Xtr, Xte, ytr, yte, ck)
    prod, p = pipes[PRODUCTION], probs[PRODUCTION]
    cal = {n: calibration_table(yte, probs[n]) for n in pipes}
    tests.append(("Calibration (max decile gap <= 0.05)", PRODUCTION, float(cal[PRODUCTION]["gap"].abs().max()),
                  bool(cal[PRODUCTION]["gap"].abs().max() <= 0.05)))
    th = threshold_report(prod, Xtr, ytr, Xte, yte)
    fair = fairness_table(pd.concat([Xte, yte], axis=1), p, th["t_decline"])
    imp, signs, Xs, g = shap_report(prod, Xtr, Xte)
    iv = eda.iv_table(d)
    ck.frame().to_csv(REP / "guide_checks.csv", index=False)
    mt.round(4).to_csv(REP / "model_metrics.csv")
    tdf = pd.DataFrame(tests, columns=["test", "model", "value", "pass"])
    tdf.to_csv(REP / "model_tests.csv", index=False)
    iv.to_csv(REP / "information_value.csv", index=False)
    fair.round(4).to_csv(REP / "fairness_by_age_band.csv", index=False)
    cal[PRODUCTION].round(4).to_csv(REP / "calibration_deciles.csv")
    pd.DataFrame(signs).to_csv(REP / "shap_sign_checks.csv", index=False)
    imp.rename("mean_abs_shap").to_csv(REP / "shap_global_importance.csv")
    short = dict(zip(GUIDE, ["lr_with", "gb_with", "lr_without", "gb_without"]))
    pd.DataFrame({"row": Xte.index, "loan_status": yte.values, **{short[n]: probs[n] for n in probs}}).round(6).to_csv(REP / "test_predictions.csv", index=False)
    counts = ck.counts()
    res = {"cleaning": log, "default_rate_clean": float(df.loan_status.mean()), "guide_checks": counts, "n_guide_checks": int(sum(counts.values())),
           "tests_passed": int(tdf["pass"].sum()), "tests_total": int(len(tdf)), "sign_checks_passed": int(sum(s["pass"] for s in signs)),
           "sign_checks_total": len(signs), "threshold": {k: v for k, v in th.items() if k not in ("grid", "cost_train")},
           "production_model": PRODUCTION, "train_rows": int(len(Xtr)), "test_rows": int(len(Xte))}
    (REP / "results.json").write_text(json.dumps(res, indent=2, default=float))
    print("guide checks:", counts, "| model tests passed:", res["tests_passed"], "of", res["tests_total"],
          "| SHAP sign checks:", res["sign_checks_passed"], "of", res["sign_checks_total"])
    print(mt.round(3).to_string())
    print(tdf[~tdf["pass"]].to_string())
    print(ck.frame().query("status != 'match'").to_string())
    print(json.dumps(res["threshold"], indent=1, default=float)[:1500])
    if make_charts:
        import charts
        charts.make_all(dict(raw=raw, df=df, d=d, iv=iv, mt=mt, probs=probs, yte=yte, cal=cal, th=th, fair=fair, imp=imp, g=g,
                             Xs=Xs, res=res, ck=ck, tdf=tdf, signs=signs, pipes=pipes))


if __name__ == "__main__":
    main()
