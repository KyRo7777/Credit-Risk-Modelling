"""All charts. Every panel is a function of one axis, so the dashboard reuses the standalone charts."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve
import analysis_eda as eda
import credit_risk as cr

IMG = cr.ROOT / "images"
NAVY, TEAL, RED, AMBER, GREY, LIGHT = "#1f3a5f", "#2a9d8f", "#d1495b", "#edae49", "#8d99ae", "#eef1f5"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlesize": 11, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": GREY,
                     "axes.titlelocation": "left", "figure.facecolor": "white"})
SHORT = {"Logistic Regression (balanced), with grade and rate": "LR + grade/rate", "Gradient Boosting (HistGB), with grade and rate": "GB + grade/rate",
         "Logistic Regression, without grade and rate": "LR", "Gradient Boosting (HistGB), without grade and rate": "GB (production)"}


def bars(ax, s, title, base, fmt="{:.0f}%", color=NAVY, hi=RED):
    v = s * 100
    cols = [hi if x > 2 * base else color for x in v]
    ax.bar([str(i) for i in v.index], v.values, color=cols, width=0.7)
    ax.axhline(base, color=GREY, ls="--", lw=1)
    ax.text(len(v) - 0.5, base + 1, f"portfolio {base:.1f}%", ha="right", color=GREY, fontsize=7)
    for i, x in enumerate(v.values):
        ax.text(i, x + 1, fmt.format(x), ha="center", fontsize=7)
    ax.set_title(title); ax.set_ylabel("default rate (%)"); ax.set_ylim(0, max(v.max() * 1.15, base * 2))


def d_grade(ax, c):
    bars(ax, eda.rate_by(c["d"], "loan_grade")["default_rate"], "Default rate by lender grade", 100 * c["df"].loan_status.mean())


def d_lti(ax, c):
    bars(ax, eda.rate_by(c["d"], "lti_band")["default_rate"], "Default rate by loan-to-income", 100 * c["df"].loan_status.mean())


def d_roc(ax, c):
    cols = [GREY, NAVY, AMBER, TEAL]
    for (n, p), col in zip(c["probs"].items(), cols):
        f, t, _ = roc_curve(c["yte"], p)
        ax.plot(f, t, color=col, lw=2 if "production" in SHORT[n] else 1.3, label=f"{SHORT[n]} ({c['mt'].loc[n, 'roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], color=LIGHT, lw=1, ls="--"); ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title("ROC curves (test set)"); ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")


def d_pr(ax, c):
    cols = [GREY, NAVY, AMBER, TEAL]
    for (n, p), col in zip(c["probs"].items(), cols):
        pr, rc, _ = precision_recall_curve(c["yte"], p)
        ax.plot(rc, pr, color=col, lw=1.5, label=f"{SHORT[n]} ({c['mt'].loc[n, 'pr_auc']:.3f})")
    ax.axhline(c["yte"].mean(), color=LIGHT, ls="--"); ax.legend(fontsize=7, frameon=False, loc="lower left")
    ax.set_title("Precision-recall curves"); ax.set_xlabel("recall"); ax.set_ylabel("precision")


def d_shap(ax, c):
    imp = c["imp"].drop(labels=["emp_missing"], errors="ignore").head(9)[::-1]
    names = [cr.LABELS.get(i, i) for i in imp.index]
    ax.barh(names, imp.values, color=TEAL); ax.set_title("What drives the production model (mean |SHAP|)"); ax.set_xlabel("average effect on probability of default")


def d_cal(ax, c):
    for n, col in [("Gradient Boosting (HistGB), without grade and rate", TEAL), ("Logistic Regression, without grade and rate", AMBER)]:
        t = c["cal"][n]; ax.plot(t["predicted"], t["observed"], "o-", color=col, label=SHORT[n], ms=4)
    ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1); ax.legend(fontsize=7, frameon=False)
    ax.set_title("Calibration by decile"); ax.set_xlabel("predicted PD"); ax.set_ylabel("observed default rate")


def d_cost(ax, c):
    th = c["th"]; ax.plot(th["grid"], np.array(th["cost_train"]) / 1000, color=NAVY)
    ax.axvline(th["t_decline"], color=RED, ls="--"); ax.text(th["t_decline"] + 0.01, ax.get_ylim()[1] * 0.9, f"decline at PD >= {th['t_decline']:.2f}", color=RED, fontsize=8)
    ax.set_title("Cost by threshold (missed default = 5x)"); ax.set_xlabel("decline threshold"); ax.set_ylabel("expected cost (thousands)")


def d_bands(ax, c):
    b = pd.DataFrame(c["th"]["bands"]); cols = {"Approve": TEAL, "Review": AMBER, "Decline": RED}
    ax.bar(b["band"], b["default_rate"] * 100, color=[cols[x] for x in b["band"]], width=0.6)
    for i, r in b.iterrows():
        ax.text(i, r["default_rate"] * 100 + 1, f"{r['default_rate'] * 100:.1f}%\n{int(r['loans']):,} loans", ha="center", fontsize=8)
    ax.set_title("Decision bands: default rate (test set)"); ax.set_ylabel("default rate (%)"); ax.set_ylim(0, b["default_rate"].max() * 100 * 1.3)


def d_fair(ax, c):
    f = c["fair"]; x = np.arange(len(f)); w = 0.27
    ax.bar(x - w, f["approval_rate"] * 100, w, color=TEAL, label="approved"); ax.bar(x, f["default_rate"] * 100, w, color=RED, label="actual default")
    ax.bar(x + w, f["tpr_defaulters_flagged"] * 100, w, color=NAVY, label="defaulters flagged")
    ax.set_xticks(x); ax.set_xticklabels([f"{a}\nn={n}" for a, n in zip(f["age_band"], f["loans"])]); ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center")
    ax.set_ylim(0, 115); ax.set_title("Fairness by age band (age is not a model input)"); ax.set_ylabel("%")


def d_iv(ax, c):
    iv = c["iv"][::-1]; cols = [RED if v > 0.5 else (NAVY if v > 0.1 else GREY) for v in iv["iv"]]
    ax.barh(iv["feature"], iv["iv"], color=cols); ax.axvline(0.5, color=RED, ls=":", lw=1); ax.set_title("Information value (red: suspiciously strong)"); ax.set_xlabel("IV")


def save(fig, name):
    fig.savefig(IMG / name, dpi=150, bbox_inches="tight", metadata={"Software": None}); plt.close(fig)


def one(fn, c, name, size=(6.5, 4)):
    fig, ax = plt.subplots(figsize=size); fn(ax, c); save(fig, name)


def segments(c):
    d, base = c["d"], 100 * c["df"].loan_status.mean()
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (col, t) in zip(axs.flat, [("person_home_ownership", "home ownership"), ("loan_intent", "loan purpose"), ("cb_person_default_on_file", "previous default"),
                                       ("income_quintile", "income quintile"), ("lti_band", "loan-to-income"), ("age_band", "age band")]):
        s = eda.rate_by(d, col)["default_rate"]
        if col == "loan_intent":
            s = s.rename(lambda x: x.title().replace("improvement", "impr.").replace("consolidation", "consol."))
        bars(ax, s, f"Default rate by {t}", base)
        ax.tick_params(axis="x", labelrotation=25 if col == "loan_intent" else 0)
    fig.tight_layout(); save(fig, "02_default_by_segment.png")


def boxes(c):
    d = c["d"].assign(status=c["d"].loan_status.map({0: "repaid", 1: "defaulted"}))
    fig, axs = plt.subplots(1, 4, figsize=(15, 4))
    for ax, (col, t, lg) in zip(axs, [("person_income", "income ($, log scale)", True), ("loan_amnt", "loan amount ($)", False), ("loan_int_rate", "interest rate (%)", False), ("loan_percent_income", "loan-to-income", False)]):
        data = [d.loc[d.status == s, col].dropna() for s in ("repaid", "defaulted")]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False, medianprops=dict(color="white", lw=2))
        for patch, colr in zip(bp["boxes"], (TEAL, RED)):
            patch.set_facecolor(colr)
        ax.set_xticks([1, 2]); ax.set_xticklabels(["repaid", "defaulted"]); ax.set_title(t)
        if lg:
            ax.set_yscale("log")
    fig.tight_layout(); save(fig, "03_boxplots_by_status.png")


def corr(c):
    d = c["df"].copy()
    d["log_income"] = np.log(d["person_income"])
    cols = ["loan_status", "loan_percent_income", "loan_int_rate", "loan_amnt", "log_income", "person_emp_length", "person_age", "cb_person_cred_hist_length"]
    m = d[cols].corr()
    fig, ax = plt.subplots(figsize=(7, 5.5)); im = ax.imshow(m, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols))); ax.set_yticks(range(len(cols)))
    lab = ["default", "loan/income", "rate", "loan amt", "log income", "emp. years", "age", "history"]
    ax.set_xticklabels(lab, rotation=40, ha="right"); ax.set_yticklabels(lab)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{m.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if abs(m.iloc[i, j]) > 0.5 else "black")
    ax.set_title("Correlation heat map"); fig.colorbar(im, shrink=0.8); save(fig, "04_correlation.png")


def rate_box(c):
    d = c["df"]; fig, ax = plt.subplots(figsize=(7, 4))
    data = [d.loc[d.loan_grade == g, "loan_int_rate"].dropna() for g in cr.GRADES]
    bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=False, medianprops=dict(color="white", lw=2))
    for p in bp["boxes"]:
        p.set_facecolor(NAVY)
    ax.set_xticklabels(cr.GRADES); ax.set_title("Interest rate by grade: why grade and rate are near-duplicates"); ax.set_xlabel("grade"); ax.set_ylabel("interest rate (%)")
    save(fig, "06_rate_by_grade.png")


def shap_local(c):
    prod = c["pipes"]["Gradient Boosting (HistGB), without grade and rate"]; Xs, g, th = c["Xs"], c["g"], c["th"]
    p = prod.predict_proba(Xs)[:, 1]
    i = int(np.argmin(np.abs(p - (th["t_approve"] + th["t_decline"]) / 2)))
    row = g.iloc[i].drop(labels=["person_age", "emp_missing"], errors="ignore"); row = row.reindex(row.abs().sort_values().index)[-8:]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh([cr.LABELS[k] for k in row.index], row.values * 100, color=[RED if v > 0 else TEAL for v in row.values])
    ax.axvline(0, color=GREY, lw=1); ax.set_xlabel("effect on probability of default (percentage points)")
    ax.set_title(f"One applicant: PD {p[i] * 100:.1f}% (red raises risk, green lowers it)"); save(fig, "11_shap_one_applicant.png")


def dashboard(c):
    r, mt = c["res"], c["mt"]; prod = "Gradient Boosting (HistGB), without grade and rate"; wg = "Gradient Boosting (HistGB), with grade and rate"
    th = r["threshold"]
    fig = plt.figure(figsize=(17, 11)); fig.patch.set_facecolor("white")
    fig.text(0.04, 0.965, "Credit Risk Modelling: probability-of-default dashboard", fontsize=20, fontweight="bold", color=NAVY, va="top")
    fig.text(0.04, 0.925, "32,409 cleaned loans, 80/20 stratified split. The model decides; an LLM only explains (offline stub in this repo).", fontsize=10, color=GREY, va="top")
    tiles = [(f"{r['cleaning']['clean_rows']:,}", "loans after cleaning"), (f"{100 * r['default_rate_clean']:.1f}%", "default rate"),
             (f"{mt.loc[prod, 'roc_auc']:.3f}", "ROC-AUC, no grade or rate"), (f"{mt.loc[wg, 'roc_auc']:.3f}", "ROC-AUC, with grade and rate"),
             (f"{th['at_threshold']['recall'] * 100:.0f}%", f"defaulters caught at PD >= {th['t_decline']:.2f}"), (f"-{100 * (1 - th['at_threshold']['cost'] / th['approve_all_cost']):.0f}%", "expected cost vs approving all")]
    for k, (v, t) in enumerate(tiles):
        ax = fig.add_axes([0.04 + k * 0.158, 0.80, 0.148, 0.09]); ax.set_axis_off()
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, color=LIGHT, transform=ax.transAxes))
        ax.text(0.5, 0.58, v, ha="center", va="center", fontsize=22, fontweight="bold", color=NAVY); ax.text(0.5, 0.15, t, ha="center", va="center", fontsize=8.5, color=GREY)
    gs = fig.add_gridspec(2, 3, left=0.05, right=0.97, top=0.76, bottom=0.07, hspace=0.42, wspace=0.28)
    for k, fn in enumerate([d_grade, d_lti, d_roc, d_shap, d_cal, d_bands]):
        fn(fig.add_subplot(gs[k // 3, k % 3]), c)
    save(fig, "dashboard.png")


def make_all(c):
    IMG.mkdir(exist_ok=True)
    one(d_grade, c, "01_default_by_grade.png"); segments(c); boxes(c); corr(c); one(d_iv, c, "05_information_value.png", (7, 4)); rate_box(c)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5)); d_roc(axs[0], c); d_pr(axs[1], c); save(fig, "07_roc_and_pr.png")
    one(d_cal, c, "08_calibration.png"); one(d_cost, c, "09_cost_threshold.png"); one(d_shap, c, "10_shap_global.png", (7, 4)); shap_local(c)
    one(d_fair, c, "12_fairness_by_age.png", (8, 4)); one(d_bands, c, "13_decision_bands.png", (6, 4)); dashboard(c)
    print("charts written:", len(list(IMG.glob("*.png"))))
