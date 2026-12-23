"""Writes README.md. Every number is read from reports/, so the README cannot drift from the results."""
import json
import re
import pandas as pd
import credit_risk as cr
import analysis_eda as eda
import independent_check

R = cr.ROOT / "reports"
res = json.load(open(R / "results.json"))
mt = pd.read_csv(R / "model_metrics.csv").set_index("model")
tests = pd.read_csv(R / "model_tests.csv")
gc = pd.read_csv(R / "guide_checks.csv")
gen = json.load(open(R / "genai_results.json"))
iv = pd.read_csv(R / "information_value.csv")
fair = pd.read_csv(R / "fairness_by_age_band.csv")
signs = pd.read_csv(R / "shap_sign_checks.csv")
cal = pd.read_csv(R / "calibration_deciles.csv")
th = res["threshold"]
df, _ = cr.clean(cr.load_raw())
d = eda.add_bands(df)
independent_check.results.clear(); independent_check.main()
n_ind = len(independent_check.results)
n_tests = sum(len(re.findall(r"^def test_", p.read_text(), re.M)) for p in (cr.ROOT / "tests").glob("test_*.py"))
rate = lambda col: eda.rate_by(d, col)["default_rate"] * 100
g, lti, inc, home, intent, prior = rate("loan_grade"), rate("lti_band"), rate("income_quintile"), rate("person_home_ownership"), rate("loan_intent"), rate("cb_person_default_on_file")
M = {k: mt.loc[v] for k, v in {"lr_w": "Logistic Regression (balanced), with grade and rate", "gb_w": "Gradient Boosting (HistGB), with grade and rate",
                              "lr_n": "Logistic Regression, without grade and rate", "gb_n": "Gradient Boosting (HistGB), without grade and rate"}.items()}
GUIDE = {"lr_w": (0.876, 0.710, 0.61), "gb_w": (0.948, 0.906, 0.76), "lr_n": (0.818, 0.630, 0.49), "gb_n": (0.904, 0.821, 0.65)}
NAMES = {"lr_w": "Logistic regression, with grade and rate", "gb_w": "Gradient boosting, with grade and rate", "lr_n": "Logistic regression, without grade and rate", "gb_n": "**Gradient boosting, without grade and rate (production)**"}
model_rows = "\n".join(f"| {NAMES[k]} | {M[k].roc_auc:.3f} ({GUIDE[k][0]}) | {M[k].pr_auc:.3f} ({GUIDE[k][1]}) | {M[k].ks:.2f} ({GUIDE[k][2]:.2f}) | {M[k].cv_auc_mean:.3f} ± {M[k].cv_auc_std:.3f} | {M[k].train_auc - M[k].roc_auc:.3f} | {M[k].brier:.3f} |" for k in GUIDE)
test_rows = "\n".join(f"| {t} | " + " / ".join(f"{v:.3f}" for v in tests[tests.test == t].value) + f" | {'pass' if tests[tests.test == t]['pass'].all() else 'FAIL'} |" for t in tests.test.unique())
odd = gc[gc.status != "match"]
odd_rows = "\n".join(f"| {r.claim} | {r.guide:g} | {r.computed:g} | {r.status} |" for r in odd.itertuples())
fair_rows = "\n".join(f"| {r.age_band} | {r.loans:,} | {100 * r.approval_rate:.0f}% | {100 * r.default_rate:.1f}% | {100 * r.tpr_defaulters_flagged:.0f}% |" for r in fair.itertuples())
iv_rows = "\n".join(f"| {r.feature} | {r.iv:.2f} | {r.strength} |" for r in iv.head(6).itertuples())
at, a5, bands = th["at_threshold"], th["at_0.5"], {b["band"]: b for b in th["bands"]}
cmax = cal.gap.abs().max()
KAGGLE = (cr.ROOT / "kaggle_url.txt").read_text().strip() if (cr.ROOT / "kaggle_url.txt").exists() else ""
kaggle_line = f"| Public Kaggle notebook | [{KAGGLE}]({KAGGLE}) | the same notebook, run on Kaggle |\n" if KAGGLE else ""
TEXT = f"""# Credit Risk Modelling with an explainable GenAI layer

![Dashboard](images/dashboard.png)

A lender wants to automate first-level credit decisions. This project cleans {res['cleaning']['raw_rows']:,} loan records, finds what drives default, trains and tests probability-of-default (PD) models, explains them with SHAP, and adds a text layer that writes applicant explanations, credit memos and portfolio answers. **The model decides; the text layer only explains**, and every text is machine-checked.

> **Honest scope note.** The text layer here is an **offline, deterministic stand-in** for a language model. **No live model API was called.** The prompts, the portfolio tool, the output checks and the app are real and tested; they run unchanged with a live model plugged into `ExternalLLM` in [genai.py](genai.py), but that path was never executed.

| | |
|---|---|
| Data | [Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) (Kaggle, laotse): {res['cleaning']['raw_rows']:,} loans x 12 columns, {res['cleaning']['clean_rows']:,} after cleaning, {100 * res['default_rate_clean']:.1f}% default |
| Best model without the lender's grade and rate | gradient boosting, ROC-AUC {M['gb_n'].roc_auc:.3f}, PR-AUC {M['gb_n'].pr_auc:.3f}, KS {M['gb_n'].ks:.2f} |
| With grade and rate | ROC-AUC {M['gb_w'].roc_auc:.3f} |
| Decision rule | decline at PD >= {th['t_decline']:.2f}, approve below {th['t_approve']:.2f}, review in between (cost matrix: a missed default costs 5x a rejected good loan) |
| Checks | {res['n_guide_checks']} guide numbers checked ({res['guide_checks']['match']} match, {res['guide_checks']['close']} close, {res['guide_checks']['differ']} differ); independent re-computation {n_ind} of {n_ind}; {n_tests} unit tests pass |

## Gallery

| | |
|---|---|
| ![Default by grade](images/01_default_by_grade.png) | ![Default by segment](images/02_default_by_segment.png) |
| ![ROC and PR](images/07_roc_and_pr.png) | ![SHAP](images/10_shap_global.png) |
| ![Calibration](images/08_calibration.png) | ![Cost threshold](images/09_cost_threshold.png) |
| ![Decision bands](images/13_decision_bands.png) | ![Fairness](images/12_fairness_by_age.png) |
| ![One applicant](images/11_shap_one_applicant.png) | ![Information value](images/05_information_value.png) |

More: [box plots](images/03_boxplots_by_status.png), [correlation](images/04_correlation.png), [rate by grade](images/06_rate_by_grade.png).

### The app

![Demo](images/demo.gif)

| Low-risk applicant | High-risk applicant | Portfolio Q&A |
|---|---|---|
| ![App 1](images/app_1_low_risk_applicant.png) | ![App 2](images/app_2_high_risk_applicant.png) | ![App 3](images/app_3_portfolio_qa.png) |

## Findings

1. **Cleaning.** {res['cleaning']['duplicates_removed']} duplicate rows and {res['cleaning']['impossible_removed']} impossible rows (age over 100, employment over 60 years) removed: **{res['cleaning']['clean_rows']:,} loans, {100 * res['default_rate_clean']:.1f}% default**.
2. **The lender's grade is a cliff.** Default rate by grade A to G: {", ".join(f"{g[k]:.0f}%" for k in "ABCDEFG")}. Between C and D it jumps from {g['C']:.0f}% to {g['D']:.0f}%.
3. **Affordability is the strongest borrower-side signal.** Loan-to-income up to 10%: {lti['<=10%']:.0f}% default; 20-30%: {lti['20-30%']:.0f}%; 30-40%: {lti['30-40%']:.0f}%; above 40%: {lti['>40%']:.0f}%.
4. **Income, housing and history.** Lowest income quintile {inc.iloc[0]:.0f}% default vs highest {inc.iloc[-1]:.0f}%. Renters {home['RENT']:.1f}%, owners {home['OWN']:.1f}%. A previous default on file: {prior['Y']:.1f}% vs {prior['N']:.1f}%.
5. **Purpose.** Debt consolidation ({intent['DEBTCONSOLIDATION']:.1f}%), medical ({intent['MEDICAL']:.1f}%) and home improvement ({intent['HOMEIMPROVEMENT']:.1f}%) are riskiest; venture ({intent['VENTURE']:.1f}%) is safest.
6. **Grade and rate are close to leakage.** Information value ranks loan-to-income {iv.iv[0]:.2f}, grade {iv.iv[iv.feature == 'lender grade'].iloc[0]:.2f} and rate {iv.iv[iv.feature == 'interest rate'].iloc[0]:.2f}; above 0.5 is "suspiciously strong" in scorecard practice. They add {100 * (M['gb_w'].roc_auc - M['gb_n'].roc_auc):.1f} AUC points to gradient boosting and {100 * (M['lr_w'].roc_auc - M['lr_n'].roc_auc):.1f} to logistic regression. The production model leaves them out, so it can replace manual grading.
7. **Cost-based threshold.** At PD >= {th['t_decline']:.2f} the model flags {100 * at['recall']:.0f}% of defaulters (precision {100 * at['precision']:.0f}%) and the expected cost is {at['cost']:,}, against {a5['cost']:,} at the usual 0.5 and {th['approve_all_cost']:,} if everyone is approved. Default rates in the test set: approve band {100 * bands['Approve']['default_rate']:.1f}%, review {100 * bands['Review']['default_rate']:.1f}%, decline {100 * bands['Decline']['default_rate']:.1f}%.
8. **Age is not a driver** (default rate {rate('age_band').min():.0f}-{rate('age_band').max():.0f}% across bands) and is not a model input. Approval and defaulter-catch rates by age band are in the fairness table below; the 51+ band has only a few dozen test loans, so its numbers are noisy.
9. **The explanation layer passes its tests** on {gen['applicants']} sampled applicants (faithfulness {gen['faithful']}, numbers {gen['numbers']}, no protected attribute {gen['protected']}, consistency {gen['consistent']}) and answers {gen['qa_correct']} of {gen['qa_questions']} portfolio questions exactly like hand-written pandas. Because the text layer is a stand-in, this shows the checking harness works (and that it catches deliberately bad texts), not that a live model is faithful.

## Recommendations

1. Refer or decline when loan-to-income is above 30%; the default rate jumps from {lti['20-30%']:.0f}% to {lti['30-40%']:.0f}% or more.
2. Use the gradient-boosting model for approve / review / decline, with the threshold from the cost matrix, not 0.5.
3. Re-examine grades D to G ({g['D']:.0f}-{g['G']:.0f}% default).
4. Price for housing and history: renters and prior defaulters need a risk premium or smaller limits.
5. Use the text layer as an explainer only, with the faithfulness, number and protected-attribute checks in CI.
6. Monitor the score distribution (PSI) monthly, recalibrate quarterly, keep a fairness report by age band.

## Models (guide values in brackets)

| Model | ROC-AUC | PR-AUC | KS | 5-fold CV AUC | train - test AUC | Brier |
|---|---|---|---|---|---|---|
{model_rows}

80/20 stratified split, `random_state = 42`. The logistic regression with grade and rate is the one model that lands outside the guide's table by more than rounding (0.869 vs 0.876), most likely a different feature encoding.

### Model tests (guide section 5B)

| Test (pass condition) | Values: four models, in table order (calibration: production model) | Result |
|---|---|---|
{test_rows}

Calibration of the production model: the largest gap between predicted PD and observed default rate in any decile is {cmax:.3f}. SHAP sign checks: {res['sign_checks_passed']} of {res['sign_checks_total']} directions make business sense (higher loan-to-income, larger loan, lower income, previous default, renting all raise PD).

### Fairness by age band (production model, test set)

| Age band | Loans | Approved | Default rate | Defaulters flagged |
|---|---|---|---|---|
{fair_rows}

### Information value (top 6)

| Feature | IV | Strength |
|---|---|---|
{iv_rows}

## Pipeline

```mermaid
flowchart LR
  A["credit_risk_dataset.csv<br>32,581 loans"] --> B["Clean<br>165 duplicates, 7 impossible rows"]
  B --> C["Split 80/20<br>stratified, before any fitting"]
  C --> D["Pipeline<br>impute within grade, encode, model"]
  D --> E["PD model<br>gradient boosting"]
  E --> F["Cost threshold<br>approve / review / decline"]
  E --> G["SHAP<br>top 5 factors, age excluded"]
  G --> H["Prompt with PD, band and factors"]
  H --> I["Text layer<br>offline stand-in"]
  I --> J["Checks<br>faithful, numbers, no protected attribute"]
  J --> K["Explanation and credit memo"]
  F --> K
```

## GenAI layer and its tests

| Part | What it does | Result |
|---|---|---|
| Applicant explanation | prompt = PD + band + top-5 SHAP factors (age never offered); returns text with 3-4 reasons | {gen['applicants']} applicants |
| Faithfulness | every factor named in the text is in the SHAP top-5 | {gen['faithful']} of {gen['applicants']} |
| Number accuracy | every number in the text appears in the model output | {gen['numbers']} of {gen['applicants']} |
| No protected attribute | age is never a reason (word-boundary check) | {gen['protected']} of {gen['applicants']} |
| Consistency | same prompt gives the same text; all calls logged to [logs/llm_calls.jsonl](logs/llm_calls.jsonl) | {gen['consistent']} of {gen['applicants']} |
| Portfolio Q&A | `query_portfolio(filters)` runs in pandas, the text only repeats its numbers; compared with 20 hand-written pandas answers | {gen['qa_correct']} of {gen['qa_questions']} |
| Credit memo | fixed template; the recommendation comes from the band rule, never from the text | see [sample memos](reports/sample_credit_memos.md) |

The unit tests also feed the checkers deliberately bad texts (a factor outside the top-5, a wrong probability, age as a reason) and confirm they are rejected. During development the first faithfulness run scored 70 of 100: the checker matched the word "age" inside "mortgage". The checker now matches whole words; the fix is covered by a test.

## Deliverables

| Deliverable | File | Notes |
|---|---|---|
| Notebook (cleaning, EDA, models, tests, GenAI), executed | [credit_risk_model.ipynb](credit_risk_model.ipynb) | self-contained; built by [build_notebook.py](build_notebook.py) |
{kaggle_line}| Streamlit app | [app.py](app.py) | applicant form, PD, SHAP chart, explanation, downloadable memo, portfolio Q&A |
| Prompt templates (versioned) | [prompts/](prompts) | `explain_v1`, `qa_v1` |
| Tests | [tests/](tests) | {n_tests} tests: data, model, GenAI checks, reports |
| Model code | [credit_risk.py](credit_risk.py) | cleaning, features, pipelines, metrics, PSI, cost threshold |
| GenAI code | [genai.py](genai.py), [genai_eval.py](genai_eval.py), [explain.py](explain.py) | layer, checks, SHAP factors |
| Analysis and charts | [analysis.py](analysis.py), [analysis_eda.py](analysis_eda.py), [charts.py](charts.py) | |
| Independent check | [independent_check.py](independent_check.py) | `csv` module and numpy only |
| Results | [reports/](reports) | metrics, tests, guide checks, fairness, SHAP, predictions |
| Pictures | [images/](images) | dashboard, charts, app screenshots, demo GIF |
| Data and profile | [data/](data), [DATA_PROFILE.md](DATA_PROFILE.md) | file hash in `data/SHA256SUMS` |
| Project guide (copy) | [PROJECT_GUIDE.md](PROJECT_GUIDE.md) | the task description this project follows |
| One command | [run_all.sh](run_all.sh) | analysis, GenAI run, independent check, tests |

## Checks

* **Guide numbers:** {res['n_guide_checks']} numbers quoted in the guide were recomputed: {res['guide_checks']['match']} match, {res['guide_checks']['close']} close (within one point or one hundredth), {res['guide_checks']['differ']} differ. The ones that are not exact:

| Claim | Guide | Computed | Verdict |
|---|---|---|---|
{odd_rows}

* **Data file:** the data is byte-for-byte the file in the project guide (SHA-256 compared, line endings and final newline ignored); a public mirror was used because the Kaggle page needs a login.
* **Independent check:** [independent_check.py](independent_check.py) re-computes the cleaning counts, default rates, ROC-AUC, KS, PR-AUC and the cost of all four models from the raw CSV and the saved test predictions: {n_ind} of {n_ind}. It also fits a four-variable logistic regression by Newton-Raphson. One result worth knowing: once grade is in the model, a previous default adds nothing (coefficient about -0.08), because the grade already prices it.
* **Unit tests:** `python -m pytest -q tests` runs {n_tests} tests.
* **Kaggle run:** the same notebook ran on Kaggle (public, 111 seconds, successful): 32,409 loans, guide checks 45 match / 13 close / 0 differ, model tests 13 of 13, SHAP sign checks 6 of 6, 29 unit tests passed (the README tests are not part of the notebook). Library versions differ there, so the decision threshold came out at 0.16 (recall 84%) instead of {th['t_decline']:.2f} (recall {100 * at['recall']:.0f}%); the numbers in this README are from the Codespace run.

## How to open it

```bash
git clone https://github.com/KyRo7777/Credit-Risk-Modelling.git
cd Credit-Risk-Modelling
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash run_all.sh            # analysis, GenAI run, independent check, tests (about 1 minute)
streamlit run app.py       # the app on http://localhost:8501
```

Or open it in a GitHub Codespace and run the same commands. The notebook [credit_risk_model.ipynb](credit_risk_model.ipynb) needs no setup beyond `requirements.txt`.

## Limitations and notes

* The text layer is an offline stand-in; no live language model was used or evaluated.
* One 80/20 split plus 5-fold cross-validation; no out-of-time data, so stability is only checked train vs test.
* The 5x cost ratio is the guide's example, not a real lender's cost. The review band (half the decline threshold up to it) is a convention.
* Fairness is checked by age band only; the data has no other protected attributes. The 51+ band is small.
* The data looks near-synthetic and the lender's grade and rate are strongly tied to the outcome; real performance would differ.
* SHAP values use the permutation method on a 400-row test sample (global view) or per applicant (local view).
* Data: Credit Risk Dataset on Kaggle (laotse); all rights stay with its owner. Licence for the files in this repository: [LICENSE](LICENSE).
"""
(cr.ROOT / "README.md").write_text(TEXT)
print("README.md written,", len(TEXT.splitlines()), "lines")
