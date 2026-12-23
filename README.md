# Credit Risk Modelling with an explainable GenAI layer

![Dashboard](images/dashboard.png)

A lender wants to automate first-level credit decisions. This project cleans 32,581 loan records, finds what drives default, trains and tests probability-of-default (PD) models, explains them with SHAP, and adds a text layer that writes applicant explanations, credit memos and portfolio answers. **The model decides; the text layer only explains**, and every text is machine-checked.

> **Honest scope note.** The text layer here is an **offline, deterministic stand-in** for a language model. **No live model API was called.** The prompts, the portfolio tool, the output checks and the app are real and tested; they run unchanged with a live model plugged into `ExternalLLM` in [genai.py](genai.py), but that path was never executed.

| | |
|---|---|
| Data | [Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) (Kaggle, laotse): 32,581 loans x 12 columns, 32,409 after cleaning, 21.9% default |
| Best model without the lender's grade and rate | gradient boosting, ROC-AUC 0.908, PR-AUC 0.824, KS 0.64 |
| With grade and rate | ROC-AUC 0.949 |
| Decision rule | decline at PD >= 0.14, approve below 0.07, review in between (cost matrix: a missed default costs 5x a rejected good loan) |
| Checks | 58 guide numbers checked (45 match, 13 close, 0 differ); independent re-computation 49 of 49; 34 unit tests pass |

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

1. **Cleaning.** 165 duplicate rows and 7 impossible rows (age over 100, employment over 60 years) removed: **32,409 loans, 21.9% default**.
2. **The lender's grade is a cliff.** Default rate by grade A to G: 10%, 16%, 21%, 59%, 64%, 71%, 98%. Between C and D it jumps from 21% to 59%.
3. **Affordability is the strongest borrower-side signal.** Loan-to-income up to 10%: 12% default; 20-30%: 22%; 30-40%: 69%; above 40%: 74%.
4. **Income, housing and history.** Lowest income quintile 43% default vs highest 9%. Renters 31.6%, owners 7.5%. A previous default on file: 37.9% vs 18.4%.
5. **Purpose.** Debt consolidation (28.7%), medical (26.8%) and home improvement (26.2%) are riskiest; venture (14.9%) is safest.
6. **Grade and rate are close to leakage.** Information value ranks loan-to-income 0.93, grade 0.88 and rate 0.73; above 0.5 is "suspiciously strong" in scorecard practice. They add 4.1 AUC points to gradient boosting and 5.1 to logistic regression. The production model leaves them out, so it can replace manual grading.
7. **Cost-based threshold.** At PD >= 0.14 the model flags 87% of defaulters (precision 49%) and the expected cost is 2,194, against 3,198 at the usual 0.5 and 7,090 if everyone is approved. Default rates in the test set: approve band 2.5%, review 8.5%, decline 49.1%.
8. **Age is not a driver** (default rate 20-26% across bands) and is not a model input. Approval and defaulter-catch rates by age band are in the fairness table below; the 51+ band has only a few dozen test loans, so its numbers are noisy.
9. **The explanation layer passes its tests** on 100 sampled applicants (faithfulness 100, numbers 100, no protected attribute 100, consistency 100) and answers 20 of 20 portfolio questions exactly like hand-written pandas. Because the text layer is a stand-in, this shows the checking harness works (and that it catches deliberately bad texts), not that a live model is faithful.

## Recommendations

1. Refer or decline when loan-to-income is above 30%; the default rate jumps from 22% to 69% or more.
2. Use the gradient-boosting model for approve / review / decline, with the threshold from the cost matrix, not 0.5.
3. Re-examine grades D to G (59-98% default).
4. Price for housing and history: renters and prior defaulters need a risk premium or smaller limits.
5. Use the text layer as an explainer only, with the faithfulness, number and protected-attribute checks in CI.
6. Monitor the score distribution (PSI) monthly, recalibrate quarterly, keep a fairness report by age band.

## Models (guide values in brackets)

| Model | ROC-AUC | PR-AUC | KS | 5-fold CV AUC | train - test AUC | Brier |
|---|---|---|---|---|---|---|
| Logistic regression, with grade and rate | 0.869 (0.876) | 0.693 (0.71) | 0.59 (0.61) | 0.869 ± 0.004 | 0.001 | 0.145 |
| Gradient boosting, with grade and rate | 0.949 (0.948) | 0.907 (0.906) | 0.76 (0.76) | 0.947 ± 0.004 | 0.024 | 0.051 |
| Logistic regression, without grade and rate | 0.818 (0.818) | 0.629 (0.63) | 0.49 (0.49) | 0.817 ± 0.003 | -0.000 | 0.171 |
| **Gradient boosting, without grade and rate (production)** | 0.908 (0.904) | 0.824 (0.821) | 0.64 (0.65) | 0.900 ± 0.004 | 0.027 | 0.081 |

80/20 stratified split, `random_state = 42`. The logistic regression with grade and rate is the one model that lands outside the guide's table by more than rounding (0.869 vs 0.876), most likely a different feature encoding.

### Model tests (guide section 5B)

| Test (pass condition) | Values: four models, in table order (calibration: production model) | Result |
|---|---|---|
| Generalisation (5-fold CV AUC std < 0.01) | 0.004 / 0.004 / 0.003 / 0.004 | pass |
| Overfitting (train - test AUC < 0.03) | 0.001 / 0.024 / -0.000 / 0.027 | pass |
| Stability (PSI train vs test < 0.1) | 0.003 / 0.006 / 0.003 / 0.002 | pass |
| Calibration (max decile gap <= 0.05) | 0.044 | pass |

Calibration of the production model: the largest gap between predicted PD and observed default rate in any decile is 0.044. SHAP sign checks: 6 of 6 directions make business sense (higher loan-to-income, larger loan, lower income, previous default, renting all raise PD).

### Fairness by age band (production model, test set)

| Age band | Loans | Approved | Default rate | Defaulters flagged |
|---|---|---|---|---|
| 20-25 | 3,025 | 59% | 22.7% | 88% |
| 26-30 | 1,869 | 62% | 21.9% | 86% |
| 31-35 | 857 | 63% | 21.6% | 84% |
| 36-40 | 421 | 60% | 18.5% | 90% |
| 41-50 | 245 | 69% | 17.5% | 88% |
| 51+ | 65 | 65% | 24.6% | 81% |

### Information value (top 6)

| Feature | IV | Strength |
|---|---|---|
| loan-to-income ratio | 0.93 | very strong (suspect) |
| lender grade | 0.88 | very strong (suspect) |
| interest rate | 0.73 | very strong (suspect) |
| income | 0.46 | strong |
| home ownership | 0.38 | strong |
| previous default | 0.16 | medium |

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
| Applicant explanation | prompt = PD + band + top-5 SHAP factors (age never offered); returns text with 3-4 reasons | 100 applicants |
| Faithfulness | every factor named in the text is in the SHAP top-5 | 100 of 100 |
| Number accuracy | every number in the text appears in the model output | 100 of 100 |
| No protected attribute | age is never a reason (word-boundary check) | 100 of 100 |
| Consistency | same prompt gives the same text; all calls logged to [logs/llm_calls.jsonl](logs/llm_calls.jsonl) | 100 of 100 |
| Portfolio Q&A | `query_portfolio(filters)` runs in pandas, the text only repeats its numbers; compared with 20 hand-written pandas answers | 20 of 20 |
| Credit memo | fixed template; the recommendation comes from the band rule, never from the text | see [sample memos](reports/sample_credit_memos.md) |

The unit tests also feed the checkers deliberately bad texts (a factor outside the top-5, a wrong probability, age as a reason) and confirm they are rejected. During development the first faithfulness run scored 70 of 100: the checker matched the word "age" inside "mortgage". The checker now matches whole words; the fix is covered by a test.

## Deliverables

| Deliverable | File | Notes |
|---|---|---|
| Notebook (cleaning, EDA, models, tests, GenAI), executed | [credit_risk_model.ipynb](credit_risk_model.ipynb) | self-contained; built by [build_notebook.py](build_notebook.py) |
| Public Kaggle notebook | [https://www.kaggle.com/code/kyro77/credit-risk-modelling-default-prediction-with-exp](https://www.kaggle.com/code/kyro77/credit-risk-modelling-default-prediction-with-exp) | the same notebook, run on Kaggle |
| Streamlit app | [app.py](app.py) | applicant form, PD, SHAP chart, explanation, downloadable memo, portfolio Q&A |
| Prompt templates (versioned) | [prompts/](prompts) | `explain_v1`, `qa_v1` |
| Tests | [tests/](tests) | 34 tests: data, model, GenAI checks, reports |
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

* **Guide numbers:** 58 numbers quoted in the guide were recomputed: 45 match, 13 close (within one point or one hundredth), 0 differ. The ones that are not exact:

| Claim | Guide | Computed | Verdict |
|---|---|---|---|
| default rate grade E % | 65 | 64.5 | close |
| lowest default rate across age bands % (guide: 21) | 21 | 20.2 | close |
| ROC-AUC Logistic Regression (balanced), with grade and rate | 0.876 | 0.8691 | close |
| PR-AUC Logistic Regression (balanced), with grade and rate | 0.71 | 0.6934 | close |
| KS Logistic Regression (balanced), with grade and rate | 0.61 | 0.588 | close |
| ROC-AUC Gradient Boosting (HistGB), with grade and rate | 0.948 | 0.949 | close |
| PR-AUC Gradient Boosting (HistGB), with grade and rate | 0.906 | 0.9066 | close |
| PR-AUC Logistic Regression, without grade and rate | 0.63 | 0.6289 | close |
| ROC-AUC Gradient Boosting (HistGB), without grade and rate | 0.904 | 0.9084 | close |
| PR-AUC Gradient Boosting (HistGB), without grade and rate | 0.821 | 0.8236 | close |
| KS Gradient Boosting (HistGB), without grade and rate | 0.65 | 0.644 | close |
| grade+rate gain, gradient boosting (AUC points) | 4.4 | 4.07 | close |
| grade+rate gain, logistic regression (AUC points) | 5.8 | 5.12 | close |

* **Data file:** the data is byte-for-byte the file in the project guide (SHA-256 compared, line endings and final newline ignored); a public mirror was used because the Kaggle page needs a login.
* **Independent check:** [independent_check.py](independent_check.py) re-computes the cleaning counts, default rates, ROC-AUC, KS, PR-AUC and the cost of all four models from the raw CSV and the saved test predictions: 49 of 49. It also fits a four-variable logistic regression by Newton-Raphson. One result worth knowing: once grade is in the model, a previous default adds nothing (coefficient about -0.08), because the grade already prices it.
* **Unit tests:** `python -m pytest -q tests` runs 34 tests.
* **Kaggle run:** the same notebook ran on Kaggle (public, 111 seconds, successful): 32,409 loans, guide checks 45 match / 13 close / 0 differ, model tests 13 of 13, SHAP sign checks 6 of 6, 29 unit tests passed (the README tests are not part of the notebook). Library versions differ there, so the decision threshold came out at 0.16 (recall 84%) instead of 0.14 (recall 87%); the numbers in this README are from the Codespace run.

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
