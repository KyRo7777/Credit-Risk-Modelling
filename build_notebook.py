"""Builds credit_risk_model.ipynb. The notebook writes the project's source files into a scratch folder
(so it also runs on a fresh machine or on Kaggle), then runs the whole analysis and shows the results."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent
FILES = ["credit_risk.py", "analysis_eda.py", "explain.py", "genai.py", "genai_eval.py", "charts.py", "analysis.py", "independent_check.py",
         "prompts/explain_v1.txt", "prompts/qa_v1.txt", "tests/conftest.py", "tests/test_data_and_cleaning.py", "tests/test_model.py",
         "tests/test_genai.py", "tests/test_reports_and_independent_check.py"]
GUIDE_SHA = "a8c12925141467dc03aaddaae7ced76394a9a5f1b4f3137b525490d58f3ff501"   # guide data file, line endings and final newline stripped
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def build():
    cells = [md("""# Credit risk modelling: probability of default with an explainable GenAI layer

32,581 loans, 12 columns. A gradient-boosting model estimates each applicant's probability of default (PD); SHAP explains it; a language-model layer turns the explanation into plain text and a credit memo. **The model decides. The text layer only explains**, and every text is checked for faithfulness, numbers and protected attributes.

> The language-model layer in this notebook is an **offline, deterministic stand-in**. No live model API was called.

Sections: 1 data and cleaning, 2 EDA, 3 models and model tests, 4 decision threshold, 5 SHAP, 6 GenAI layer and its tests, 7 independent check and unit tests, 8 findings."""),
             md("## 0. Setup\nThe next cells write the project's source files into a scratch folder `work/` so the notebook is self-contained. The data file comes from the Kaggle input if present, otherwise from `data/`."),
             code("""import hashlib, os, shutil, sys
from pathlib import Path
START = Path.cwd()
cands = sorted(Path('/kaggle/input').glob('**/credit_risk_dataset.csv')) if Path('/kaggle/input').exists() else []
cands += [START / 'data' / 'credit_risk_dataset.csv', START.parent / 'data' / 'credit_risk_dataset.csv']
SRC = next(p for p in cands if p.exists())
WORK = START / 'work'
(WORK / 'data').mkdir(parents=True, exist_ok=True)
for d in ('prompts', 'tests', 'reports', 'images', 'logs'):
    (WORK / d).mkdir(exist_ok=True)
shutil.copy(SRC, WORK / 'data' / 'credit_risk_dataset.csv')
norm = (WORK / 'data' / 'credit_risk_dataset.csv').read_bytes().replace(b'\\r', b'').rstrip(b'\\n')
sha = hashlib.sha256(norm).hexdigest()
(WORK / 'data' / 'SHA256SUMS').write_text(hashlib.sha256((WORK / 'data' / 'credit_risk_dataset.csv').read_bytes()).hexdigest() + '  data/credit_risk_dataset.csv\\n')
print('data file:', SRC)
print('equals the guide data file:', sha == '""" + GUIDE_SHA + """')""")]
    for f in FILES:
        text = (ROOT / f).read_text()
        cells.append(code(f"%%writefile work/{f}\n{text.rstrip()}\n"))
    cells += [
        code("""os.chdir(WORK); sys.path.insert(0, str(WORK))
print('working in', Path.cwd())"""),
        md("## 1-5. Cleaning, EDA, models, model tests, threshold, SHAP\n`analysis.main()` runs the whole pipeline: it checks every number the guide quotes (match / close / differ), trains the four guide models, runs the model tests, picks the decision threshold from a cost matrix, computes SHAP and writes the charts to `images/`."),
        code("import analysis\nanalysis.main()"),
        code("""import pandas as pd, json
from IPython.display import Image, display, Markdown
R = pd.read_csv
display(Markdown('### Models (80/20 stratified test set, 5-fold CV on all rows)'))
display(R('reports/model_metrics.csv').round(3))
display(Markdown('### Model tests (guide section 5B pass conditions)'))
display(R('reports/model_tests.csv').round(4))"""),
        md("### Default drivers"),
        code("for n in ['01_default_by_grade', '02_default_by_segment', '03_boxplots_by_status', '04_correlation', '05_information_value', '06_rate_by_grade']:\n    display(Image(f'images/{n}.png', width=900))"),
        md("### Model quality, calibration and the cost-based threshold"),
        code("for n in ['07_roc_and_pr', '08_calibration', '09_cost_threshold', '13_decision_bands', '12_fairness_by_age']:\n    display(Image(f'images/{n}.png', width=800))"),
        md("### SHAP: what drives the production model"),
        code("display(R('reports/shap_sign_checks.csv').round(3))\nfor n in ['10_shap_global', '11_shap_one_applicant']:\n    display(Image(f'images/{n}.png', width=650))"),
        md("## 6. GenAI layer and its tests\nFor 100 sampled test applicants the layer builds a prompt from the PD, the band and the top-5 SHAP factors (age excluded), asks the (stub) language model for an explanation, and checks it: faithfulness, numbers, protected attributes, consistency. It also answers 20 portfolio questions through a `query_portfolio` tool and compares each with a hand-written pandas answer."),
        code("import genai_eval\nres = genai_eval.run()\nres"),
        code("display(Markdown(open('reports/sample_credit_memos.md').read().split('\\n\\n---\\n\\n')[0]))"),
        md("## 7. Independent check and unit tests\nThe independent check re-computes the cleaning counts, default rates and every model metric with only the `csv` module and numpy."),
        code("!python independent_check.py"),
        code("!python -m pytest -q tests 2>&1 | tail -5"),
        md("## 8. Findings"),
        code("""r = json.load(open('reports/results.json')); t = r['threshold']
print(f"cleaned loans: {r['cleaning']['clean_rows']:,}  (removed {r['cleaning']['duplicates_removed']} duplicates and {r['cleaning']['impossible_removed']} impossible rows); default rate {100*r['default_rate_clean']:.1f}%")
print('guide checks (match / close / differ):', r['guide_checks'])
print(f"model tests passed: {r['tests_passed']} of {r['tests_total']}; SHAP sign checks passed: {r['sign_checks_passed']} of {r['sign_checks_total']}")
print(f"decline at PD >= {t['t_decline']:.2f}, approve below {t['t_approve']:.2f}; at the decline threshold recall {100*t['at_threshold']['recall']:.0f}%, expected cost {t['at_threshold']['cost']:,} vs {t['approve_all_cost']:,} if everyone is approved")"""),
        md("""* Lender grade and loan-to-income are the strongest drivers; both are suspiciously strong as single features (information value above 0.5), because grade and rate are the lender's own pricing of risk.
* Without grade and rate, gradient boosting still reaches an AUC of about 0.91; with them, about 0.95. Use the "without" model to replace manual grading.
* Age is not a driver (default rate 20-26% across bands) and is not a model input, so excluding it costs nothing.
* A cost threshold (missed default = 5x a wrongly rejected good loan) beats the default 0.5: it catches far more defaulters at a lower expected cost.
* The explanation layer passed all four automated checks on 100 applicants and answered 20 of 20 portfolio questions correctly. The language model was an offline stand-in, so these checks test the harness, not a live model.""")]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
    return nb


if __name__ == "__main__":
    nbf.write(build(), ROOT / "credit_risk_model.ipynb")
    print("written credit_risk_model.ipynb")
