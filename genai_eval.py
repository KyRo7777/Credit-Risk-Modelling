"""Runs the GenAI layer on 100 sampled test applicants and applies the guide's five GenAI tests."""
import json
import re
import numpy as np
import pandas as pd
import credit_risk as cr
import explain
import genai

REP = cr.ROOT / "reports"
LABEL_NAMES = sorted(set(cr.LABELS.values()), key=len, reverse=True)
NUM = re.compile(r"\d[\d,]*\.?\d*")


def mentioned_factors(text):
    """Factor names found in a text (longest first, so 'income' inside 'loan-to-income ratio' is not double counted)."""
    t, found = text.lower(), set()
    for n in LABEL_NAMES:
        pat = r"(?<![a-z])" + re.escape(n) + r"(?![a-z])"      # whole words only: 'age' must not match 'mortgage'
        if re.search(pat, t):
            found.add(n)
            t = re.sub(pat, " ", t)
    return found


def numbers_in(text):
    body = "\n".join(re.sub(r"^\s*\d+\.\s", "", ln) for ln in text.splitlines())      # drop list numbering
    return {m.rstrip(".,") for m in NUM.findall(body)}


def check_faithful(text, payload):
    return mentioned_factors(text) <= {f["name"] for f in payload["factors"]}


def check_numbers(text, payload):
    return numbers_in(text) <= numbers_in(json.dumps({k: v for k, v in payload.items() if k != "risk_band"}))


def check_protected(text):
    return not re.search(r"\bage\b|\baged\b|\byears old\b|\belderly\b|\byoung\b", text.lower())


def make_prompt(payload):
    return genai.load_prompt("explain_v1").replace("{payload}", json.dumps(payload, indent=1))


def explain_one(llm, row, pd_, grow, th):
    band = genai.risk_band(pd_, th["t_approve"], th["t_decline"])
    factors = explain.top_factors(grow, row)
    payload = genai.make_payload(row, pd_, band, factors)
    return payload, factors, band


QA = [  # (question, hand-written pandas mask) - the mask is the ground truth, written independently of query_portfolio
    ("What is the default rate for renters with debt-consolidation loans?", lambda d: (d.person_home_ownership == "RENT") & (d.loan_intent == "DEBTCONSOLIDATION")),
    ("Default rate for home owners?", lambda d: d.person_home_ownership == "OWN"),
    ("Default rate for borrowers with a mortgage?", lambda d: d.person_home_ownership == "MORTGAGE"),
    ("Default rate for medical loans?", lambda d: d.loan_intent == "MEDICAL"),
    ("Default rate for education loans?", lambda d: d.loan_intent == "EDUCATION"),
    ("Default rate for venture loans?", lambda d: d.loan_intent == "VENTURE"),
    ("Default rate for personal loans?", lambda d: d.loan_intent == "PERSONAL"),
    ("Default rate for home improvement loans?", lambda d: d.loan_intent == "HOMEIMPROVEMENT"),
    ("Default rate for applicants with a previous default?", lambda d: d.cb_person_default_on_file == "Y"),
    ("Default rate for grade A loans?", lambda d: d.loan_grade == "A"),
    ("Default rate for grade D loans?", lambda d: d.loan_grade == "D"),
    ("Default rate for grade G loans?", lambda d: d.loan_grade == "G"),
    ("Default rate for renters?", lambda d: d.person_home_ownership == "RENT"),
    ("Default rate for renters with a previous default?", lambda d: (d.person_home_ownership == "RENT") & (d.cb_person_default_on_file == "Y")),
    ("Default rate for owners taking medical loans?", lambda d: (d.person_home_ownership == "OWN") & (d.loan_intent == "MEDICAL")),
    ("Default rate for mortgage holders with education loans?", lambda d: (d.person_home_ownership == "MORTGAGE") & (d.loan_intent == "EDUCATION")),
    ("Default rate for grade B renters?", lambda d: (d.loan_grade == "B") & (d.person_home_ownership == "RENT")),
    ("Default rate for renters with venture loans?", lambda d: (d.person_home_ownership == "RENT") & (d.loan_intent == "VENTURE")),
    ("Default rate for grade C personal loans?", lambda d: (d.loan_grade == "C") & (d.loan_intent == "PERSONAL")),
    ("Default rate for owners with a previous default?", lambda d: (d.person_home_ownership == "OWN") & (d.cb_person_default_on_file == "Y")),
]


def qa_correct(question, answer, mask_fn, df):
    d = df[mask_fn(df)]
    return f"{100 * d.loan_status.mean():.1f}%" in answer and f"{len(d):,} loans" in answer


def run(n=100, seed=7, llm=None):
    llm = llm or genai.StubLLM()
    df, _ = cr.clean(cr.load_raw())
    Xtr, Xte, ytr, yte = cr.split(df)
    pipe = cr.make_pipeline("gb", False).fit(Xtr, ytr)
    th = json.load(open(REP / "results.json"))["threshold"]
    S = Xte.sample(n, random_state=seed)
    g = explain.grouped(explain.shap_matrix(pipe, S, Xtr.sample(100, random_state=cr.SEED)), cr.feature_names(pipe))
    p = pipe.predict_proba(S)[:, 1]
    res = {"faithful": 0, "numbers": 0, "protected": 0, "consistent": 0}
    samples = []
    for i, (idx, row) in enumerate(S.iterrows()):
        payload, factors, band = explain_one(llm, row, p[i], g.iloc[i], th)
        prompt = make_prompt(payload)
        a, b = llm.complete(prompt), llm.complete(prompt)
        genai.log_call("explain", prompt, a, llm.name)
        res["faithful"] += check_faithful(a, payload); res["numbers"] += check_numbers(a, payload)
        res["protected"] += check_protected(a); res["consistent"] += (a == b)
        if i < 3:
            samples.append(genai.credit_memo(row, p[i], band, factors, a, llm.name))
    qa_ok = 0
    for q, m in QA:
        ans = llm.answer(q, df); genai.log_call("qa", q, ans, llm.name)
        qa_ok += qa_correct(q, ans, m, df)
    out = {"llm": llm.name, "applicants": n, **res, "qa_questions": len(QA), "qa_correct": qa_ok}
    (REP / "genai_results.json").write_text(json.dumps(out, indent=2))
    (REP / "sample_credit_memos.md").write_text("\n\n---\n\n".join(samples) + "\n")
    print(out)
    return out


if __name__ == "__main__":
    log = cr.ROOT / "logs" / "llm_calls.jsonl"
    log.unlink(missing_ok=True)
    run()
