"""GenAI layer. The PD model decides; the LLM only explains, and every output is checked."""
import json
import re
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from credit_risk import LABELS

ROOT = Path(__file__).resolve().parent
PROMPTS = ROOT / "prompts"
PROTECTED = ["age"]                      # never a reason in any explanation
FILTER_COLUMNS = ["person_home_ownership", "loan_intent", "loan_grade", "cb_person_default_on_file"]
TOOL_SPEC = {"name": "query_portfolio",
             "description": "Default rate and loan count for a filtered slice of the loan portfolio.",
             "input_schema": {"type": "object", "properties": {
                 c: {"type": "string"} for c in FILTER_COLUMNS} | {
                 "loan_percent_income_min": {"type": "number"}, "loan_percent_income_max": {"type": "number"}}}}


def load_prompt(name):
    return (PROMPTS / f"{name}.txt").read_text()


def risk_band(pd_, t_approve, t_decline):
    return "Approve" if pd_ < t_approve else ("Review" if pd_ < t_decline else "Decline")


def fmt_pct(x):
    return f"{100 * x:.1f}%"


def fmt_money(x):
    return f"${x:,.0f}"


def make_payload(app, pd_, band, factors):
    """Everything the LLM may see. `factors` are the top-5 SHAP factors (age excluded)."""
    show = {"loan amount": fmt_money(app["loan_amnt"]), "annual income": fmt_money(app["person_income"]),
            "loan-to-income ratio": f"{app['loan_percent_income']:.2f}"}
    return {"probability_of_default": fmt_pct(pd_), "risk_band": band, "shown_numbers": show,
            "factors": [{"name": f["name"], "value": f["value"], "direction": f["direction"]} for f in factors]}


def query_portfolio(df, filters):
    """The only data tool the LLM can call. pandas does the work, the LLM just summarises."""
    d = df
    for k, v in filters.items():
        if k in FILTER_COLUMNS:
            d = d[d[k].astype(str).str.upper() == str(v).upper()]
        elif k == "loan_percent_income_min":
            d = d[d["loan_percent_income"] >= v]
        elif k == "loan_percent_income_max":
            d = d[d["loan_percent_income"] < v]
        else:
            raise ValueError(f"unsupported filter {k}")
    return {"filters": filters, "n_loans": int(len(d)),
            "default_rate": float(d["loan_status"].mean()) if len(d) else None}


KEYWORDS = [("person_home_ownership", "RENT", r"\brent(er|ers|ing)?\b"), ("person_home_ownership", "OWN", r"\bown(er|ers)?\b"),
            ("person_home_ownership", "MORTGAGE", r"\bmortgage\b"), ("loan_intent", "DEBTCONSOLIDATION", r"debt[ -]?consolidation"),
            ("loan_intent", "MEDICAL", r"\bmedical\b"), ("loan_intent", "EDUCATION", r"\beducation\b"),
            ("loan_intent", "VENTURE", r"\bventure\b"), ("loan_intent", "PERSONAL", r"\bpersonal\b"),
            ("loan_intent", "HOMEIMPROVEMENT", r"home[ -]?improvement"), ("cb_person_default_on_file", "Y", r"previous(ly)? default|prior default")]


class StubLLM:
    """Offline, deterministic stand-in for the LLM. It reads only the prompt it is given."""
    name = "offline-stub"

    def complete(self, prompt):
        p = json.loads(prompt.split("PAYLOAD:\n", 1)[1])
        up = [f for f in p["factors"] if f["direction"] == "raises risk"]
        reasons = (up + [f for f in p["factors"] if f["direction"] != "raises risk"])[:4]
        lines = [f"The model estimates a probability of default of {p['probability_of_default']}, "
                 f"which puts this application in the {p['risk_band']} band.",
                 "The main factors behind the estimate are: " + "; ".join(
                     f"{f['name']} ({f['value']}) {f['direction']}" for f in p["factors"]) + ".",
                 "Reasons:"]
        lines += [f"{i}. {f['name'][0].upper() + f['name'][1:]} ({f['value']}) {f['direction']}." for i, f in enumerate(reasons, 1)]
        return "\n".join(lines)

    def answer(self, question, df):
        filters = {}
        for col, val, pat in KEYWORDS:
            if re.search(pat, question, re.I):
                filters[col] = val
        m = re.search(r"grade\s+([A-G])\b", question, re.I)
        if m:
            filters["loan_grade"] = m.group(1).upper()
        res = query_portfolio(df, filters)
        return summarise(res)


def summarise(res):
    f = ", ".join(f"{k}={v}" for k, v in res["filters"].items()) or "all loans"
    if res["default_rate"] is None:
        return f"No loans match ({f})."
    return f"Default rate for {f}: {fmt_pct(res['default_rate'])} across {res['n_loans']:,} loans."


class ExternalLLM:
    """Adapter for a live chat model. NOT used or tested in this repo (no live API was called).
    Give it chat(prompt) -> text, and optionally chat_tools(question, tool_spec, tool_fn) -> text for the tool-use loop."""
    name = "external"

    def __init__(self, chat, chat_tools=None):
        self.chat, self.chat_tools = chat, chat_tools

    def complete(self, prompt):
        return self.chat(prompt)

    def answer(self, question, df):
        if self.chat_tools is None:
            raise NotImplementedError("pass chat_tools to use portfolio Q&A with a live model")
        return self.chat_tools(load_prompt("qa_v1").replace("{question}", question), TOOL_SPEC, lambda filters: query_portfolio(df, filters))


def get_llm():
    """The offline stub. Swap in ExternalLLM(...) to use a live model."""
    return StubLLM()


def log_call(kind, prompt, response, llm_name, path=ROOT / "logs" / "llm_calls.jsonl"):
    path.parent.mkdir(exist_ok=True)
    rec = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "kind": kind, "llm": llm_name,
           "prompt": prompt, "response": response}
    with open(path, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def credit_memo(app, pd_, band, factors, explanation, llm_name):
    """Fixed template. The recommendation comes from the band rule, never from the LLM."""
    risks = [f for f in factors if f["direction"] == "raises risk"]
    mits = [f for f in factors if f["direction"] != "raises risk"]
    rec = {"Approve": "Approve: probability of default is below the approval threshold.",
           "Review": "Refer to a credit officer: probability of default is between the approval and decline thresholds.",
           "Decline": "Decline: probability of default is at or above the decline threshold."}[band]
    lines = ["# Credit memo", "",
             "## 1. Profile",
             f"- Loan requested: {fmt_money(app['loan_amnt'])} for {str(app['loan_intent']).lower().replace('debtconsolidation', 'debt consolidation').replace('homeimprovement', 'home improvement')}",
             f"- Annual income: {fmt_money(app['person_income'])} (loan-to-income {app['loan_percent_income']:.2f})",
             f"- Home ownership: {str(app['person_home_ownership']).lower()}; previous default on file: {'yes' if app['cb_person_default_on_file'] == 'Y' else 'no'}",
             "", "## 2. Probability of default and band", f"- Probability of default: {fmt_pct(pd_)}", f"- Risk band: {band}", "",
             "## 3. Key risks"] + ([f"- {f['name'].capitalize()} ({f['value']})" for f in risks] or ["- None among the top factors"]) + \
            ["", "## 4. Mitigants"] + ([f"- {f['name'].capitalize()} ({f['value']})" for f in mits] or ["- None among the top factors"]) + \
            ["", "## 5. Recommendation (from the decision rule)", f"- {rec}", "", "## Explanation", explanation, "",
             f"_The probability and band come from the PD model. The explanation was written by: {llm_name}._"]
    return "\n".join(lines)
