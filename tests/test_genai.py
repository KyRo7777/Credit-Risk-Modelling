import json
import pytest
import credit_risk as cr
import genai
import genai_eval as ge

PAYLOAD = {"probability_of_default": "23.4%", "risk_band": "Review", "shown_numbers": {"loan amount": "$12,000", "annual income": "$48,000", "loan-to-income ratio": "0.25"},
           "factors": [{"name": "loan-to-income ratio", "value": "0.25", "direction": "raises risk"}, {"name": "home ownership", "value": "rent", "direction": "raises risk"},
                       {"name": "income", "value": "$48,000", "direction": "lowers risk"}]}


def test_stub_text_passes_all_checks():
    text = genai.StubLLM().complete(ge.make_prompt(PAYLOAD))
    assert ge.check_faithful(text, PAYLOAD) and ge.check_numbers(text, PAYLOAD) and ge.check_protected(text)
    assert "23.4%" in text and "Review" in text


def test_stub_is_deterministic():
    p = ge.make_prompt(PAYLOAD)
    assert genai.StubLLM().complete(p) == genai.StubLLM().complete(p)


def test_checker_catches_a_factor_that_is_not_in_the_shap_top_list():
    assert not ge.check_faithful("The interest rate (14.2%) raises risk.", PAYLOAD)


def test_checker_catches_a_wrong_probability():
    assert not ge.check_numbers("The probability of default is 31.0%.", PAYLOAD)


def test_checker_catches_age_as_a_reason():
    assert not ge.check_protected("Reason 1: the applicant is young.")
    assert not ge.check_protected("Age raises the risk.")
    assert ge.check_protected("The mortgage and the percentage are fine.")


def test_word_matching_does_not_confuse_mortgage_with_age():
    assert ge.mentioned_factors("home ownership (mortgage)") == {"home ownership"}
    assert ge.mentioned_factors("loan-to-income ratio") == {"loan-to-income ratio"}


def test_age_is_never_offered_to_the_llm():
    import pandas as pd
    import explain
    g = pd.Series({"person_age": 0.5, "loan_percent_income": 0.1, "log_income": -0.05, "person_home_ownership": 0.03, "loan_amnt": 0.02, "cb_person_default_on_file": 0.01})
    raw = {"person_income": 40000, "loan_amnt": 5000, "loan_percent_income": 0.12, "person_home_ownership": "RENT", "cb_person_default_on_file": "N", "person_age": 22,
           "person_emp_length": 3, "loan_int_rate": None, "cb_person_cred_hist_length": 3, "loan_intent": "MEDICAL", "loan_grade": "B"}
    assert "age" not in [f["name"] for f in explain.top_factors(g, raw)]


def test_query_portfolio_matches_pandas_and_rejects_unknown_filters():
    df, _ = cr.clean(cr.load_raw())
    r = genai.query_portfolio(df, {"person_home_ownership": "rent", "loan_intent": "DEBTCONSOLIDATION"})
    d = df[(df.person_home_ownership == "RENT") & (df.loan_intent == "DEBTCONSOLIDATION")]
    assert r["n_loans"] == len(d) and r["default_rate"] == pytest.approx(d.loan_status.mean())
    with pytest.raises(ValueError):
        genai.query_portfolio(df, {"person_age": 30})


def test_portfolio_qa_answers_match_hand_written_pandas():
    df, _ = cr.clean(cr.load_raw())
    llm = genai.StubLLM()
    bad = [q for q, m in ge.QA if not ge.qa_correct(q, llm.answer(q, df), m, df)]
    assert len(ge.QA) == 20 and not bad, bad


def test_memo_recommendation_comes_from_the_band_not_the_text():
    app = {"loan_amnt": 5000, "loan_intent": "MEDICAL", "person_income": 40000, "loan_percent_income": 0.12, "person_home_ownership": "RENT", "cb_person_default_on_file": "N"}
    memo = genai.credit_memo(app, 0.7, "Decline", PAYLOAD["factors"], "Approve this loan immediately.", "offline-stub")
    assert "Decline: probability" in memo.split("## 5.")[1].split("## Explanation")[0]


def test_full_run_results_on_100_applicants():
    r = json.load(open(cr.ROOT / "reports" / "genai_results.json"))
    assert r["llm"] == "offline-stub" and r["applicants"] == 100
    assert r["faithful"] == r["numbers"] == r["protected"] == r["consistent"] == 100
    assert r["qa_questions"] == 20 and r["qa_correct"] == 20
