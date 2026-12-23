import json
import pandas as pd
import credit_risk as cr
import independent_check

REP = cr.ROOT / "reports"


def test_no_guide_check_differs_and_counts_add_up():
    c = pd.read_csv(REP / "guide_checks.csv")
    assert (c.status != "differ").all()
    assert len(c) == json.load(open(REP / "results.json"))["n_guide_checks"]


def test_all_model_tests_pass():
    t = pd.read_csv(REP / "model_tests.csv")
    assert t["pass"].all() and len(t) == 13


def test_shap_sign_checks_pass():
    assert pd.read_csv(REP / "shap_sign_checks.csv")["pass"].all()


def test_independent_check_passes():
    assert independent_check.main()


def test_decision_bands_are_ordered_by_risk():
    b = json.load(open(REP / "results.json"))["threshold"]["bands"]
    rates = [x["default_rate"] for x in b]
    assert rates == sorted(rates) and b[0]["band"] == "Approve" and b[-1]["band"] == "Decline"
