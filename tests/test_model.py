import numpy as np
import credit_risk as cr


def data():
    df, _ = cr.clean(cr.load_raw())
    return df, *cr.split(df)


def test_split_is_stratified_80_20():
    df, Xtr, Xte, ytr, yte = data()
    assert len(Xte) == round(0.2 * len(df)) and abs(ytr.mean() - yte.mean()) < 0.001
    assert not set(Xtr.index) & set(Xte.index)


def test_imputation_is_learned_on_training_rows_only():
    df, Xtr, Xte, ytr, yte = data()
    fb = cr.FeatureBuilder().fit(Xtr)
    assert fb.grade_median_ == Xtr.groupby("loan_grade")["loan_int_rate"].median().to_dict()
    assert fb.grade_median_ != Xte.groupby("loan_grade")["loan_int_rate"].median().to_dict()
    out = fb.transform(Xte)
    assert out["loan_int_rate"].notna().all() and out["person_emp_length"].notna().all()


def test_without_grade_model_has_no_grade_or_rate_columns():
    df, Xtr, Xte, ytr, yte = data()
    p = cr.make_pipeline("gb", False).fit(Xtr, ytr)
    names = " ".join(cr.feature_names(p))
    assert "loan_grade" not in names and "loan_int_rate" not in names


def test_with_grade_model_uses_ordinal_grade_and_rate():
    df, Xtr, Xte, ytr, yte = data()
    names = cr.feature_names(cr.make_pipeline("lr", True).fit(Xtr, ytr))
    assert "loan_grade" in names and "loan_int_rate" in names


def test_gradient_boosting_beats_logistic_regression_and_clears_0_9():
    df, Xtr, Xte, ytr, yte = data()
    gb = cr.metrics(yte, cr.make_pipeline("gb", False).fit(Xtr, ytr).predict_proba(Xte)[:, 1])["roc_auc"]
    lr = cr.metrics(yte, cr.make_pipeline("lr", False).fit(Xtr, ytr).predict_proba(Xte)[:, 1])["roc_auc"]
    assert gb > 0.90 and gb > lr + 0.05


def test_pipeline_is_reproducible():
    df, Xtr, Xte, ytr, yte = data()
    a = cr.make_pipeline("gb", False).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    b = cr.make_pipeline("gb", False).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    assert np.allclose(a, b)


def test_psi_is_zero_for_identical_scores_and_large_for_shifted_ones():
    x = np.random.default_rng(0).random(5000)
    assert cr.psi(x, x) < 1e-6 and cr.psi(x, x * 0.5) > 0.25


def test_cost_threshold_beats_half_and_beats_approving_everyone():
    y = np.array([0] * 800 + [1] * 200); rng = np.random.default_rng(1)
    p = np.clip(0.2 + 0.5 * y + rng.normal(0, 0.15, 1000), 0, 1)
    t, cost, _, _ = cr.best_threshold(y, p)
    assert t < 0.5 and cost < 5 * y.sum()
