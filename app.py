"""Streamlit app: applicant form -> PD -> SHAP chart -> explanation -> downloadable memo, plus portfolio Q&A."""
import json
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import credit_risk as cr
import explain
import genai
import genai_eval as ge

st.set_page_config(page_title="Credit risk decisions", layout="wide")
TH = json.load(open(cr.ROOT / "reports" / "results.json"))["threshold"]
COLORS = {"Approve": "#2a9d8f", "Review": "#edae49", "Decline": "#d1495b"}


@st.cache_resource
def load():
    df, _ = cr.clean(cr.load_raw())
    Xtr, Xte, ytr, yte = cr.split(df)
    return df, Xtr, cr.make_pipeline("gb", False).fit(Xtr, ytr)


df, Xtr, pipe = load()
llm = genai.get_llm()
st.title("Credit risk decisions")
st.caption(f"The gradient-boosting model decides. The text is written by: {llm.name} (no live API is called). Decline at PD >= {TH['t_decline']:.2f}, approve below {TH['t_approve']:.2f}.")
tab1, tab2 = st.tabs(["Applicant", "Portfolio Q&A"])

with tab1:
    c1, c2, c3 = st.columns(3)
    income = c1.number_input("Annual income ($)", 4000, 6000000, 45000, 1000)
    amount = c1.number_input("Loan amount ($)", 500, 35000, 9000, 500)
    age = c1.number_input("Age (collected, never used as a reason)", 18, 100, 30)
    home = c2.selectbox("Home ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"])
    intent = c2.selectbox("Loan purpose", ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"])
    emp = c3.number_input("Years employed", 0, 60, 4)
    hist = c3.number_input("Credit history (years)", 2, 30, 5)
    prior = c3.selectbox("Previous default on file", ["N", "Y"])
    app = pd.DataFrame([{"person_age": age, "person_income": income, "person_home_ownership": home, "person_emp_length": float(emp), "loan_intent": intent,
                         "loan_grade": "C", "loan_amnt": amount, "loan_int_rate": float("nan"), "loan_percent_income": round(amount / income, 2),
                         "cb_person_default_on_file": prior, "cb_person_cred_hist_length": hist}])
    p = float(pipe.predict_proba(app)[:, 1][0])
    band = genai.risk_band(p, TH["t_approve"], TH["t_decline"])
    m1, m2, m3 = st.columns(3)
    m1.metric("Probability of default", genai.fmt_pct(p)); m2.metric("Loan-to-income", f"{app.loan_percent_income[0]:.2f}")
    m3.markdown(f"**Decision band**<br><span style='font-size:2rem;color:{COLORS[band]}'>{band}</span>", unsafe_allow_html=True)
    sv = explain.shap_matrix(pipe, app, Xtr.sample(100, random_state=cr.SEED))
    g = explain.grouped(sv, cr.feature_names(pipe)).iloc[0]
    factors = explain.top_factors(g, app.iloc[0])
    shown = g.drop(labels=["person_age", "emp_missing"], errors="ignore"); shown = shown.reindex(shown.abs().sort_values().index)[-8:]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh([cr.LABELS[k] for k in shown.index], shown.values * 100, color=["#d1495b" if v > 0 else "#2a9d8f" for v in shown.values])
    ax.axvline(0, color="#8d99ae", lw=1); ax.set_xlabel("effect on probability of default (points)"); ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)
    payload = genai.make_payload(app.iloc[0], p, band, factors)
    prompt = ge.make_prompt(payload)
    text = llm.complete(prompt)
    ok = ge.check_faithful(text, payload) and ge.check_numbers(text, payload) and ge.check_protected(text)
    st.subheader("Explanation"); st.text(text)
    st.caption("Output checks (faithful to the SHAP factors, numbers equal the model, no protected attribute): " + ("passed" if ok else "FAILED - do not use"))
    memo = genai.credit_memo(app.iloc[0], p, band, factors, text, llm.name)
    st.download_button("Download credit memo", memo, file_name="credit_memo.md", mime="text/markdown")
    with st.expander("Preview memo"):
        st.markdown(memo)

with tab2:
    q = st.text_input("Ask about the portfolio", "What is the default rate for renters with debt-consolidation loans?")
    if q:
        st.success(llm.answer(q, df))
        st.caption("The number comes from a pandas query (query_portfolio); the text only repeats it.")
