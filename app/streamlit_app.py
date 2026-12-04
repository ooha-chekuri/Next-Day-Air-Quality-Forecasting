"""Streamlit dashboard for historical AQI forecasts and research evaluation."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from configs import config  # noqa: E402
from src.inference import load_bundle, predict_origin  # noqa: E402


st.set_page_config(page_title="Indian City AQI Forecasting", page_icon="🌫️", layout="wide")


def _apply_theme():
    st.markdown(
        """
        <style>
        :root {
            color-scheme: light;
            --ink: #16313a;
            --muted: #587078;
            --teal: #087e82;
            --mint: #e9f5f1;
            --line: #dce8e5;
        }
        .stApp {
            --text-color: #16313a;
            --background-color: #ffffff;
            --secondary-background-color: #f0f7f5;
            --primary-color: #087e82;
            color-scheme: light;
            color: var(--ink);
            background: linear-gradient(180deg, #f4faf8 0, #ffffff 310px);
        }
        .block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
        h1, h2, h3 { color: var(--ink) !important; letter-spacing: -0.025em; }
        [data-testid="stHeader"] { background: rgba(255, 255, 255, .92); }
        [data-testid="stSidebar"] { background: #f0f7f5; border-right: 1px solid var(--line); }
        [data-testid="stSidebar"] * { color: var(--ink); }
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        [data-testid="stDateInput"] input {
            color: var(--ink) !important;
            background: #ffffff !important;
            border-color: #bfd3ce !important;
        }
        [data-baseweb="select"] svg { fill: var(--muted); }
        [data-testid="stMetric"] {
            background: #ffffff; border: 1px solid var(--line); border-radius: 14px;
            padding: 16px 18px; box-shadow: 0 4px 14px rgba(22, 49, 58, .045);
        }
        [data-testid="stMetricLabel"] p { color: var(--muted); font-weight: 600; }
        [data-testid="stMetricValue"] { color: var(--teal); }
        .stButton > button[kind="primary"] {
            background: var(--teal); border-color: var(--teal); border-radius: 10px;
            padding: .65rem 1.1rem; font-weight: 650;
        }
        .stButton > button[kind="primary"]:hover { background: #06696d; border-color: #06696d; }
        [data-testid="stTabs"] button { font-weight: 600; }
        [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
        .aqi-hero {
            background: linear-gradient(115deg, #123f49, #087e82 72%, #2b9c8e);
            color: white; border-radius: 20px; padding: 27px 32px; margin: 0 0 24px;
            box-shadow: 0 12px 30px rgba(8, 126, 130, .16);
        }
        .aqi-hero h1 { color: white; margin: 0 0 6px; font-size: 2rem; }
        .aqi-hero p { color: #d8f0eb; margin: 0; font-size: 1rem; }
        .section-note { color: var(--muted); margin-top: -.5rem; margin-bottom: 1rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading saved models and historical data…")
def _bundle():
    return load_bundle(PROJECT_ROOT)


@st.cache_data
def _csv(path: str):
    file = PROJECT_ROOT / path
    return pd.read_csv(file) if file.exists() else pd.DataFrame()


def _health_message(category: str | None) -> str:
    messages = {
        "Good": "Air quality is considered good; expected health impact is minimal.",
        "Satisfactory": "Sensitive people may experience minor breathing discomfort.",
        "Moderate": "People with asthma, lung or heart conditions may experience breathing discomfort.",
        "Poor": "Prolonged exposure may cause breathing discomfort, especially for sensitive groups.",
        "Very Poor": "Prolonged exposure may increase respiratory effects for many people.",
        "Severe": "Health effects may occur in healthy people and can be more serious for people with existing conditions.",
    }
    return messages.get(category, "No category-specific message is available.")


def _show_image(relative: str, caption: str | None = None):
    path = PROJECT_ROOT / relative
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)


def prediction_page(bundle):
    st.header("Next-day AQI category prediction")
    st.markdown('<p class="section-note">Explore a historical forecast using pollutant and AQI data available on the selected date.</p>', unsafe_allow_html=True)
    city_col, date_col = st.columns([1, 1], gap="large")
    city = city_col.selectbox("City", config.EXPECTED_SELECTED_CITIES)
    city_dates = pd.to_datetime(bundle.raw.loc[bundle.raw.City.eq(city), "Date"]).sort_values().unique()
    if len(city_dates) == 0:
        st.error("No historical dates are available for this city.")
        return
    dates = pd.DatetimeIndex(city_dates)
    available_dates = set(dates.date)
    chosen_date = date_col.date_input("Prediction-origin date", value=dates.max().date(),
                                      min_value=dates.min().date(), max_value=dates.max().date())
    if chosen_date not in available_dates:
        st.warning("This city has no raw observation on that date. Choose a date with a historical record.")
        return
    date = pd.Timestamp(chosen_date)
    if st.button("Generate next-day predictions", type="primary", use_container_width=True):
        try:
            result = predict_origin(bundle, city, date)
        except Exception as exc:
            st.error(f"Could not create a prediction: {exc}")
            return
        st.subheader(f"Forecast · {result['origin_date']} → {result['target_date']}")
        current_cols = st.columns(2)
        current_cols[0].metric("Current-day AQI", "Unavailable" if result["current_aqi"] is None else f"{result['current_aqi']:.0f}")
        current_cols[1].metric("Current-day category", result["current_category"] or "Unavailable")
        next_aqi = "unavailable" if result["actual_next_aqi"] is None else f"{result['actual_next_aqi']:.0f}"
        next_category = result["actual_next_category"] or "unavailable"
        st.markdown(f"**Actual next-day observation:** AQI {next_aqi}; category {next_category}.")
        xgb_category = result["predictions"].get("xgboost")
        st.markdown("**General health information for the XGBoost category:** " +
                    (_health_message(xgb_category) if xgb_category else "Category unavailable."))
        st.caption("General informational guidance only; this is not personalized medical advice.")

        model_names = ["persistence", "random_forest", "xgboost", "tcn_30d", "tcn_60d"]
        cards = st.columns(len(model_names))
        pretty = {"persistence": "Persistence", "random_forest": "Random Forest",
                  "xgboost": "XGBoost", "tcn_30d": "TCN · 30 days", "tcn_60d": "TCN · 60 days"}
        for col, name in zip(cards, model_names):
            prediction = result["predictions"].get(name)
            col.metric(pretty[name], prediction or "Unavailable")
            if prediction is None and name in result["tcn_unavailable_reasons"]:
                col.caption(result["tcn_unavailable_reasons"][name])
        selected_model = st.selectbox("Probability details", model_names,
                                      format_func=lambda value: pretty[value], index=2)
        probs = result["probabilities"].get(selected_model)
        if probs is None:
            st.info("Probabilities are unavailable for this model/date. Persistence requires a known current AQI category; TCN requires a complete observed history window.")
        else:
            probability_frame = pd.DataFrame({"AQI category": list(probs), "Probability": list(probs.values())})
            st.dataframe(probability_frame.style.format({"Probability": "{:.1%}"}), hide_index=True, use_container_width=True)
            st.bar_chart(probability_frame.set_index("AQI category"))
        st.markdown("#### Important XGBoost features")
        gain = _csv("results/explainability/xgboost_gain_importance.csv")
        if not gain.empty:
            top = gain.head(8).copy()
            top["Origin value"] = top.feature.map(result["feature_values"])
            top = top.rename(columns={"feature": "Feature", "gain_share": "Gain share"})
            st.dataframe(top[["Feature", "Origin value", "Gain share"]].style.format({"Gain share": "{:.1%}"}),
                         hide_index=True, use_container_width=True)
            st.caption("Gain is a global model importance measure; it is not a local causal explanation for this forecast.")
        else:
            st.info("Feature importance is not available yet; run `python src/explainability.py`.")


def evaluation_page():
    st.header("Model evaluation")
    st.markdown('<p class="section-note">Saved results on the shared held-out test set, with category, city, period, and explainability views.</p>', unsafe_allow_html=True)
    comparison = _csv("results/metrics/model_comparison_milestone4.csv")
    if not comparison.empty:
        st.subheader("Saved test-set comparison")
        test = comparison.loc[comparison.split.eq("test")].copy()
        st.dataframe(test[["model", "n", "accuracy", "macro_f1", "weighted_f1",
                           "within_one_category_accuracy"]].style.format(
            {"accuracy": "{:.3f}", "macro_f1": "{:.3f}", "weighted_f1": "{:.3f}",
             "within_one_category_accuracy": "{:.3f}"}), hide_index=True, use_container_width=True)
    category = _csv("results/analysis/category_error_analysis.csv")
    city = _csv("results/analysis/city_wise_metrics.csv")
    period = _csv("results/analysis/period_wise_metrics.csv")
    distribution = _csv("results/analysis/period_category_distribution.csv")
    tab1, tab2, tab3, tab4 = st.tabs(["Categories", "Cities", "2020 periods", "Confusion matrices"])
    with tab1:
        if not category.empty:
            st.dataframe(category, hide_index=True, use_container_width=True)
            _show_image("results/figures/category_recall_comparison.png")
    with tab2:
        if not city.empty:
            st.dataframe(city.sort_values(["model", "macro_f1"]), hide_index=True, use_container_width=True)
            _show_image("results/figures/city_wise_macro_f1.png")
    with tab3:
        if not period.empty:
            st.dataframe(period, hide_index=True, use_container_width=True)
            st.markdown("Actual category distribution by period")
            st.dataframe(distribution, hide_index=True, use_container_width=True)
            _show_image("results/figures/period_wise_macro_f1.png")
            _show_image("results/figures/period_category_distribution.png")
            st.caption("Period comparisons are observational. Seasonality and changing category distribution are potential confounders; this analysis does not establish lockdown causality.")
    with tab4:
        for name in ("persistence", "random_forest", "xgboost", "tcn_30d", "tcn_60d"):
            _show_image(f"results/figures/confusion_{name}_test_analysis.png", name.replace("_", " ").title())
    st.subheader("XGBoost feature importance")
    _show_image("results/explainability/xgboost_gain_top20.png")
    _show_image("results/explainability/xgboost_grouped_gain.png")
    _show_image("results/explainability/shap_summary_validation.png")


def information_page(bundle):
    st.header("Project information and limitations")
    dataset_end = pd.to_datetime(bundle.raw.Date).max().date().isoformat()
    st.markdown("""
This is a historical-data-based academic research prototype for next-day AQI category classification in 17 Indian cities. It uses the saved Persistence, Random Forest, XGBoost, and TCN models; launching the app does not train or tune models.

The model inputs include pollutant and historical AQI features. **Weather variables are not included.** This app does not provide live AQI forecasts. It reports an observed next-day value only when the historical record contains one.

AQI category health text is general information and is not personalized medical advice. Consult official local guidance for current conditions.
""")
    st.info(f"The supplied dataset history ends on {dataset_end} (expected project endpoint: 2020-07-01).")
    st.caption("Dataset: Kaggle Air Quality Data in India (2015–2020), city_day.csv; the repository retains the original raw file. See README for project methodology and reproducibility commands.")


def main():
    _apply_theme()
    st.markdown(
        '<div class="aqi-hero"><h1>Air quality, one day ahead</h1>'
        '<p>Historical AQI forecasting across 17 Indian cities · research dashboard</p></div>',
        unsafe_allow_html=True,
    )
    try:
        bundle = _bundle()
    except Exception as exc:
        st.error(f"Could not load saved project artifacts: {exc}")
        st.stop()
    page = st.sidebar.radio("Navigate", ["AQI Prediction", "Model Evaluation", "Information"])
    if page == "AQI Prediction":
        prediction_page(bundle)
    elif page == "Model Evaluation":
        evaluation_page()
    else:
        information_page(bundle)


if __name__ == "__main__":
    main()
