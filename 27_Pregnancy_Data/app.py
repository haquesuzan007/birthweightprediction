from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Birthweight Regression Dashboard",
    layout="wide"
)

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(circle at 10% 10%, #ffe4dc 0, transparent 28%),
            radial-gradient(circle at 90% 15%, #d9f4ff 0, transparent 30%),
            linear-gradient(135deg, #fdfbff 0%, #edf7ff 48%, #fff4ed 100%);
    }

    [data-testid="stSidebar"] {
        background:
            linear-gradient(180deg, #102a43 0%, #163f5a 55%, #1d5967 100%);
        border-right: 1px solid #315d73;
    }

    [data-testid="stSidebar"] [data-baseweb="select"] *,
    [data-testid="stSidebar"] [data-baseweb="input"] * {
        color: #173b57;
    }

    [data-testid="stSidebar"] input {
        color: #173b57 !important;
        -webkit-text-fill-color: #173b57 !important;
        background-color: #ffffff !important;
    }

    [data-testid="stSidebar"] [data-testid="stNumberInput"] {
        background-color: #ffffff;
        border-radius: 8px;
    }

    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] label *,
    [data-testid="stSidebar"] label p,
    [data-testid="stSidebar"] label span,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"],
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] *,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }

    [data-testid="stSidebar"] [data-baseweb="input"] input,
    [data-testid="stSidebar"] input[type="number"] {
        color: #111111 !important;
        -webkit-text-fill-color: #111111 !important;
        opacity: 1 !important;
    }

    [data-testid="stSidebar"] [data-baseweb="select"] {
        background-color: #ffffff !important;
    }

    [data-testid="stSidebar"] [data-baseweb="select"] div,
    [data-testid="stSidebar"] [data-baseweb="select"] span {
        color: #111111 !important;
        -webkit-text-fill-color: #111111 !important;
    }

    .sidebar-title {
        color: #ffffff;
        font-size: 1.55rem;
        font-weight: 750;
        line-height: 1.15;
        margin: 0 0 1.15rem 0;
        padding: 0.25rem 0 0 0;
        white-space: normal;
        overflow-wrap: anywhere;
    }

    .feature-label {
        color: #ffffff !important;
        font-size: 1.04rem;
        font-weight: 650;
        line-height: 1.2;
        margin: 0.75rem 0 0.35rem 0;
        padding: 0;
        white-space: normal;
        overflow-wrap: anywhere;
    }

    [data-testid="stNumberInput"] label,
    [data-testid="stNumberInput"] [data-testid="stWidgetLabel"] {
        display: none !important;
    }

    label:has(+ [data-testid="stNumberInput"]) {
        display: none !important;
    }

    h1, h2, h3 {
        color: #173b57;
        font-weight: 750;
    }

    .hero {
        background:
            linear-gradient(120deg, #102a43 0%, #1d5967 55%, #f9735b 100%);
        border-radius: 22px;
        padding: 2.1rem 2.4rem;
        margin-bottom: 1.3rem;
        color: white;
        box-shadow: 0 12px 30px rgba(16, 42, 67, 0.22);
    }

    .hero h1 {
        color: white;
        font-size: 2.35rem;
        margin-bottom: 0.35rem;
    }

    .hero p {
        color: #e8f5fa;
        font-size: 1.05rem;
        margin: 0;
    }

    [data-testid="stMetric"] {
        background:
            linear-gradient(145deg, #ffffff 0%, #f2fbff 100%);
        border: 1px solid #cde7f2;
        border-radius: 16px;
        padding: 18px;
        box-shadow: 0 7px 18px rgba(29, 89, 103, 0.12);
    }

    [data-testid="stMetricLabel"] {
        color: #315d73;
        font-weight: 650;
    }

    [data-testid="stMetricValue"] {
        color: #f9735b;
        font-weight: 750;
    }

    [data-testid="stDataFrame"] {
        background: white;
        border: 1px solid #dceaf1;
        border-radius: 14px;
        padding: 8px;
        box-shadow: 0 5px 14px rgba(16, 42, 67, 0.08);
    }

    [data-testid="stButton"] > button {
        background:
            linear-gradient(90deg, #f9735b 0%, #f6a84d 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.65rem 1.35rem;
        font-weight: 700;
        box-shadow: 0 5px 14px rgba(249, 115, 91, 0.30);
    }

    [data-testid="stButton"] > button:hover {
        background:
            linear-gradient(90deg, #df5f48 0%, #e49235 100%);
        color: white;
        transform: translateY(-1px);
    }

    [data-testid="stAlert"] {
        border-radius: 12px;
        border-left-width: 5px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="hero">
        <h1>Birthweight Regression Dashboard</h1>
        <p>
            Explore pregnancy inputs, review model performance,
            and predict birthweight with the tuned Ridge model.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

metric_one, metric_two, metric_three = st.columns(3)

with metric_one:
    st.metric("Test MAE", "12.202 oz")

with metric_two:
    st.metric("Test RMSE", "15.630 oz")

with metric_three:
    st.metric("Test R²", "0.274")

model_candidates = [
    Path(__file__).resolve().parent
    / "birthweight_ridge_model.joblib",
    Path(__file__).resolve().parent.parent
    / ".mta"
    / "birthweight_ridge_model.joblib",
    Path.cwd()
    / "birthweight_ridge_model.joblib"
]

model_path = next(
    (path for path in model_candidates if path.exists()),
    None
)

if model_path is None:
    st.error(
        "birthweight_ridge_model.joblib was not found. "
        "Place app.py in the same folder as the model file."
    )
else:
    loaded_model = joblib.load(model_path)

    st.success(
        f"Model loaded successfully from: {model_path}"
    )

    st.sidebar.markdown(
        '<div class="sidebar-title">Enter Pregnancy Information</div>',
        unsafe_allow_html=True
    )

    st.sidebar.markdown(
        '<div class="feature-label">Gestation days</div>',
        unsafe_allow_html=True
    )

    gestation = st.sidebar.number_input(
        "Gestation days",
        min_value=100,
        max_value=400,
        value=280,
        step=1
    )

    st.sidebar.markdown(
        '<div class="feature-label">Parity</div>',
        unsafe_allow_html=True
    )

    parity = st.sidebar.number_input(
        "Parity",
        min_value=0,
        max_value=10,
        value=0,
        step=1
    )

    st.sidebar.markdown(
        '<div class="feature-label">Mother\'s age</div>',
        unsafe_allow_html=True
    )

    age = st.sidebar.number_input(
        "Mother's age",
        min_value=15,
        max_value=60,
        value=27,
        step=1
    )

    st.sidebar.markdown(
        '<div class="feature-label">Mother\'s height (inches)</div>',
        unsafe_allow_html=True
    )

    height = st.sidebar.number_input(
        "Mother's height (inches)",
        min_value=50,
        max_value=80,
        value=64,
        step=1
    )

    st.sidebar.markdown(
        '<div class="feature-label">Mother\'s weight (lb)</div>',
        unsafe_allow_html=True
    )

    weight = st.sidebar.number_input(
        "Mother's weight (lb)",
        min_value=50,
        max_value=300,
        value=125,
        step=1
    )

    smoke = st.sidebar.selectbox(
        "Smoker?",
        options=[0, 1],
        format_func=lambda value: "No" if value == 0 else "Yes"
    )

    features = [
        "gestation",
        "parity",
        "age",
        "height",
        "weight",
        "smoke"
    ]

    input_data = pd.DataFrame(
        [[
            gestation,
            parity,
            age,
            height,
            weight,
            smoke
        ]],
        columns=features
    )

    st.subheader("Prediction Input")

    st.dataframe(input_data, use_container_width=True)

    if st.button("Predict Birthweight"):
        prediction = loaded_model.predict(input_data)[0]

        st.metric(
            "Predicted Birthweight",
            f"{prediction:.2f} oz"
        )