import sys
import os
import json
import subprocess
from pathlib import Path
from contextlib import redirect_stdout

import numpy as np
import pandas as pd


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

TRAIN_PATH = (
    ROOT / "data" / "processed"
    / "train_physics_validated_features.csv"
)

MODEL_DIR = ROOT / "models" / "final_ensemble"

REPORT_DIR = ROOT / "reports"

FINAL_MODEL = "Ridge_GB_GBRawF2_CBNative_Equal"

ALIASES = ["Ridge", "GB", "GBRawF2", "CBNative"]

MODEL_NAMES = {
    "Ridge_GB_GBRawF2_CBNative_Equal": "Proposed ensemble",
    "Ridge_GB_GBRawF2_Equal": "Three-model ensemble",
    "Ridge_GBRawF2_Equal": "Two-model ensemble",
    "Gradient_Boosting_F5_log_tuned": "Gradient Boosting (Log)",
    "Gradient_Boosting_F2_raw_tuned": "Gradient Boosting (Raw)",
    "CatBoost_Native_F6_log_tuned": "CatBoost",
    "Ridge_F6_log_tuned": "Ridge Regression",
    "Dummy_Median_Training": "Median baseline",
}


def currency(value):

    return f"₹{float(value):,.0f}"


# ============================================================
# VERIFY PRODUCTION FEATURE CALCULATIONS
# ============================================================

def reproduce_calculation(actual, candidates, label):

    actual = np.asarray(actual, dtype=float)

    for name, function in candidates:

        with np.errstate(
            divide="ignore",
            invalid="ignore"
        ):

            calculated = np.asarray(
                function(),
                dtype=float
            )

        for decimals in [
            None, 12, 10, 8, 6, 5, 4, 3, 2, 1, 0
        ]:

            result = (
                calculated
                if decimals is None
                else np.round(calculated, decimals)
            )

            if np.allclose(
                actual,
                result,
                rtol=1e-10,
                atol=1e-8,
                equal_nan=True
            ):

                return name, decimals

    raise RuntimeError(
        f"Could not reproduce {label} from the "
        "historical training features. "
        "Prediction stopped to prevent inconsistent inputs."
    )


def verify_usage_features(data):

    km = data["km_driven"].to_numpy(dtype=float)

    age = data["vehicle_age"].to_numpy(dtype=float)

    log_methods = [
        ("log1p", lambda: np.log1p(km)),
        ("log", lambda: np.log(km)),
        ("log10", lambda: np.log10(1 + km)),
    ]

    annual_methods = [
        (
            "minimum_one",
            lambda: km / np.maximum(age, 1)
        ),
        (
            "age_plus_one",
            lambda: km / (age + 1)
        ),
        (
            "minimum_half",
            lambda: km / np.maximum(age, 0.5)
        ),
        (
            "positive_age",
            lambda: np.divide(
                km, age,
                out=np.full_like(km, np.nan),
                where=age > 0
            )
        ),
    ]

    # Require agreement with every original training row.
    log_rule = reproduce_calculation(
        data["log_km_driven"],
        log_methods,
        "log kilometre feature"
    )

    annual_rule = reproduce_calculation(
        data["annual_km_estimate"],
        annual_methods,
        "annual kilometre feature"
    )

    return log_rule, annual_rule


def calculate_usage(km, age, log_rule, annual_rule):

    log_name, log_decimals = log_rule
    annual_name, annual_decimals = annual_rule

    if log_name == "log1p":
        log_km = np.log1p(km)

    elif log_name == "log":
        log_km = np.log(km)

    else:
        log_km = np.log10(1 + km)

    if annual_name == "minimum_one":
        annual = km / max(age, 1)

    elif annual_name == "age_plus_one":
        annual = km / (age + 1)

    elif annual_name == "minimum_half":
        annual = km / max(age, 0.5)

    else:
        annual = km / age if age > 0 else np.nan

    if log_decimals is not None:
        log_km = np.round(log_km, log_decimals)

    if annual_decimals is not None:
        annual = np.round(annual, annual_decimals)

    return float(log_km), float(annual)


# ============================================================
# SAVED MODEL INFERENCE
# ============================================================

def prediction_worker(request):

    sys.path.insert(0, str(ROOT / "src"))

    from final_prediction_pipeline import (
        load_final_bundle,
        predict_components,
        build_candidate_predictions,
        sha256_file
    )

    from prediction_uncertainty import (
        load_interval_policy,
        estimate_price_interval
    )

    bundle = load_final_bundle(
        MODEL_DIR,
        strict_versions=True
    )

    manifest = bundle["manifest"]

    # Verify that the catalogue has not changed.
    if (
        sha256_file(TRAIN_PATH)
        != manifest["Training_Source_SHA256"]
    ):

        raise RuntimeError(
            "Training catalogue fingerprint mismatch."
        )

    data = pd.read_csv(TRAIN_PATH)

    if len(data) != 5540:
        raise RuntimeError(
            "Unexpected training catalogue size."
        )

    row_index = int(request["row_index"])
    kilometres = float(request["km_driven"])
    owner = str(request["owner"])
    seller = str(request["seller_type"])

    if not 0 <= row_index < len(data):
        raise ValueError("Invalid vehicle selection.")

    if (
        not np.isfinite(kilometres)
        or kilometres < data["km_driven"].min()
        or kilometres > data["km_driven"].max()
    ):
        raise ValueError(
            "Kilometres driven outside the supported range."
        )

    if owner not in data["owner"].dropna().unique():
        raise ValueError("Unsupported ownership category.")

    if seller not in data["seller_type"].dropna().unique():
        raise ValueError("Unsupported seller category.")

    log_rule, annual_rule = verify_usage_features(data)

    # Retrieve the original vehicle specification.
    frame = data.iloc[[row_index]].copy()

    age = float(frame["vehicle_age"].iloc[0])

    log_km, annual_km = calculate_usage(
        kilometres,
        age,
        log_rule,
        annual_rule
    )

    frame["km_driven"] = kilometres
    frame["log_km_driven"] = log_km
    frame["annual_km_estimate"] = annual_km
    frame["owner"] = owner
    frame["seller_type"] = seller

    # Never provide the target price to the models.
    frame = frame.drop(
        columns=["selling_price"],
        errors="ignore"
    )

    components = predict_components(bundle, frame)

    predictions = build_candidate_predictions(
        manifest,
        components
    )

    price = float(
        np.asarray(predictions[FINAL_MODEL]).reshape(-1)[0]
    )

    if not np.isfinite(price) or price <= 0:
        raise RuntimeError("Invalid model prediction.")

    policy = load_interval_policy()

    interval = estimate_price_interval(
        policy,
        price,
        str(frame["brand"].iloc[0]),
        str(frame["brand_model"].iloc[0]),
        coverage=90
    )

    model_prices = {
        alias: float(
            np.asarray(
                components[alias]["predicted"]
            ).reshape(-1)[0]
        )
        for alias in ALIASES
    }

    return {
        "price": price,

        "lower": float(
            interval["Estimated_Lower_Price_INR"]
        ),

        "upper": float(
            interval["Estimated_Upper_Price_INR"]
        ),

        "components": model_prices,

        "vehicle": str(frame["name"].iloc[0]),

        "known_family": bool(
            interval["Known_Vehicle_Family"]
        ),

        "verified_records": len(data)
    }


# ============================================================
# RUN INFERENCE USING ORIGINAL MACHINE LEARNING ENVIRONMENT
# ============================================================

if "--predict-json" in sys.argv:

    try:

        request = json.load(sys.stdin)

        with redirect_stdout(sys.stderr):

            response = prediction_worker(request)

        print(json.dumps(response, allow_nan=False))

    except Exception as error:

        print(json.dumps({
            "error": str(error)
        }))

        sys.exit(1)

    sys.exit(0)


# ============================================================
# STREAMLIT APPLICATION
# ============================================================

import streamlit as st
import plotly.graph_objects as go


st.set_page_config(
    page_title="CarValue AI",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed"
)


st.markdown(
    """
    <style>

    .block-container {
        max-width: 1250px;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3 {
        letter-spacing: -0.5px;
    }

    [data-testid="stMetric"] {
        background-color: #F7F9FC;
        border: 1px solid #E4E9F0;
        border-radius: 14px;
        padding: 18px;
    }

    div.stButton > button {
        border-radius: 10px;
        font-weight: 600;
        min-height: 48px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD CATALOGUE AND RESEARCH RESULTS
# ============================================================

@st.cache_data
def load_catalogue():

    columns = [
        "name",
        "brand",
        "brand_model",
        "year",
        "km_driven",
        "fuel",
        "transmission",
        "owner",
        "seller_type",
        "engine_cc",
        "max_power_bhp",
        "torque_nm",
        "seats",
        "mileage_value",
        "mileage_unit"
    ]

    catalogue = pd.read_csv(
        TRAIN_PATH,
        usecols=columns
    )

    catalogue["row_index"] = catalogue.index

    return catalogue


@st.cache_data
def load_report(relative_path):

    return pd.read_csv(
        REPORT_DIR / relative_path
    )


def display_value(value, unit=""):

    if pd.isna(value):
        return "Not available"

    if isinstance(value, (int, float, np.number)):
        return f"{value:,.2f}".rstrip("0").rstrip(".") + unit

    return str(value)


def call_model(request):

    interpreter = os.environ.get(
        "CARVALUE_MODEL_PYTHON"
    )

    if not interpreter:
        raise RuntimeError(
            "The original machine learning Python "
            "environment has not been configured. "
            "Use the provided PowerShell launch commands."
        )

    process = subprocess.run(
        [
            interpreter,
            str(Path(__file__).resolve()),
            "--predict-json"
        ],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(ROOT),
        timeout=180
    )

    try:

        result = json.loads(process.stdout.strip())

    except json.JSONDecodeError:

        raise RuntimeError(
            process.stderr[-3000:]
            or "The prediction engine did not return valid output."
        )

    if "error" in result:

        raise RuntimeError(result["error"])

    return result


def default_position(options, preferred):

    return (
        options.index(preferred)
        if preferred in options
        else 0
    )


# ============================================================
# HEADER AND NAVIGATION
# ============================================================

st.title("🚘 CarValue AI")

st.caption(
    "Machine learning based used car price estimation"
)

page = st.radio(
    "Navigation",
    [
        "Predict Price",
        "Model Performance",
        "About Project"
    ],
    horizontal=True,
    label_visibility="collapsed"
)

st.divider()


# ============================================================
# PAGE 1 — VEHICLE PRICE PREDICTION
# ============================================================

if page == "Predict Price":

    st.header("Find your car's estimated value")

    st.caption(
        "Select a vehicle and enter its usage details."
    )

    try:

        catalogue = load_catalogue()

    except Exception as error:

        st.error(f"Unable to load vehicle catalogue: {error}")

        st.stop()

    left, right = st.columns(
        [1.1, 0.9],
        gap="large"
    )

    with left:

        with st.container(border=True):

            st.subheader("Vehicle details")

            brands = sorted(
                catalogue["brand"].dropna().unique().tolist()
            )

            brand = st.selectbox(
                "Brand",
                brands,
                index=default_position(brands, "Maruti")
            )

            brand_data = catalogue[
                catalogue["brand"] == brand
            ]

            families = sorted(
                brand_data["brand_model"]
                .dropna().unique().tolist()
            )

            family = st.selectbox(
                "Model",
                families
            )

            family_data = brand_data[
                brand_data["brand_model"] == family
            ]

            variants = sorted(
                family_data["name"]
                .dropna().unique().tolist()
            )

            variant = st.selectbox(
                "Vehicle variant",
                variants
            )

            variant_data = family_data[
                family_data["name"] == variant
            ]

            first, second = st.columns(2)

            years = sorted(
                variant_data["year"]
                .dropna()
                .astype(int)
                .unique()
                .tolist(),
                reverse=True
            )

            with first:

                year = st.selectbox(
                    "Manufacturing year",
                    years
                )

            year_data = variant_data[
                variant_data["year"] == year
            ]

            fuels = sorted(
                year_data["fuel"]
                .dropna().unique().tolist()
            )

            with second:

                fuel = st.selectbox(
                    "Fuel type",
                    fuels
                )

            fuel_data = year_data[
                year_data["fuel"] == fuel
            ]

            transmissions = sorted(
                fuel_data["transmission"]
                .dropna().unique().tolist()
            )

            transmission = st.selectbox(
                "Transmission",
                transmissions
            )

            matching = fuel_data[
                fuel_data["transmission"] == transmission
            ].copy()

            # Prefer the most complete available specification.
            technical_columns = [
                "engine_cc",
                "max_power_bhp",
                "torque_nm",
                "seats",
                "mileage_value"
            ]

            matching["_missing_specs"] = (
                matching[technical_columns]
                .isna()
                .sum(axis=1)
            )

            template = matching.sort_values(
                ["_missing_specs", "row_index"]
            ).iloc[0]

            minimum_km = int(
                catalogue["km_driven"].min()
            )

            maximum_km = int(
                catalogue["km_driven"].max()
            )

            km_driven = st.number_input(
                "Kilometres driven",
                min_value=minimum_km,
                max_value=maximum_km,
                value=int(template["km_driven"]),
                step=1000
            )

            owners = sorted(
                catalogue["owner"]
                .dropna().unique().tolist()
            )

            owner = st.selectbox(
                "Ownership",
                owners,
                index=default_position(
                    owners,
                    "First Owner"
                )
            )

            sellers = sorted(
                catalogue["seller_type"]
                .dropna().unique().tolist()
            )

            seller = st.selectbox(
                "Seller type",
                sellers,
                index=default_position(
                    sellers,
                    "Individual"
                )
            )

            request = {
                "row_index": int(template["row_index"]),
                "km_driven": int(km_driven),
                "owner": owner,
                "seller_type": seller
            }

            if st.button(
                "Calculate estimated price",
                type="primary",
                use_container_width=True
            ):

                with st.spinner(
                    "Calculating your vehicle's price..."
                ):

                    try:

                        result = call_model(request)

                        st.session_state["price_result"] = result

                        st.session_state[
                            "price_request"
                        ] = request.copy()

                    except Exception as error:

                        st.session_state.pop(
                            "price_result", None
                        )

                        st.error(
                            f"Prediction could not be completed: {error}"
                        )

        with st.expander("View vehicle specifications"):

            st.caption(
                "Specifications are automatically retrieved "
                "from the matching historical catalogue vehicle."
            )

            st.write(
                "Engine:",
                display_value(
                    template["engine_cc"], " cc"
                )
            )

            st.write(
                "Maximum power:",
                display_value(
                    template["max_power_bhp"], " bhp"
                )
            )

            st.write(
                "Torque:",
                display_value(
                    template["torque_nm"], " Nm"
                )
            )

            st.write(
                "Seating capacity:",
                display_value(template["seats"])
            )

            st.write(
                "Mileage:",
                display_value(template["mileage_value"]),
                display_value(template["mileage_unit"])
            )

    with right:

        with st.container(border=True):

            st.subheader("Your estimated price")

            result = st.session_state.get(
                "price_result"
            )

            saved_request = st.session_state.get(
                "price_request"
            )

            if result and saved_request == request:

                st.caption(result["vehicle"])

                st.markdown(
                    f"""
                    <div style="
                        background:#EDF9F1;
                        padding:28px;
                        border-radius:14px;
                        text-align:center;
                        margin:12px 0;
                    ">
                        <div style="
                            color:#166534;
                            font-size:16px;
                        ">
                            Estimated vehicle price
                        </div>
                        <div style="
                            color:#166534;
                            font-size:40px;
                            font-weight:700;
                        ">
                            {currency(result["price"])}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.markdown("**Estimated price range**")

                lower_col, upper_col = st.columns(2)

                lower_col.metric(
                    "Lower estimate",
                    currency(result["lower"])
                )

                upper_col.metric(
                    "Upper estimate",
                    currency(result["upper"])
                )

                st.caption(
                    "Historically calibrated 90% target "
                    "prediction interval. Coverage is not guaranteed."
                )

                with st.expander(
                    "How was this price calculated?"
                ):

                    component_labels = {
                        "Ridge": "Ridge Regression",
                        "GB": "Gradient Boosting (Log)",
                        "GBRawF2": "Gradient Boosting (Raw)",
                        "CBNative": "CatBoost"
                    }

                    component_frame = pd.DataFrame([
                        {
                            "Model": component_labels[alias],
                            "Estimated Price": currency(price),
                            "Weight": "25%"
                        }
                        for alias, price in
                        result["components"].items()
                    ])

                    st.dataframe(
                        component_frame,
                        hide_index=True,
                        use_container_width=True
                    )

                    st.caption(
                        "The four model estimates are "
                        "averaged equally to obtain the final price."
                    )

            else:

                st.info(
                    "Complete the vehicle details and select "
                    "'Calculate estimated price' to view your result."
                )

    st.caption(
        "Research prototype based on historical used-car prices "
        "and a 2020 reference year. Not a verified current-market quotation."
    )


# ============================================================
# PAGE 2 — MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.header("How well does the model perform?")

    try:

        comparison = load_report(
            "final_test_evaluation/"
            "final_test_model_comparison.csv"
        )

        summary_frame = load_report(
            "final_test_evaluation/"
            "final_test_evaluation_summary.csv"
        )

        summary = dict(zip(
            summary_frame["Metric"],
            summary_frame["Value"]
        ))

        primary = comparison[
            comparison["Model_ID"] == FINAL_MODEL
        ].iloc[0]

    except Exception as error:

        st.error(
            f"Unable to load evaluation results: {error}"
        )

        st.stop()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Average absolute error",
        currency(primary["MAE_INR"])
    )

    c2.metric(
        "R² score",
        f'{float(primary["R2"]):.4f}'
    )

    c3.metric(
        "Average percentage error",
        f'{float(primary["MAPE_Percentage"]):.2f}%'
    )

    c4.metric(
        "Independent test vehicles",
        f'{int(float(summary["Reserved Test Records"])):,}'
    )

    st.caption(
        "Results are measured using the independent reserved "
        "test dataset, not the training dataset."
    )

    st.divider()

    st.subheader("Model comparison")

    chart_data = comparison.copy()

    include_baseline = st.checkbox(
        "Include simple median baseline",
        value=False
    )

    if not include_baseline:

        chart_data = chart_data[
            chart_data["Model_ID"]
            != "Dummy_Median_Training"
        ]

    chart_data["Display_Name"] = (
        chart_data["Model_ID"].map(MODEL_NAMES)
        .fillna(chart_data["Model_ID"])
    )

    chart_data = chart_data.sort_values(
        "MAE_INR",
        ascending=False
    )

    colors = [
        "#15803D"
        if model == FINAL_MODEL
        else "#94A3B8"
        for model in chart_data["Model_ID"]
    ]

    figure = go.Figure(

        go.Bar(
            x=chart_data["MAE_INR"],
            y=chart_data["Display_Name"],
            orientation="h",
            marker_color=colors,
            text=[
                currency(value)
                for value in chart_data["MAE_INR"]
            ],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "%{y}<br>MAE: ₹%{x:,.0f}"
                "<extra></extra>"
            )
        )
    )

    figure.update_layout(
        template="plotly_white",
        height=400,
        showlegend=False,
        margin=dict(l=10, r=30, t=20, b=40),
        xaxis_title="Mean absolute error (INR)",
        yaxis_title=None,
        xaxis=dict(
            range=[
                0,
                chart_data["MAE_INR"].max() * 1.27
            ],
            tickprefix="₹",
            automargin=True
        ),
        yaxis=dict(automargin=True),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(
        figure,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    st.caption(
        "Lower mean absolute error indicates better predictions."
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Error reduction vs baseline",
        f'{float(summary["MAE Reduction vs Dummy Percentage"]):.2f}%'
    )

    c2.metric(
        "Predictions within 20% error",
        f'{float(summary["Final Test Within 20 Percent"]):.2f}%'
    )

    with st.expander("Detailed research results"):

        display_table = comparison[
            [
                "Model_ID",
                "MAE_INR",
                "RMSE_INR",
                "R2",
                "MAPE_Percentage"
            ]
        ].copy()

        display_table["Model_ID"] = (
            display_table["Model_ID"]
            .map(MODEL_NAMES)
        )

        st.dataframe(
            display_table,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Model_ID": "Model",
                "MAE_INR": st.column_config.NumberColumn(
                    "MAE (₹)", format="%.0f"
                ),
                "RMSE_INR": st.column_config.NumberColumn(
                    "RMSE (₹)", format="%.0f"
                ),
                "R2": st.column_config.NumberColumn(
                    "R²", format="%.4f"
                ),
                "MAPE_Percentage": st.column_config.NumberColumn(
                    "MAPE (%)", format="%.2f"
                )
            }
        )

    st.info(
        "Vehicle age and usage were identified as the "
        "most influential feature group in the explainability study."
    )

    st.warning(
        "Prediction errors are larger for unfamiliar vehicle "
        "families. The results should not be interpreted "
        "as guaranteed market prices."
    )


# ============================================================
# PAGE 3 — ABOUT PROJECT
# ============================================================

else:

    st.header("About the project")

    st.markdown(
        """
        ### Used Car Price Prediction

        An MSc Data Science research project that uses
        machine learning to estimate used vehicle prices
        from historical vehicle specifications and usage data.

        ### Dataset
        """
    )

    first, second, third = st.columns(3)

    first.metric("Original records", "8,128")
    second.metric("Training records", "5,540")
    third.metric("Independent test records", "1,386")

    st.subheader("Prediction methodology")

    steps = [
        (
            "1. Vehicle information",
            "Vehicle model, manufacturing year, fuel type, "
            "transmission, ownership and kilometres driven."
        ),
        (
            "2. Feature engineering",
            "Automatic numerical and vehicle specification "
            "processing using the historical catalogue."
        ),
        (
            "3. Machine learning ensemble",
            "Four optimized models independently estimate "
            "the vehicle price."
        ),
        (
            "4. Final estimate",
            "The model predictions are averaged and presented "
            "with an empirically calibrated price range."
        )
    ]

    for heading, description in steps:

        with st.container(border=True):

            st.markdown(f"**{heading}**")

            st.write(description)

    st.subheader("Models used")

    models = pd.DataFrame({
        "Algorithm": [
            "Ridge Regression",
            "Gradient Boosting — Log Target",
            "Gradient Boosting — Raw Target",
            "Native CatBoost"
        ],
        "Ensemble Weight": ["25%"] * 4
    })

    st.dataframe(
        models,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Research contributions")

    st.markdown(
        """
        - Vehicle-specific and physics-based feature engineering.
        - Optimized heterogeneous ensemble learning.
        - Independent and grouped generalization evaluation.
        - Explainable machine learning.
        - Estimated price ranges with uncertainty calibration.
        """
    )

    st.subheader("Limitations")

    st.write(
        "The first application version supports vehicle variants "
        "available in the historical training catalogue. "
        "It uses catalogue technical specifications rather than "
        "individually measured specifications. Predictions do not "
        "account for current market changes, accident history or "
        "physical vehicle condition."
    )

st.divider()

st.caption("CarValue AI | MSc Data Science Research Project")