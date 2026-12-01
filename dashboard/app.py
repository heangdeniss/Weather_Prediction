import json
import os
from datetime import date, timedelta

import altair as alt
import joblib
import numpy as np
import pandas as pd
import psycopg2
import streamlit as st


st.set_page_config(
    page_title="Weather Lakehouse Dashboard",
    page_icon="W",
    layout="wide",
)


POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5433")
POSTGRES_DB = os.getenv("POSTGRES_DB", "postgres")
POSTGRES_USER = os.getenv("POSTGRES_USER", "postgres")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "123")
CACHE_SECONDS = int(os.getenv("DASHBOARD_CACHE_SECONDS", "5"))
DB_POLL_SECONDS = int(os.getenv("DASHBOARD_DB_POLL_SECONDS", "900"))
ML_MODEL_DIR = os.getenv(
    "MODEL_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ml", "model"),
)


st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .dashboard-kicker {
        text-transform: uppercase;
        letter-spacing: 0.18em;
        color: #946c00;
        font-size: 0.78rem;
        font-weight: 700;
    }
    .dashboard-title {
        font-size: 2.5rem;
        font-weight: 800;
        color: #1a7a3c;
        margin-bottom: 0.3rem;
    }
    .dashboard-subtitle {
        color: #46627f;
        font-size: 1rem;
        margin-bottom: 1.4rem;
    }
    .dashboard-panel {
        background: linear-gradient(135deg, #fff8e8 0%, #f5fbff 100%);
        border: 1px solid #e3edf5;
        border-radius: 18px;
        color: #102542;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=900, show_spinner=False)  # Reload model every 15 minutes
def load_model_artifacts():
    model_path = os.path.join(ML_MODEL_DIR, "weather_condition_model.pkl")
    encoder_path = os.path.join(ML_MODEL_DIR, "label_encoder.pkl")
    features_path = os.path.join(ML_MODEL_DIR, "feature_names.json")

    if not all(os.path.exists(p) for p in [model_path, encoder_path, features_path]):
        return None, None, None

    model = joblib.load(model_path)
    encoder = joblib.load(encoder_path)
    with open(features_path) as f:
        feature_names = json.load(f)

    return model, encoder, feature_names


def get_connection():
    return psycopg2.connect(
        host=POSTGRES_HOST,
        port=POSTGRES_PORT,
        dbname=POSTGRES_DB,
        user=POSTGRES_USER,
        password=POSTGRES_PASSWORD,
    )


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def run_query(query: str, params=None) -> pd.DataFrame:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, params)
            rows = cur.fetchall()
            columns = [desc[0] for desc in cur.description] if cur.description else []
            return pd.DataFrame(rows, columns=columns)


def load_table_counts() -> dict[str, int]:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM bronze.weather_raw) AS bronze_rows,
                    (SELECT COUNT(*) FROM silver.weather_current_clean) AS silver_rows,
                    (SELECT COUNT(*) FROM gold.fact_weather_current) AS gold_rows;
                """
            )
            bronze_rows, silver_rows, gold_rows = cur.fetchone()

    return {
        "bronze": bronze_rows,
        "silver": silver_rows,
        "gold": gold_rows,
    }


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def load_bronze() -> pd.DataFrame:
    return run_query(
        """
        SELECT
            id,
            kafka_key,
            source,
            kafka_timestamp,
            ingested_at,
            raw_json
        FROM bronze.weather_raw
        ORDER BY ingested_at DESC;
        """,
    )


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def load_bronze_ingestion() -> pd.DataFrame:
    return run_query(
        """
        SELECT
            ingested_at::date AS ingested_day,
            COUNT(*) AS row_count
        FROM bronze.weather_raw
        GROUP BY 1
        ORDER BY 1;
        """
    )


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def load_silver(location: str | None, start_date: date, end_date: date) -> pd.DataFrame:
    filters = [
        "last_updated::date BETWEEN %(start_date)s AND %(end_date)s",
    ]
    params = {
        "start_date": start_date,
        "end_date": end_date,
    }

    if location != "All":
        filters.append("location_name = %(location)s")
        params["location"] = location

    query = f"""
        SELECT
            *
        FROM silver.weather_current_clean
        WHERE {' AND '.join(filters)}
        ORDER BY last_updated DESC;
    """

    return run_query(query, params=params)


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def load_gold(location: str | None, start_date: date, end_date: date) -> pd.DataFrame:
    filters = [
        "f.observation_time::date BETWEEN %(start_date)s AND %(end_date)s",
    ]
    params = {
        "start_date": start_date,
        "end_date": end_date,
    }

    if location != "All":
        filters.append("l.location_name = %(location)s")
        params["location"] = location

    query = f"""
        SELECT
            f.weather_id,
            f.location_id,
            f.condition_id,
            f.observation_time,
            f.observation_time AS localtime_ts,
            f.temp_c,
            f.feelslike_c,
            f.humidity,
            f.wind_kph,
            f.pressure_mb,
            f.precip_mm,
            f.cloud,
            f.uv,
            f.visibility_km,
            f.batch_id,
            f.ingested_at,
            l.location_id AS dim_location_id,
            l.location_name,
            l.region,
            l.country,
            l.lat,
            l.lon,
            l.timezone_id,
            l.created_at AS location_created_at,
            c.condition_id AS dim_condition_id,
            c.condition_text,
            c.condition_code,
            c.created_at AS condition_created_at
        FROM gold.fact_weather_current f
        JOIN gold.dim_location l
            ON f.location_id = l.location_id
        LEFT JOIN gold.dim_condition c
            ON f.condition_id = c.condition_id
        WHERE {' AND '.join(filters)}
        ORDER BY f.observation_time DESC;
    """

    return run_query(query, params=params)


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def load_location_options() -> list[str]:
    options_df = run_query(
        """
        SELECT DISTINCT location_name
        FROM gold.dim_location
        WHERE location_name IS NOT NULL
        ORDER BY location_name;
        """
    )
    return ["All"] + options_df["location_name"].tolist()


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def load_date_bounds() -> tuple[date, date]:
    bounds_df = run_query(
        """
        SELECT
            MIN(observation_time)::date AS min_date,
            MAX(observation_time)::date AS max_date
        FROM gold.fact_weather_current;
        """
    )

    row = bounds_df.iloc[0]
    min_date = row["min_date"] or date.today() - timedelta(days=7)
    max_date = row["max_date"] or date.today()
    return min_date, max_date


@st.fragment(run_every=f"{DB_POLL_SECONDS}s")
def refresh_when_database_grows():
    try:
        current_counts = load_table_counts()
    except Exception:
        return

    previous_counts = st.session_state.get("previous_table_counts")
    st.session_state.previous_table_counts = current_counts

    if not previous_counts:
        return

    row_count_increased = any(
        current_counts[layer] > previous_counts.get(layer, 0)
        for layer in current_counts
    )

    if row_count_increased:
        st.cache_data.clear()  # Clears all cache_data including model artifacts
        st.rerun()


def render_header():
    st.markdown('<div class="dashboard-kicker">Streaming Weather Analytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="dashboard-title">London Weather</div>', unsafe_allow_html=True)


def render_sidebar():
    min_date, max_date = load_date_bounds()
    locations = load_location_options()

    # No sidebar controls: use London by default, otherwise fall back to All/first location.
    selected_location = "London" if "London" in locations else ("All" if "All" in locations else locations[0])
    return selected_location, min_date, max_date


def show_empty_message(layer_name: str):
    st.info(f"No rows were found for the {layer_name} layer with the current filters.")


def readable_name(column_name: str) -> str:
    return column_name.replace("_", " ").title()


def datetime_columns(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns.tolist()


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include="number").columns.tolist()


def categorical_columns(df: pd.DataFrame) -> list[str]:
    numeric = set(numeric_columns(df))
    datetimes = set(datetime_columns(df))
    return [column for column in df.columns if column not in numeric and column not in datetimes]


def add_localtime_day(df: pd.DataFrame, time_column: str) -> pd.DataFrame:
    chart_df = df.copy()
    chart_df["localtime_day"] = pd.to_datetime(chart_df[time_column]).dt.date
    chart_df["localtime_day_label"] = pd.to_datetime(chart_df[time_column]).dt.strftime("%d")
    return chart_df


def render_numeric_column_chart(df: pd.DataFrame, column: str, time_column: str | None):
    values_df = df[[column]].dropna()
    if values_df.empty:
        st.info(f"{readable_name(column)} has no numeric values in the current filter.")
        return

    if time_column and time_column in df.columns:
        chart_df = df[[time_column, column]].dropna().sort_values(time_column)
        if chart_df.empty:
            st.info(f"{readable_name(column)} has no values to plot over time.")
            return

        chart_df["localtime_15min"] = pd.to_datetime(chart_df[time_column]).dt.floor("15min")
        interval_df = (
            chart_df.groupby("localtime_15min", as_index=False)
            .agg(value=(column, "mean"), rows=(column, "count"))
            .sort_values("localtime_15min")
        )

        base_chart = alt.Chart(interval_df).encode(
            x=alt.X(
                "localtime_15min:T",
                title="localtime_ts",
                axis=alt.Axis(format="%d %H:%M", labelAngle=-35),
            ),
            y=alt.Y("value:Q", title=readable_name(column)),
            tooltip=[
                alt.Tooltip("localtime_15min:T", title="localtime_ts", format="%Y-%m-%d %H:%M"),
                alt.Tooltip("value:Q", title=f"Average {readable_name(column)}"),
                alt.Tooltip("rows:Q", title="Rows"),
            ],
        )
        chart = (
            base_chart.mark_line()
            + base_chart.mark_circle(size=70, opacity=0.82)
        ).interactive(bind_y=True)
        st.altair_chart(chart.properties(height=300), use_container_width=True)
        return

    value_counts = values_df[column].value_counts().sort_index().reset_index()
    value_counts.columns = [readable_name(column), "Rows"]
    st.bar_chart(value_counts.set_index(readable_name(column)))


def render_categorical_column_chart(df: pd.DataFrame, column: str, time_column: str | None):
    if not time_column or time_column not in df.columns:
        value_counts = (
            df[column]
            .fillna("Missing")
            .astype(str)
            .value_counts()
            .head(15)
            .rename_axis(readable_name(column))
            .reset_index(name="Rows")
        )

        if value_counts.empty:
            st.info(f"{readable_name(column)} has no values in the current filter.")
            return

        st.bar_chart(value_counts.set_index(readable_name(column)))
        return

    chart_df = df[[time_column, column]].dropna().copy()
    if chart_df.empty:
        st.info(f"{readable_name(column)} has no values in the current filter.")
        return

    chart_df = add_localtime_day(chart_df, time_column)
    top_values = chart_df[column].astype(str).value_counts().head(8).index.tolist()
    chart_df[column] = chart_df[column].astype(str).where(chart_df[column].astype(str).isin(top_values), "Other")
    daily_counts = (
        chart_df.groupby(["localtime_day", "localtime_day_label", column], as_index=False)
        .size()
        .rename(columns={"size": "Rows"})
        .sort_values("localtime_day")
    )

    chart = (
        alt.Chart(daily_counts)
        .mark_bar()
        .encode(
            x=alt.X(
                "localtime_day_label:O",
                title="localtime_ts",
                sort=alt.EncodingSortField(field="localtime_day", order="ascending"),
            ),
            y=alt.Y("Rows:Q", title="Rows"),
            color=alt.Color(f"{column}:N", title=readable_name(column)),
            tooltip=[
                alt.Tooltip("localtime_day:T", title="localtime_ts", format="%Y-%m-%d"),
                alt.Tooltip(f"{column}:N", title=readable_name(column)),
                alt.Tooltip("Rows:Q", title="Rows"),
            ],
        )
        .properties(height=300)
    )
    st.altair_chart(chart, use_container_width=True)


def render_datetime_column_chart(df: pd.DataFrame, column: str, time_column: str | None):
    source_time_column = time_column if time_column and time_column in df.columns else column
    date_counts = (
        df[source_time_column]
        .dropna()
        .dt.date
        .value_counts()
        .sort_index()
        .rename_axis("Day")
        .reset_index(name="Rows")
    )

    if date_counts.empty:
        st.info(f"{readable_name(column)} has no datetime values in the current filter.")
        return

    chart = (
        alt.Chart(date_counts)
        .mark_bar()
        .encode(
            x=alt.X("Day:T", axis=alt.Axis(title="localtime_ts", format="%d", labelAngle=0)),
            y=alt.Y("Rows:Q", title="Rows"),
            tooltip=[
                alt.Tooltip("Day:T", title="localtime_ts", format="%Y-%m-%d"),
                alt.Tooltip("Rows:Q", title="Rows"),
            ],
        )
        .properties(height=300)
    )
    st.altair_chart(chart, use_container_width=True)


def should_exclude_chart(column: str, excluded_chart_columns: set[str]) -> bool:
    column_name = column.lower()
    return (
        column_name in excluded_chart_columns
        or column_name == "id"
        or column_name.endswith("_id")
        or column_name.endswith("_code")
    )


def render_all_column_visuals(df: pd.DataFrame, time_column: str | None, excluded_chart_columns: set[str] | None = None):
    excluded_chart_columns = {column.lower() for column in (excluded_chart_columns or set())}
    numeric_cols = [column for column in numeric_columns(df) if not should_exclude_chart(column, excluded_chart_columns)]
    datetime_cols = [column for column in datetime_columns(df) if not should_exclude_chart(column, excluded_chart_columns)]
    categorical_cols = [column for column in categorical_columns(df) if not should_exclude_chart(column, excluded_chart_columns)]

    summary_cols = st.columns(4)
    summary_cols[0].metric("Rows", f"{len(df):,}")
    summary_cols[1].metric("Columns", f"{len(df.columns):,}")
    summary_cols[2].metric("Numeric Columns", f"{len(numeric_cols):,}")
    summary_cols[3].metric("Text/Date Columns", f"{len(categorical_cols) + len(datetime_cols):,}")

    (numeric_tab,) = st.tabs(["Numeric Columns"])

    with numeric_tab:
        if not numeric_cols:
            st.info("No numeric columns found.")
        else:
            for index in range(0, len(numeric_cols), 2):
                chart_cols = st.columns(2)
                for chart_slot, column in enumerate(numeric_cols[index : index + 2]):
                    with chart_cols[chart_slot]:
                        st.subheader(readable_name(column))
                        render_numeric_column_chart(df, column, time_column)

        st.subheader("All Rows")
        st.dataframe(df, use_container_width=True, hide_index=True)


_FEATURE_CONFIG: dict[str, tuple] = {
    "temp_c":        ("Temperature (°C)",    -20.0, 50.0,  22.0, 0.5),
    "feelslike_c":   ("Feels Like (°C)",     -20.0, 55.0,  22.0, 0.5),
    "humidity":      ("Humidity (%)",           0,  100,    65,   1),
    "wind_kph":      ("Wind Speed (km/h)",      0.0, 150.0, 15.0, 0.5),
    "wind_degree":   ("Wind Direction (°)",     0,  360,   180,   1),
    "pressure_mb":   ("Pressure (mb)",        900, 1050,  1013,   1),
    "precip_mm":     ("Precipitation (mm)",    0.0,  80.0,  0.0,  0.1),
    "cloud":         ("Cloud Cover (%)",        0,  100,    40,   1),
    "uv":            ("UV Index",              0.0,  12.0,  3.0,  0.1),
    "visibility_km": ("Visibility (km)",        0.0,  50.0, 10.0, 0.1),
    "dewpoint_c":    ("Dew Point (°C)",       -30.0, 35.0,  12.0, 0.5),
    "windchill_c":   ("Wind Chill (°C)",      -30.0, 50.0,  20.0, 0.5),
    "heatindex_c":   ("Heat Index (°C)",      -30.0, 70.0,  25.0, 0.5),
    "gust_kph":      ("Wind Gust (km/h)",      0.0, 200.0, 20.0, 0.5),
}


def render_prediction_tab():
    model, encoder, feature_names = load_model_artifacts()

    if model is None:
        st.warning("No trained model found. Run the following commands once to train it:")
        st.code(
            "cd ml\n"
            "pip install -r requirements.txt\n"
            "python prepare_training_data.py\n"
            "python train_model.py",
            language="bash",
        )
        return

    # ── Manual prediction ──────────────────────────────────────────────────────
    st.markdown(
        """
        <style>
        div[data-testid="stNumberInput"] label {
            font-size: 0.82rem;
            font-weight: 600;
            color: #46627f;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        div[data-testid="stNumberInput"] input {
            border-radius: 8px;
        }
        .predict-section-header {
            font-size: 1.45rem;
            font-weight: 700;
            color: #1565c0;
            margin-bottom: 0.1rem;
        }
        .predict-section-sub {
            color: #6b8a9e;
            font-size: 0.88rem;
            margin-bottom: 1.2rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="predict-section-header">Predict from Custom Input</div>', unsafe_allow_html=True)
    st.markdown('<div class="predict-section-sub">Enter meteorological values below and click <strong>Predict Condition</strong>.</div>', unsafe_allow_html=True)

    with st.form("manual_prediction_form", border=True):
        is_day_val = 1 if st.toggle("Daytime", value=True, help="Toggle on if the reading is during daytime.") else 0
        input_values: dict[str, float] = {"is_day": float(is_day_val)}

        numeric_features = [f for f in feature_names if f != "is_day" and f in _FEATURE_CONFIG]

        cols = st.columns(3)
        for i, feat in enumerate(numeric_features):
            label, min_val, max_val, default, step = _FEATURE_CONFIG[feat]
            with cols[i % 3]:
                input_values[feat] = float(
                    st.number_input(
                        label,
                        min_value=float(min_val),
                        max_value=float(max_val),
                        value=float(default),
                        step=float(step),
                        format="%.2f" if isinstance(step, float) and step < 1 else "%.1f",
                        key=f"pred_{feat}",
                        help=f"Range: {min_val} - {max_val}",
                    )
                )

        st.write("")
        predict_clicked = st.form_submit_button(
            "Predict Condition",
            type="primary",
            use_container_width=True,
        )

    X_input = pd.DataFrame(
        [[input_values.get(f, 0.0) for f in feature_names]],
        columns=feature_names,
    )

    if predict_clicked:
        proba = model.predict_proba(X_input)[0]
        top_indices = proba.argsort()[::-1][:5]

        predicted_label = encoder.classes_[top_indices[0]]
        predicted_prob = proba[top_indices[0]]

        result_cols = st.columns([2, 1])
        with result_cols[0]:
            st.markdown("#### Predicted Condition")
            st.markdown(f"## {predicted_label}")
        with result_cols[1]:
            st.metric("Confidence", f"{predicted_prob * 100:.1f}%")

        st.markdown("**Top predictions**")
        for idx in top_indices:
            if proba[idx] > 0.01:
                st.progress(
                    float(proba[idx]),
                    text=f"{encoder.classes_[idx]} — {proba[idx] * 100:.1f}%",
                )

def render_bronze_tab(bronze_df: pd.DataFrame, bronze_ingestion_df: pd.DataFrame):
    metric_cols = st.columns(3)
    metric_cols[0].metric("Rows Previewed", f"{len(bronze_df):,}")
    metric_cols[1].metric("Data Source", bronze_df.iloc[0]["source"] if not bronze_df.empty else "-")
    metric_cols[2].metric("Latest Ingested At", bronze_df.iloc[0]["ingested_at"].strftime("%Y-%m-%d %H:%M") if not bronze_df.empty else "-")

    with st.container():
        st.subheader("Source Breakdown")
        if bronze_df.empty:
            show_empty_message("bronze")
        else:
            source_df = bronze_df["source"].value_counts().rename_axis("source").reset_index(name="rows")
            st.bar_chart(source_df.set_index("source"))

    st.subheader("Latest Bronze Records")
    if bronze_df.empty:
        show_empty_message("bronze")
    else:
        preview_df = bronze_df.copy()
        preview_df["raw_json"] = preview_df["raw_json"].fillna("").str.slice(0, 180) + "..."
        st.dataframe(preview_df, use_container_width=True, hide_index=True)


def render_silver_tab(silver_df: pd.DataFrame):
    if silver_df.empty:
        show_empty_message("silver")
        return

    excluded_silver_charts = {
        "id",
        "lat",
        "lon",
        "is_day",
        "condition_code",
    }
    render_all_column_visuals(
        silver_df,
        time_column="localtime_ts",
        excluded_chart_columns=excluded_silver_charts,
    )


def render_gold_tab(gold_df: pd.DataFrame):
    if gold_df.empty:
        show_empty_message("gold")
        return

    excluded_gold_charts = {
        "weather_id",
        "location_id",
        "condition_id",
        "batch_id",
        "dim_location_id",
        "dim_condition_id",
        "condition_code",
        "lat",
        "lon",
    }
    render_all_column_visuals(
        gold_df,
        time_column="localtime_ts",
        excluded_chart_columns=excluded_gold_charts,
    )


def render_ml_tab():
    report_path = os.path.join(ML_MODEL_DIR, "classification_report.txt")
    metrics_path = os.path.join(ML_MODEL_DIR, "metrics.json")

    if not os.path.exists(report_path):
        st.info("No trained model report found. Run the training script to generate a report.")
        return

    try:
        with open(report_path, "r", encoding="utf-8") as f:
            report_text = f.read()
    except Exception as exc:
        st.error(f"Could not read classification report: {exc}")
        return

    st.subheader("Model Classification Report")
    st.code(report_text, language="text")

    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                metrics = json.load(f)
        except Exception:
            metrics = None

        if metrics:
            cols = st.columns(4)
            acc = metrics.get("accuracy")
            ncls = metrics.get("n_classes")
            ntest = metrics.get("n_test")
            trained_at = metrics.get("trained_at")
            cols[0].metric("Accuracy", f"{acc * 100:.1f}%" if acc is not None else "-")
            cols[1].metric("Classes", f"{ncls:,}" if ncls is not None else "-")
            cols[2].metric("Test Rows", f"{ntest:,}" if ntest is not None else "-")
            cols[3].markdown(f"**Trained At**\n{trained_at or '-'}")


def main():
    render_header()
    refresh_when_database_grows()
    selected_location, start_date, end_date = render_sidebar()

    try:
        bronze_df = load_bronze()
        bronze_ingestion_df = load_bronze_ingestion()
        silver_df = load_silver(selected_location, start_date, end_date)
        gold_df = load_gold(selected_location, start_date, end_date)
    except Exception as exc:
        st.error("The dashboard could not connect to PostgreSQL.")
        st.exception(exc)
        st.stop()

    bronze_tab, silver_tab, gold_tab, ml_tab, prediction_tab = st.tabs(
        ["Bronze Layer", "Silver Layer", "Gold Layer", "Machine Learning", "Prediction"]
    )

    with bronze_tab:
        render_bronze_tab(bronze_df, bronze_ingestion_df)

    with silver_tab:
        render_silver_tab(silver_df)

    with gold_tab:
        render_gold_tab(gold_df)

    with ml_tab:
        render_ml_tab()

    with prediction_tab:
        render_prediction_tab()


if __name__ == "__main__":
    main()
