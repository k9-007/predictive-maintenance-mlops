"""Engine maintenance priority: the Streamlit app.

Loads the model that the GitHub Actions pipeline committed to models/, takes
the six sensor readings of an engine, stores them in a dataframe and returns
the model's estimate of how likely the engine is to need maintenance, together
with an inspection priority. A second tab scores a whole file of engines and
ranks them, which is how the model is meant to be used in a workshop.

Everything the app shows about the model (input ranges, priority bands, test
results, where the model came from) is read from models/best_model_metadata.json,
which the pipeline commits together with the model.

Run locally:  streamlit run app.py
"""

import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"
METADATA_PATH = ROOT / "models" / "best_model_metadata.json"
SAMPLE_DATA_PATH = ROOT / "data" / "engine_data.csv"
SAMPLE_ROWS = 25

# Model feature -> (label, unit, step of the input box, display format, hint).
# Units are not stated in the source data; the magnitudes are consistent with
# pressures in bar and temperatures in degrees Celsius.
SENSORS = {
    "engine_rpm": ("Engine speed", "rpm", 10.0, "%.0f", "Revolutions per minute"),
    "lub_oil_pressure": ("Lub oil pressure", "bar", 0.1, "%.2f", "Lubricating oil pressure"),
    "fuel_pressure": ("Fuel pressure", "bar", 0.1, "%.2f", "Pressure in the fuel line"),
    "coolant_pressure": ("Coolant pressure", "bar", 0.1, "%.2f", "Pressure in the cooling circuit"),
    "lub_oil_temp": ("Lub oil temperature", "°C", 0.5, "%.1f", "Lubricating oil temperature"),
    "coolant_temp": ("Coolant temperature", "°C", 0.5, "%.1f", "Coolant temperature"),
}

ALGORITHM_NAMES = {
    "decision_tree": "Decision Tree",
    "bagging": "Bagging",
    "random_forest": "Random Forest",
    "adaboost": "AdaBoost",
    "gradient_boosting": "Gradient Boosting",
    "xgboost": "XGBoost",
}

# What the workshop should do with an engine in each priority band.
ACTIONS = {
    "High": "Inspect this engine first. Book it into the next available workshop slot.",
    "Medium": "Inspect this engine once the high-priority engines are done, or at its next planned stop.",
    "Lower": "Keep this engine on its routine service schedule. This is not an all-clear.",
}


@st.cache_resource
def load_model():
    """Load the committed model and its metadata once per app session."""
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text())
    return model, metadata


def priority_of(probability, bands):
    """Name of the priority band a probability falls into (bands are listed highest first)."""
    for band in bands:
        if probability >= band["min_probability"]:
            return band["band"]
    return bands[-1]["band"]


def score(readings, model, metadata):
    """Add the model's probability and the inspection priority to a dataframe of readings."""
    features = metadata["features"]
    scored = readings.copy()
    scored["maintenance_probability"] = model.predict_proba(readings[features])[:, 1]
    scored["priority"] = [priority_of(value, metadata["priority_bands"]) for value in scored["maintenance_probability"]]
    return scored


def unusual_readings(readings, metadata):
    """Sentences describing readings outside the range the model was trained on."""
    notes = []
    for feature in metadata["features"]:
        spec, (label, unit, _, number_format, _) = metadata["inputs"][feature], SENSORS[feature]
        value = float(readings[feature].iloc[0])
        if not spec["train_min"] <= value <= spec["train_max"]:
            notes.append(
                f"{label} of {number_format % value} {unit} is outside the range the model was trained on "
                f"({number_format % spec['train_min']} to {number_format % spec['train_max']} {unit})."
            )
    return notes


def standardise_columns(frame):
    """Accept either the raw file headers ('Engine rpm') or the model's names ('engine_rpm')."""
    return frame.rename(columns={col: str(col).strip().lower().replace(" ", "_") for col in frame.columns})


def band_of(metadata, name):
    return next(band for band in metadata["priority_bands"] if band["band"] == name)


def show_model_card(metadata):
    """Sidebar: which model is running and where it came from."""
    st.sidebar.header("Model in use")
    st.sidebar.write(f"**{ALGORITHM_NAMES.get(metadata['algorithm'], metadata['algorithm'])}**, the best of six tuned models")
    st.sidebar.write(f"ROC-AUC on unseen test data: **{metadata['test_metrics']['roc_auc']:.2f}**")
    trained = datetime.fromisoformat(metadata["trained_at_utc"])
    st.sidebar.write(f"Trained: {trained:%d %b %Y, %H:%M} UTC")

    repository, run_id = metadata.get("repository"), metadata.get("pipeline_run_id")
    if repository and metadata.get("pipeline_run_number"):
        st.sidebar.write(
            f"Built by pipeline run [#{metadata['pipeline_run_number']}]"
            f"(https://github.com/{repository}/actions/runs/{run_id}) "
            f"from commit [{metadata['commit'][:7]}](https://github.com/{repository}/commit/{metadata['commit']})"
        )
        st.sidebar.write(f"Source: [github.com/{repository}](https://github.com/{repository})")
    else:
        st.sidebar.write(f"Built outside the pipeline (run id {run_id})")
    if metadata.get("dataset_sha256"):
        st.sidebar.caption(f"Training data fingerprint (SHA-256): {metadata['dataset_sha256'][:16]}...")

    st.sidebar.divider()
    st.sidebar.subheader("Priority bands")
    for band in metadata["priority_bands"]:
        st.sidebar.write(
            f"**{band['band']}**: probability {band['min_probability']:.0%} to {band['max_probability']:.0%}. "
            f"In testing, {band['test_maintenance_rate']:.0%} of these engines needed maintenance."
        )


def single_engine_tab(model, metadata):
    st.subheader("Check one engine")
    st.write("Enter the engine's current sensor readings. The form starts from a typical engine.")

    features = metadata["features"]
    with st.form("single_engine"):
        columns = st.columns(3)
        values = {}
        for position, feature in enumerate(features):
            label, unit, step, number_format, hint = SENSORS[feature]
            spec = metadata["inputs"][feature]
            values[feature] = columns[position % 3].number_input(
                f"{label} ({unit})",
                min_value=None if spec["min_allowed"] is None else float(spec["min_allowed"]),
                max_value=None if spec["max_allowed"] is None else float(spec["max_allowed"]),
                value=float(round(spec["train_median"], 2)),
                step=step,
                format=number_format,
                help=hint,
                key=f"input_{feature}",
            )
        submitted = st.form_submit_button("Estimate maintenance need", type="primary")

    if submitted:
        # The inputs are saved into a dataframe with one row and the model's column order.
        readings = pd.DataFrame([values], columns=features)
        scored = score(readings, model, metadata)
        st.session_state["last_result"] = scored
        logged = scored.copy()
        logged.insert(0, "checked_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        st.session_state["history"] = pd.concat([st.session_state.get("history"), logged], ignore_index=True)

    result = st.session_state.get("last_result")
    if result is None:
        st.info("Press the button to get the estimate.")
        return

    probability, priority = float(result["maintenance_probability"].iloc[0]), result["priority"].iloc[0]
    band = band_of(metadata, priority)

    st.divider()
    left, middle, right = st.columns(3)
    left.metric(
        "Maintenance risk",
        f"{probability:.0%}",
        help="The model's estimate of the chance that this engine needs maintenance.",
    )
    middle.metric("Inspection priority", priority)
    right.metric(
        "Average engine",
        f"{metadata['train_maintenance_share']:.0%}",
        help="Share of all engines in the training data that needed maintenance.",
    )

    message = f"**{priority} priority.** {ACTIONS[priority]}"
    if priority == "High":
        st.error(message)
    elif priority == "Medium":
        st.warning(message)
    else:
        st.info(message)
    st.caption(
        f"In testing on {metadata['test_rows']:,} engines the model had not seen, "
        f"{band['test_maintenance_rate']:.0%} of the engines in this band needed maintenance."
    )
    for note in unusual_readings(result, metadata):
        st.warning(f"{note} Treat the estimate with caution.")

    st.write("**Readings received** (saved as a dataframe and passed to the model)")
    st.dataframe(result[features], hide_index=True, width="stretch")

    history = st.session_state["history"]
    with st.expander(f"Engines checked in this session ({len(history)})"):
        st.dataframe(history, hide_index=True, width="stretch")
        st.download_button(
            "Download as CSV", history.to_csv(index=False), file_name="engines_checked.csv", mime="text/csv"
        )


def batch_tab(model, metadata):
    st.subheader("Rank a list of engines")
    st.write(
        "Upload a CSV file with one row per engine. The app scores every engine and sorts the list so the "
        "engines most likely to need maintenance come first."
    )
    features = metadata["features"]
    st.caption(
        "Required columns: " + ", ".join(features) + ". The headers of the original data file "
        "(for example 'Engine rpm') are accepted as well. Other columns, such as an engine ID, are kept."
    )

    uploaded = st.file_uploader("CSV file of sensor readings", type="csv")
    use_sample = st.checkbox(f"No file to hand? Use {SAMPLE_ROWS} sample engines from the project dataset", key="use_sample")

    if uploaded is not None:
        raw = pd.read_csv(uploaded)
    elif use_sample:
        # Every 700th row of the dataset, so the sample covers the whole file.
        raw = pd.read_csv(SAMPLE_DATA_PATH).iloc[::700].head(SAMPLE_ROWS).reset_index(drop=True)
        raw = raw.drop(columns=["Engine Condition"])
        raw.insert(0, "engine_id", [f"ENG-{number:03d}" for number in range(1, len(raw) + 1)])
    else:
        return

    readings = standardise_columns(raw)
    missing = [feature for feature in features if feature not in readings.columns]
    if missing:
        st.error("The file cannot be scored. Missing columns: " + ", ".join(missing))
        return

    readings[features] = readings[features].apply(pd.to_numeric, errors="coerce")
    incomplete = readings[features].isna().any(axis=1)
    if incomplete.any():
        st.warning(f"{int(incomplete.sum())} rows with missing or non-numeric readings were left out.")
    readings = readings[~incomplete]
    if readings.empty:
        st.error("No complete rows to score.")
        return

    ranked = score(readings, model, metadata).sort_values("maintenance_probability", ascending=False)
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    # Result first, then any columns the file brought along (such as an engine ID), then the readings.
    other = [col for col in ranked.columns if col not in features + ["rank", "maintenance_probability", "priority"]]
    ranked = ranked[["rank"] + other + ["maintenance_probability", "priority"] + features]
    st.session_state["last_batch"] = ranked

    counts = ranked["priority"].value_counts()
    columns = st.columns(4)
    columns[0].metric("Engines scored", f"{len(ranked):,}")
    for column, band in zip(columns[1:], metadata["priority_bands"]):
        column.metric(f"{band['band']} priority", f"{int(counts.get(band['band'], 0)):,}")

    st.dataframe(
        ranked.assign(maintenance_probability=ranked["maintenance_probability"] * 100),  # shown as a percentage
        hide_index=True,
        width="stretch",
        column_config={
            "maintenance_probability": st.column_config.ProgressColumn(
                "Maintenance risk", format="%.0f%%", min_value=0, max_value=100
            ),
            "priority": "Priority",
        }
        | {
            feature: st.column_config.NumberColumn(f"{label} ({unit})", format=number_format)
            for feature, (label, unit, _, number_format, _) in SENSORS.items()
        },
    )
    st.download_button(
        "Download the ranked list as CSV", ranked.to_csv(index=False), file_name="engines_ranked.csv", mime="text/csv"
    )


def about_tab(metadata):
    high, lower = band_of(metadata, "High"), band_of(metadata, "Lower")
    st.subheader("How to read the result")
    st.markdown(
        f"""
- The model estimates the **chance that an engine needs maintenance** from one snapshot of six sensor
  readings. It was trained on {metadata['train_rows']:,} labelled readings and checked on
  {metadata['test_rows']:,} readings it had not seen.
- It is a **ranking tool**. It puts the engines most likely to have a problem at the front of the
  inspection queue: in testing, {high['test_maintenance_rate']:.0%} of high-priority engines needed
  maintenance against {lower['test_maintenance_rate']:.0%} of lower-priority engines.
- It is **not an all-clear**. {lower['test_maintenance_rate']:.0%} of lower-priority engines still needed
  maintenance, so a low score never replaces a scheduled inspection.
- Low engine speed and high fuel pressure are the readings that raise the estimate the most.
- Readings outside the range seen in training are flagged, because the estimate is less reliable there.
"""
    )
    st.subheader("Where the model comes from")
    st.markdown(
        """
Every push to the main branch of the repository starts an automated pipeline on GitHub Actions. It
validates the data, prepares the training and test sets, tunes six tree-based models, checks that this
app works with the best one and commits that model to the repository. Streamlit Community Cloud then
redeploys the app, so the model shown in the sidebar is always the one the pipeline produced last.
"""
    )
    st.caption(
        "Data: Automotive Vehicles Engine Health Dataset (Kaggle, CC0-1.0). "
        "Units are not stated in the data and are assumed to be bar and degrees Celsius."
    )


def main():
    st.set_page_config(page_title="Engine Maintenance Priority", layout="centered")
    st.title("Engine Maintenance Priority")
    st.write(
        "Estimate how likely an engine is to need maintenance from its sensor readings, "
        "and decide which engines the workshop should inspect first."
    )

    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        st.error(
            "No model found in models/. The model is committed to the repository by the GitHub Actions "
            "pipeline; run the pipeline once and reload this page."
        )
        st.stop()

    model, metadata = load_model()
    show_model_card(metadata)

    single, batch, about = st.tabs(["One engine", "List of engines", "About the model"])
    with single:
        single_engine_tab(model, metadata)
    with batch:
        batch_tab(model, metadata)
    with about:
        about_tab(metadata)


main()
