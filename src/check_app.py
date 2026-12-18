"""Stage 4 - Deployment check.

Runs the Streamlit app without a browser against the model in models/ and
confirms that it starts, saves the inputs into a dataframe and reports the
same probability as the model itself. The workflow runs this script with only
the deployment dependencies installed (requirements.txt), so a model or an app
change that would break the deployed app never reaches the main branch.

Usage:  python src/check_app.py
"""

import json
import logging
import sys

import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

import config

# The app runs here without a browser session. Streamlit logs a notice about
# that on every run; it is expected, so it is kept out of the job log.
logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context").addFilter(
    lambda record: "missing ScriptRunContext" not in record.getMessage()
)

APP_PATH = config.PROJECT_ROOT / "app.py"
REQUIREMENTS_PATH = config.PROJECT_ROOT / "requirements.txt"
MODEL_PATH = config.MODELS_DIR / "best_model.joblib"
METADATA_PATH = config.MODELS_DIR / "best_model_metadata.json"
SUBMIT_LABEL = "Estimate maintenance need"

# Example engines, ordered from most to least worrying according to the EDA
# (low engine speed and high fuel pressure are the main warning signs). Each
# one starts from the median reading of every sensor and changes two of them.
SCENARIOS = {
    "Slow engine, high fuel pressure": {"engine_rpm": 480.0, "fuel_pressure": 11.0},
    "Typical engine (median readings)": {},
    "Fast engine, low fuel pressure": {"engine_rpm": 1300.0, "fuel_pressure": 4.0},
}


def run_scenario(readings, features):
    """Fill in the app's form, press the button and return what the app stored."""
    app = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
    if app.exception:
        raise RuntimeError(f"The app failed to start: {app.exception[0].value}")
    for feature in features:
        app.number_input(key=f"input_{feature}").set_value(readings[feature])
    submit = next(button for button in app.button if button.label == SUBMIT_LABEL)
    submit.click().run()
    if app.exception:
        raise RuntimeError(f"The app failed while scoring: {app.exception[0].value}")
    return app.session_state["last_result"]


def run_batch():
    """Score the app's built-in sample file and return the ranked list."""
    app = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
    app.checkbox(key="use_sample").check().run()
    if app.exception:
        raise RuntimeError(f"The app failed while ranking the sample file: {app.exception[0].value}")
    return app.session_state["last_batch"]


def main():
    print("=" * 70)
    print("DEPLOYMENT CHECK: Streamlit app with the model in models/")
    print("=" * 70)

    missing = [path for path in (APP_PATH, REQUIREMENTS_PATH, MODEL_PATH, METADATA_PATH) if not path.exists()]
    if missing:
        print("CHECK FAILED: missing " + ", ".join(str(path.relative_to(config.PROJECT_ROOT)) for path in missing))
        return 1

    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text())
    features = metadata["features"]
    typical = {feature: round(metadata["inputs"][feature]["train_median"], 2) for feature in features}
    print(f"Model: {metadata['algorithm']}   test ROC-AUC {metadata['test_metrics']['roc_auc']:.4f}   "
          f"pipeline run {metadata['pipeline_run_id']}")

    failures, rows = [], []
    for name, changes in SCENARIOS.items():
        readings = typical | changes
        result = run_scenario(readings, features)

        # 1. The app saved the inputs into a one-row dataframe in the model's column order.
        stored = result[features]
        if list(stored.columns) != features or len(stored) != 1 or stored.iloc[0].to_dict() != readings:
            failures.append(f"{name}: the dataframe built by the app does not match the inputs")

        # 2. The app reports exactly what the committed model predicts for those inputs.
        expected = float(model.predict_proba(pd.DataFrame([readings])[features])[0, 1])
        shown = float(result["maintenance_probability"].iloc[0])
        if abs(shown - expected) > 1e-9:
            failures.append(f"{name}: app shows {shown:.6f}, model predicts {expected:.6f}")

        rows.append({"scenario": name} | readings | {"maintenance_probability": shown, "priority": result["priority"].iloc[0]})

    table = pd.DataFrame(rows)
    print("\nScenarios scored through the app")
    print(table.round(4).to_string(index=False))

    # 3. The model's ranking agrees with the warning signs found in the EDA.
    probabilities = table["maintenance_probability"].tolist()
    if not probabilities[0] > probabilities[1] > probabilities[2]:
        failures.append("the scenarios are not ranked from most to least worrying")

    # 4. The batch tab scores a file and returns it sorted by risk.
    ranked = run_batch()
    if ranked.empty or not ranked["maintenance_probability"].is_monotonic_decreasing:
        failures.append("the batch tab did not return a list ranked by risk")
    print(f"\nBatch tab: {len(ranked)} sample engines ranked, "
          f"{ranked['maintenance_probability'].max():.1%} (first) to {ranked['maintenance_probability'].min():.1%} (last)")

    if failures:
        print("\nCHECK FAILED")
        for failure in failures:
            print(f"  - {failure}")
        config.job_summary("### Deployment check\n**Failed.** " + "; ".join(failures))
        return 1

    print("\nCHECK PASSED: the app loads the model, stores the inputs in a dataframe and reports the model's prediction")
    summary = [
        "### Deployment check",
        f"The Streamlit app loads `models/best_model.joblib` (**{metadata['algorithm']}**, "
        f"test ROC-AUC {metadata['test_metrics']['roc_auc']:.4f}) and reports the model's own predictions.",
        "",
        "| Scenario | Engine speed (rpm) | Fuel pressure | Maintenance risk | Priority |",
        "|---|---:|---:|---:|---|",
    ]
    for row in rows:
        summary.append(
            f"| {row['scenario']} | {row['engine_rpm']:.0f} | {row['fuel_pressure']:.1f} "
            f"| {row['maintenance_probability']:.1%} | {row['priority']} |"
        )
    config.job_summary("\n".join(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
