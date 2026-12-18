"""Shared configuration for every stage of the predictive maintenance pipeline.

Keeping paths, the expected schema and the random seed in one place means the
registration, preparation, training and deployment jobs cannot drift apart.
"""

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Folder layout (PROJECT_ROOT is the master folder / repository root)
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "engine_data.csv"
REGISTRY_PATH = DATA_DIR / "dataset_registry.json"

# Train/test splits are handed from the data preparation job to the model
# building job as a workflow artifact, so they live outside version control.
SPLITS_DIR = PROJECT_ROOT / "artifacts" / "data_splits"
PREDICTIONS_DIR = PROJECT_ROOT / "artifacts" / "predictions"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

# --------------------------------------------------------------------------
# Dataset contract
# --------------------------------------------------------------------------
DATASET_NAME = "engine-sensor-health"
DATASET_SOURCE = (
    "Automotive Vehicles Engine Health Dataset (Kaggle, CC0-1.0): "
    "https://www.kaggle.com/datasets/parvmodi/automotive-vehicles-engine-health-dataset"
)

# Raw column name -> (clean name used after preparation, description).
# Units are not stated in the file; the magnitudes are consistent with
# pressures in bar and temperatures in degrees Celsius.
EXPECTED_COLUMNS = {
    "Engine rpm": ("engine_rpm", "Engine speed in revolutions per minute"),
    "Lub oil pressure": ("lub_oil_pressure", "Lubricating oil pressure"),
    "Fuel pressure": ("fuel_pressure", "Fuel line pressure"),
    "Coolant pressure": ("coolant_pressure", "Cooling circuit pressure"),
    "lub oil temp": ("lub_oil_temp", "Lubricating oil temperature"),
    "Coolant temp": ("coolant_temp", "Coolant temperature"),
    "Engine Condition": ("engine_condition", "Target: 0 = normal, 1 = needs maintenance"),
}

RAW_TARGET = "Engine Condition"
TARGET = "engine_condition"
FEATURES = [clean for clean, _ in EXPECTED_COLUMNS.values() if clean != TARGET]
VALID_TARGET_VALUES = {0, 1}

# Physically plausible sensor ranges, as (lowest allowed, highest allowed).
# A reading outside its range is treated as a sensor or logging error and the
# row is removed during cleaning. None means no bound on that side.
PLAUSIBLE_RANGES = {
    "engine_rpm": (1, None),  # a running engine cannot report zero or negative rpm
    "lub_oil_pressure": (0, None),
    "fuel_pressure": (0, None),
    "coolant_pressure": (0, None),
    "lub_oil_temp": (0, 150),  # liquid-cooled engines do not sustain oil above 150 C
    "coolant_temp": (0, 150),  # pressurised coolant boils well below 150 C
}

# --------------------------------------------------------------------------
# Modelling
# --------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
PRIMARY_METRIC = "roc_auc"
MLFLOW_EXPERIMENT = "predictive-maintenance-engine"

# --------------------------------------------------------------------------
# Decision support
# --------------------------------------------------------------------------
# The app turns the model's probability into an inspection priority. Each
# entry is (band, lowest probability in the band), highest band first. The
# cut-offs were chosen on out-of-fold training predictions, not on the test set.
PRIORITY_BANDS = [("High", 0.70), ("Medium", 0.50), ("Lower", 0.00)]


# --------------------------------------------------------------------------
# Reporting to the GitHub Actions run page
# --------------------------------------------------------------------------
def job_summary(markdown):
    """Add a note to the summary of the running GitHub Actions job.

    GitHub provides the file to write to in GITHUB_STEP_SUMMARY. Outside
    GitHub Actions the variable is not set and this function does nothing.
    """
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(markdown.rstrip() + "\n\n")
