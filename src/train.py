"""Stage 3 - Model building with experiment tracking.

Loads the train and test splits produced by the data preparation job, tunes
six tree-based classifiers with cross-validated randomised search, logs every
candidate that was tried to MLflow, evaluates the tuned models on the held-out
test set and saves the best one to models/ so the workflow can commit it.

The metadata saved next to the model carries everything the Streamlit app
needs (input ranges, priority bands) and a record of where the model came
from (data fingerprint, commit and workflow run).

Usage:  python src/train.py
"""

import json
import os
import platform
import sys
import time
import warnings
from datetime import datetime, timezone

import joblib
import mlflow
import pandas as pd
import sklearn
import xgboost
from mlflow.tracking import MlflowClient
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import config

SEED = config.RANDOM_STATE

# Metrics computed on every cross-validation fold. The search is refit on
# ROC-AUC: it measures how well a model ranks engines by risk, and unlike
# recall or F1 it cannot be maximised by simply flagging every engine.
SCORING = {
    "roc_auc": "roc_auc",
    "recall": "recall",
    "precision": "precision",
    "f1": "f1",
    "accuracy": "accuracy",
}

# algorithm -> (estimator, hyperparameter search space, candidates to sample)
SEARCH_SPACES = {
    "decision_tree": (
        DecisionTreeClassifier(random_state=SEED),
        {
            "max_depth": [3, 4, 5, 6, 8, 10, None],
            "min_samples_leaf": [1, 10, 25, 50, 100],
            "min_samples_split": [2, 20, 50],
            "criterion": ["gini", "entropy"],
        },
        20,
    ),
    "bagging": (
        BaggingClassifier(estimator=DecisionTreeClassifier(random_state=SEED), random_state=SEED),
        {
            "n_estimators": [50, 100, 200],
            "max_samples": [0.5, 0.7, 1.0],
            "max_features": [0.5, 0.75, 1.0],
            "estimator__max_depth": [4, 6, 8, 12],
            "estimator__min_samples_leaf": [1, 10, 25],
        },
        12,
    ),
    "random_forest": (
        RandomForestClassifier(random_state=SEED),
        {
            "n_estimators": [200, 300, 500],
            "max_depth": [4, 6, 8, 10, None],
            "min_samples_leaf": [1, 5, 10, 25],
            "max_features": ["sqrt", 0.5, 1.0],
        },
        15,
    ),
    "adaboost": (
        AdaBoostClassifier(estimator=DecisionTreeClassifier(random_state=SEED), random_state=SEED),
        {
            "n_estimators": [100, 200, 400],
            "learning_rate": [0.05, 0.1, 0.5, 1.0],
            "estimator__max_depth": [1, 2, 3],
        },
        12,
    ),
    "gradient_boosting": (
        GradientBoostingClassifier(random_state=SEED),
        {
            "n_estimators": [100, 200, 300],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth": [2, 3, 4],
            "subsample": [0.7, 0.85, 1.0],
            "min_samples_leaf": [1, 10, 25],
        },
        12,
    ),
    "xgboost": (
        XGBClassifier(random_state=SEED, tree_method="hist", eval_metric="logloss", n_jobs=1),
        {
            "n_estimators": [200, 400, 600],
            "learning_rate": [0.01, 0.03, 0.05, 0.1],
            "max_depth": [2, 3, 4, 5],
            "subsample": [0.7, 0.85, 1.0],
            "colsample_bytree": [0.6, 0.8, 1.0],
            "min_child_weight": [1, 5, 10],
            "reg_lambda": [1, 5, 10],
        },
        20,
    ),
}


def load_splits():
    """Read the train/test artifact written by the data preparation job."""
    train_path = config.SPLITS_DIR / "train.csv"
    test_path = config.SPLITS_DIR / "test.csv"
    for path in (train_path, test_path):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run src/prepare_data.py or download the data-splits artifact first."
            )
    train, test = pd.read_csv(train_path), pd.read_csv(test_path)
    features = [col for col in train.columns if col != config.TARGET]
    return train[features], train[config.TARGET], test[features], test[config.TARGET]


def priority_bands(validation_proba, y_validation, test_proba, y_test):
    """Share of engines, and share needing maintenance, in each priority band.

    Reported on out-of-fold training predictions (where the cut-offs were
    chosen) and on the test set (an independent check).
    """
    rows, upper = [], float("inf")
    for band, lower in config.PRIORITY_BANDS:
        row = {"band": band, "min_probability": lower, "max_probability": min(upper, 1.0)}
        for name, proba, actual in (("validation", validation_proba, y_validation), ("test", test_proba, y_test)):
            inside = (proba >= lower) & (proba < upper)
            row[f"{name}_engines"] = int(inside.sum())
            row[f"{name}_share"] = round(float(inside.mean()), 4)
            row[f"{name}_maintenance_rate"] = round(float(actual[inside].mean()), 4) if inside.any() else None
        rows.append(row)
        upper = lower
    return rows


def input_spec(X_train):
    """What the app needs to know about each sensor input.

    The allowed range is the physically plausible range used during cleaning;
    the training range lets the app warn when a reading is unlike anything the
    model has seen; the median is a sensible starting value for the form.
    """
    spec = {}
    for col in X_train.columns:
        lowest, highest = config.PLAUSIBLE_RANGES.get(col, (None, None))
        spec[col] = {
            "min_allowed": lowest,
            "max_allowed": highest,
            "train_min": round(float(X_train[col].min()), 4),
            "train_median": round(float(X_train[col].median()), 4),
            "train_max": round(float(X_train[col].max()), 4),
        }
    return spec


def test_metrics(y_true, proba, threshold=0.5):
    """Hold-out metrics. Recall, precision and F1 refer to class 1 (needs maintenance)."""
    predicted = (proba >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "recall": recall_score(y_true, predicted),
        "precision": precision_score(y_true, predicted, zero_division=0),
        "f1": f1_score(y_true, predicted),
        "accuracy": accuracy_score(y_true, predicted),
        "flagged_share": float(predicted.mean()),
    }


def setup_mlflow():
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{config.PROJECT_ROOT / 'mlflow.db'}")
    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(config.MLFLOW_EXPERIMENT) is None:
        mlflow.create_experiment(
            config.MLFLOW_EXPERIMENT,
            artifact_location=(config.PROJECT_ROOT / "mlruns").as_uri(),
        )
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)
    return tracking_uri


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    print("=" * 70)
    print("MODEL BUILDING WITH EXPERIMENT TRACKING")
    print("=" * 70)

    X_train, y_train, X_test, y_test = load_splits()
    print(f"Train: {X_train.shape[0]:,} rows   Test: {X_test.shape[0]:,} rows   Features: {list(X_train.columns)}")

    tracking_uri = setup_mlflow()
    # One id per pipeline execution, so the runs of a single execution can be
    # told apart from earlier ones in the same MLflow experiment.
    pipeline_run_id = os.environ.get("GITHUB_RUN_ID") or datetime.now().strftime("local-%Y%m%d-%H%M%S")
    print(f"MLflow tracking URI: {tracking_uri}")
    print(f"MLflow experiment:   {config.MLFLOW_EXPERIMENT}   pipeline_run_id: {pipeline_run_id}")

    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=SEED)
    comparison, candidate_rows, fitted, parent_run_ids = [], [], {}, {}
    test_predictions = pd.DataFrame({"y_true": y_test.to_numpy()})

    # Reference point: flag every engine as needing maintenance (majority class).
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    baseline_scores = test_metrics(y_test, baseline.predict_proba(X_test)[:, 1])
    with mlflow.start_run(run_name="baseline_flag_all"):
        mlflow.set_tags({"stage": "baseline", "algorithm": "baseline_flag_all", "pipeline_run_id": pipeline_run_id})
        mlflow.log_metrics({f"test_{key}": value for key, value in baseline_scores.items()})
    comparison.append(
        {"algorithm": "baseline_flag_all", "candidates_tried": 0}
        | {f"test_{key}": value for key, value in baseline_scores.items()}
    )

    for name, (estimator, space, n_iter) in SEARCH_SPACES.items():
        started = time.time()
        search = RandomizedSearchCV(
            estimator,
            space,
            n_iter=n_iter,
            scoring=SCORING,
            refit=config.PRIMARY_METRIC,
            cv=cv,
            random_state=SEED,
            n_jobs=-1,
            return_train_score=True,
        )

        with mlflow.start_run(run_name=f"tune_{name}") as parent:
            search.fit(X_train, y_train)
            results = search.cv_results_
            best = search.best_index_

            # Log every candidate that was tried as its own nested run.
            for index, params in enumerate(results["params"]):
                cv_scores = {f"cv_{metric}": float(results[f"mean_test_{metric}"][index]) for metric in SCORING}
                cv_scores["cv_roc_auc_std"] = float(results["std_test_roc_auc"][index])
                cv_scores["train_roc_auc"] = float(results["mean_train_roc_auc"][index])
                with mlflow.start_run(run_name=f"{name}_candidate_{index + 1:02d}", nested=True):
                    mlflow.set_tags({"stage": "candidate", "algorithm": name, "pipeline_run_id": pipeline_run_id})
                    mlflow.log_params(params)
                    mlflow.log_metrics(cv_scores)
                    mlflow.log_metric("rank_cv_roc_auc", int(results["rank_test_roc_auc"][index]))
                candidate_rows.append(
                    {
                        "algorithm": name,
                        "candidate": index + 1,
                        "rank_within_algorithm": int(results["rank_test_roc_auc"][index]),
                        "params": json.dumps(params, sort_keys=True),
                    }
                    | cv_scores
                )

            # Evaluate the tuned model (refit on the full training set) on the test set.
            model = search.best_estimator_
            proba = model.predict_proba(X_test)[:, 1]
            scores = test_metrics(y_test, proba)
            cv_best = {f"cv_{metric}": float(results[f"mean_test_{metric}"][best]) for metric in SCORING}
            cv_best["cv_roc_auc_std"] = float(results["std_test_roc_auc"][best])
            cv_best["train_roc_auc"] = float(results["mean_train_roc_auc"][best])

            mlflow.set_tags({"stage": "tuned_model", "algorithm": name, "pipeline_run_id": pipeline_run_id})
            mlflow.log_params({f"best_{key}": value for key, value in search.best_params_.items()})
            mlflow.log_param("candidates_tried", n_iter)
            mlflow.log_param("cv_folds", config.CV_FOLDS)
            mlflow.log_metrics(cv_best)
            mlflow.log_metrics({f"test_{key}": value for key, value in scores.items()})
            parent_run_ids[name] = parent.info.run_id

        fitted[name] = model
        test_predictions[name] = proba
        elapsed = time.time() - started
        comparison.append(
            {"algorithm": name, "candidates_tried": n_iter}
            | cv_best
            | {f"test_{key}": value for key, value in scores.items()}
            | {"best_params": json.dumps(search.best_params_, sort_keys=True), "tuning_seconds": round(elapsed, 1)}
        )
        print(
            f"\n[{name}] {n_iter} candidates x {config.CV_FOLDS} folds in {elapsed:.1f}s"
            f"\n  best params: {search.best_params_}"
            f"\n  CV ROC-AUC {cv_best['cv_roc_auc']:.4f} (+/- {cv_best['cv_roc_auc_std']:.4f})"
            f"   test ROC-AUC {scores['roc_auc']:.4f}   test recall {scores['recall']:.4f}"
            f"   test precision {scores['precision']:.4f}   test F1 {scores['f1']:.4f}"
        )

    comparison = pd.DataFrame(comparison)
    candidates = pd.DataFrame(candidate_rows)

    # The champion is chosen on cross-validated ROC-AUC only. Test scores are
    # reported but never used for selection, so they stay an unbiased estimate.
    tuned = comparison[comparison["algorithm"] != "baseline_flag_all"]
    champion = tuned.sort_values("cv_roc_auc", ascending=False).iloc[0]
    champion_name = champion["algorithm"]
    comparison["selected"] = comparison["algorithm"] == champion_name

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = config.MODELS_DIR / "best_model.joblib"
    joblib.dump(fitted[champion_name], model_path)

    # Out-of-fold probabilities of the selected model: every training engine is
    # scored by a model that never saw it. They describe the priority bands
    # without using the test set to choose anything.
    out_of_fold = cross_val_predict(clone(fitted[champion_name]), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    bands = priority_bands(
        out_of_fold, y_train.to_numpy(), test_predictions[champion_name].to_numpy(), y_test.to_numpy()
    )

    split_summary_path = config.SPLITS_DIR / "split_summary.json"
    split_summary = json.loads(split_summary_path.read_text()) if split_summary_path.exists() else {}

    metadata = {
        "algorithm": champion_name,
        "selection_metric": f"cv_{config.PRIMARY_METRIC}",
        "best_params": json.loads(champion["best_params"]),
        "cv_metrics": {key: round(float(champion[key]), 4) for key in champion.index if key.startswith(("cv_", "train_"))},
        "test_metrics": {key[5:]: round(float(champion[key]), 4) for key in champion.index if key.startswith("test_")},
        "decision_threshold": 0.5,
        "priority_bands": bands,
        "features": list(X_train.columns),
        "inputs": input_spec(X_train),
        "target": config.TARGET,
        "positive_class": "1 = needs maintenance",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_maintenance_share": round(float(y_train.mean()), 4),
        "dataset_sha256": split_summary.get("source_sha256"),
        "mlflow_experiment": config.MLFLOW_EXPERIMENT,
        "mlflow_run_id": parent_run_ids[champion_name],
        "pipeline_run_id": pipeline_run_id,
        # Filled in by GitHub Actions; empty when the script is run by hand.
        "repository": os.environ.get("GITHUB_REPOSITORY"),
        "commit": os.environ.get("GITHUB_SHA"),
        "pipeline_run_number": os.environ.get("GITHUB_RUN_NUMBER"),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "mlflow": mlflow.__version__,
        },
    }
    metadata_path = config.MODELS_DIR / "best_model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

    comparison.to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)
    candidates.to_csv(config.REPORTS_DIR / "experiment_log.csv", index=False)
    test_predictions.to_csv(config.PREDICTIONS_DIR / "test_predictions.csv", index=False)

    # Attach the saved model to its MLflow run and mark that run as the champion.
    client = MlflowClient()
    champion_run = parent_run_ids[champion_name]
    client.set_tag(champion_run, "champion", "true")
    for row in bands:
        client.log_metric(champion_run, f"test_share_{row['band'].lower()}_priority", row["test_share"])
        client.log_metric(champion_run, f"test_maintenance_rate_{row['band'].lower()}_priority", row["test_maintenance_rate"])
    client.log_artifact(champion_run, str(model_path), artifact_path="model")
    client.log_artifact(champion_run, str(metadata_path), artifact_path="model")

    print("\n" + "=" * 70)
    print("MODEL COMPARISON (selection on cross-validated ROC-AUC)")
    print("=" * 70)
    columns = ["algorithm", "candidates_tried", "cv_roc_auc", "test_roc_auc", "test_recall", "test_precision", "test_f1", "test_accuracy"]
    print(comparison[columns].round(4).to_string(index=False))
    print(f"\nCandidates logged to MLflow: {len(candidates)} (plus {len(SEARCH_SPACES)} tuned-model runs and 1 baseline run)")
    print(f"Best model: {champion_name}   CV ROC-AUC {champion['cv_roc_auc']:.4f}   test ROC-AUC {champion['test_roc_auc']:.4f}")

    print("\nPriority bands of the best model (share of engines / share of those needing maintenance)")
    for row in bands:
        print(
            f"  {row['band']:<7} probability {row['min_probability']:.2f} to {row['max_probability']:.2f}"
            f"   out-of-fold: {row['validation_share']:6.1%} / {row['validation_maintenance_rate']:6.1%}"
            f"   test: {row['test_share']:6.1%} / {row['test_maintenance_rate']:6.1%}"
        )
    print(f"\nSaved {model_path.relative_to(config.PROJECT_ROOT)} and {metadata_path.relative_to(config.PROJECT_ROOT)}")

    summary = [
        "### Model building with experiment tracking",
        f"{len(candidates)} hyperparameter candidates logged to MLflow. "
        f"Selected on cross-validated ROC-AUC: **{champion_name}**.",
        "",
        "| Model | Candidates | CV ROC-AUC | Test ROC-AUC | Test recall | Test precision |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in comparison.itertuples():
        cv_score = "-" if pd.isna(row.cv_roc_auc) else f"{row.cv_roc_auc:.4f}"
        name = f"**{row.algorithm}**" if row.selected else row.algorithm
        summary.append(
            f"| {name} | {row.candidates_tried} | {cv_score} | {row.test_roc_auc:.4f} "
            f"| {row.test_recall:.4f} | {row.test_precision:.4f} |"
        )
    config.job_summary("\n".join(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
