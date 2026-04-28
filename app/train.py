from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from app.config import (
        CATEGORICAL_FEATURES,
        DATASET_PATH,
        MODEL_OUTPUT_DIR,
        NUMERIC_FEATURES,
        RANDOM_STATE,
        REPORTS_OUTPUT_DIR,
        TARGET_COLUMN,
        TEST_SIZE,
        ensure_output_dirs,
    )
except ModuleNotFoundError:
    from config import (  # type: ignore
        CATEGORICAL_FEATURES,
        DATASET_PATH,
        MODEL_OUTPUT_DIR,
        NUMERIC_FEATURES,
        RANDOM_STATE,
        REPORTS_OUTPUT_DIR,
        TARGET_COLUMN,
        TEST_SIZE,
        ensure_output_dirs,
    )

MODEL_ARTIFACT_PATH = MODEL_OUTPUT_DIR / "01_trained_cost_model.joblib"
MODEL_METADATA_PATH = MODEL_OUTPUT_DIR / "01_model_metadata.json"
TRAINING_METRICS_PATH = REPORTS_OUTPUT_DIR / "01_training_metrics_report.json"
TRAINING_SUMMARY_PATH = REPORTS_OUTPUT_DIR / "01_training_summary.md"

REQUIRED_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN]


def _load_dataset(dataset_path: Path) -> pd.DataFrame:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    df = pd.read_csv(dataset_path)
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing_columns)
        )

    if df.empty:
        raise ValueError("Dataset is empty. Training cannot continue.")

    return df


def _build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def _build_candidate_pipelines() -> dict[str, Pipeline]:
    preprocessor = _build_preprocessor()
    return {
        "linear_regression": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", LinearRegression()),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=300,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def _evaluate_model(model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    predictions = model.predict(x_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = math.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _build_summary_markdown(metadata: dict[str, Any]) -> str:
    metrics = metadata["best_model_metrics"]
    tested_models = ", ".join(metadata["candidate_models"])
    return (
        "# Training Summary\n\n"
        f"- Timestamp (UTC): {metadata['trained_at_utc']}\n"
        f"- Dataset path: `{metadata['dataset_path']}`\n"
        f"- Rows used: {metadata['row_count']}\n"
        f"- Features: {', '.join(metadata['feature_columns'])}\n"
        f"- Target: `{metadata['target_column']}`\n"
        f"- Train/Test split: {metadata['train_size']}/{metadata['test_size']}\n"
        f"- Random state: {metadata['random_state']}\n"
        f"- Candidate models: {tested_models}\n"
        f"- Selected model: `{metadata['best_model_name']}`\n"
        f"- Test MAE: {metrics['mae']:.4f}\n"
        f"- Test RMSE: {metrics['rmse']:.4f}\n"
        f"- Test R2: {metrics['r2']:.4f}\n"
        f"- Saved model artifact: `{MODEL_ARTIFACT_PATH}`\n"
        f"- Saved metadata: `{MODEL_METADATA_PATH}`\n"
    )


def run_training() -> dict[str, Any]:
    ensure_output_dirs()
    df = _load_dataset(DATASET_PATH)

    x = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y = df[TARGET_COLUMN].copy()

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    candidate_pipelines = _build_candidate_pipelines()
    metrics_by_model: dict[str, dict[str, float]] = {}
    best_model_name = ""
    best_model: Pipeline | None = None
    best_rmse = float("inf")

    for model_name, pipeline in candidate_pipelines.items():
        pipeline.fit(x_train, y_train)
        metrics = _evaluate_model(pipeline, x_test, y_test)
        metrics_by_model[model_name] = metrics

        if metrics["rmse"] < best_rmse:
            best_rmse = metrics["rmse"]
            best_model_name = model_name
            best_model = pipeline

    if best_model is None:
        raise RuntimeError("No model was trained successfully.")

    joblib.dump(best_model, MODEL_ARTIFACT_PATH)

    metadata: dict[str, Any] = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(DATASET_PATH),
        "row_count": int(len(df)),
        "feature_columns": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
        "target_column": TARGET_COLUMN,
        "test_size": TEST_SIZE,
        "train_size": 1 - TEST_SIZE,
        "random_state": RANDOM_STATE,
        "candidate_models": list(candidate_pipelines.keys()),
        "metrics_by_model": metrics_by_model,
        "best_model_name": best_model_name,
        "best_model_metrics": metrics_by_model[best_model_name],
        "model_version": "v1",
        "model_artifact_path": str(MODEL_ARTIFACT_PATH),
    }

    _write_json(MODEL_METADATA_PATH, metadata)
    _write_json(
        TRAINING_METRICS_PATH,
        {
            "best_model_name": best_model_name,
            "best_model_metrics": metrics_by_model[best_model_name],
            "metrics_by_model": metrics_by_model,
        },
    )
    TRAINING_SUMMARY_PATH.write_text(
        _build_summary_markdown(metadata),
        encoding="utf-8",
    )

    return metadata


def main() -> None:
    metadata = run_training()
    print("Training completed successfully.")
    print(f"Selected model: {metadata['best_model_name']}")
    print(f"Metrics report: {TRAINING_METRICS_PATH}")
    print(f"Model artifact: {MODEL_ARTIFACT_PATH}")


if __name__ == "__main__":
    main()
