from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from app.config import (
        CATEGORICAL_FEATURES,
        INPUT_DIR,
        NUMERIC_FEATURES,
        PREDICTIONS_OUTPUT_DIR,
        REPORTS_OUTPUT_DIR,
        TARGET_COLUMN,
        ensure_output_dirs,
    )
    from app.model_utils import (
        ensure_model_artifacts_exist,
        get_model_version,
        load_trained_model,
    )
except ModuleNotFoundError:
    from config import (  # type: ignore
        CATEGORICAL_FEATURES,
        INPUT_DIR,
        NUMERIC_FEATURES,
        PREDICTIONS_OUTPUT_DIR,
        REPORTS_OUTPUT_DIR,
        TARGET_COLUMN,
        ensure_output_dirs,
    )
    from model_utils import (  # type: ignore
        ensure_model_artifacts_exist,
        get_model_version,
        load_trained_model,
    )


FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
DEFAULT_BATCH_INPUT_PATH = INPUT_DIR / "02_batch_prediction_input.csv"
DEFAULT_BATCH_OUTPUT_PATH = PREDICTIONS_OUTPUT_DIR / "02_batch_predictions.csv"
DEFAULT_BATCH_REPORT_PATH = REPORTS_OUTPUT_DIR / "02_batch_prediction_report.md"


def _load_batch_input(input_path: Path) -> pd.DataFrame:
    if not input_path.exists():
        raise FileNotFoundError(
            "Batch input file not found. "
            f"Expected path: {input_path}. "
            "Create the file under 03-Cost_Prediction_API/input/."
        )
    batch_df = pd.read_csv(input_path)
    if batch_df.empty:
        raise ValueError("Batch input file is empty. Provide at least one row.")
    return batch_df


def _validate_columns(batch_df: pd.DataFrame) -> None:
    missing_columns = [col for col in FEATURE_COLUMNS if col not in batch_df.columns]
    if missing_columns:
        raise ValueError(
            "Batch input is missing required feature columns: "
            + ", ".join(missing_columns)
        )


def _prepare_features(batch_df: pd.DataFrame) -> pd.DataFrame:
    features_df = batch_df[FEATURE_COLUMNS].copy()
    for column in CATEGORICAL_FEATURES:
        features_df[column] = features_df[column].astype(str).str.strip().str.lower()
    return features_df


def _build_report_markdown(summary: dict[str, Any]) -> str:
    has_actual = summary["has_actual_charges"]
    lines = [
        "# Batch Prediction Report",
        "",
        f"- Input file: `{summary['input_path']}`",
        f"- Output file: `{summary['output_path']}`",
        f"- Model version: `{summary['model_version']}`",
        f"- Rows processed: {summary['rows_processed']}",
        f"- Predicted charges (mean): {summary['prediction_mean']:.4f}",
        f"- Predicted charges (min): {summary['prediction_min']:.4f}",
        f"- Predicted charges (max): {summary['prediction_max']:.4f}",
    ]
    if has_actual:
        lines.append(f"- MAE vs actual `charges`: {summary['mae_vs_actual']:.4f}")
    lines.append("")
    lines.append(
        "The output CSV includes all original columns plus `predicted_charges`."
    )
    return "\n".join(lines) + "\n"


def run_batch_prediction(
    input_path: Path = DEFAULT_BATCH_INPUT_PATH,
    output_path: Path = DEFAULT_BATCH_OUTPUT_PATH,
    report_path: Path = DEFAULT_BATCH_REPORT_PATH,
) -> dict[str, Any]:
    ensure_output_dirs()
    ensure_model_artifacts_exist()

    model = load_trained_model()
    model_version = get_model_version()

    batch_df = _load_batch_input(input_path)
    _validate_columns(batch_df)
    features_df = _prepare_features(batch_df)

    predictions = model.predict(features_df)
    output_df = batch_df.copy()
    output_df["predicted_charges"] = predictions.astype(float)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_path, index=False)

    summary: dict[str, Any] = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "model_version": model_version,
        "rows_processed": int(len(output_df)),
        "prediction_mean": float(output_df["predicted_charges"].mean()),
        "prediction_min": float(output_df["predicted_charges"].min()),
        "prediction_max": float(output_df["predicted_charges"].max()),
        "has_actual_charges": TARGET_COLUMN in output_df.columns,
    }

    if TARGET_COLUMN in output_df.columns:
        mae = (output_df["predicted_charges"] - output_df[TARGET_COLUMN]).abs().mean()
        summary["mae_vs_actual"] = float(mae)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_build_report_markdown(summary), encoding="utf-8")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run batch predictions for insurance cost.")
    parser.add_argument(
        "--input-file",
        type=Path,
        default=DEFAULT_BATCH_INPUT_PATH,
        help="Path to input CSV file for batch prediction.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=DEFAULT_BATCH_OUTPUT_PATH,
        help="Path to save predicted CSV output.",
    )
    parser.add_argument(
        "--report-file",
        type=Path,
        default=DEFAULT_BATCH_REPORT_PATH,
        help="Path to save batch prediction markdown report.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = run_batch_prediction(
        input_path=args.input_file,
        output_path=args.output_file,
        report_path=args.report_file,
    )
    print("Batch prediction completed successfully.")
    print(f"Rows processed: {summary['rows_processed']}")
    print(f"Predictions file: {summary['output_path']}")
    print(f"Report file: {args.report_file}")


if __name__ == "__main__":
    main()
