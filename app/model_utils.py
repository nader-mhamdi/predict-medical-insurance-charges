from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline

try:
    from app.config import MODEL_OUTPUT_DIR
except ModuleNotFoundError:
    from config import MODEL_OUTPUT_DIR  # type: ignore


MODEL_ARTIFACT_PATH = MODEL_OUTPUT_DIR / "01_trained_cost_model.joblib"
MODEL_METADATA_PATH = MODEL_OUTPUT_DIR / "01_model_metadata.json"


class ArtifactLoadError(RuntimeError):
    """Raised when saved model artifacts are missing or invalid."""


def ensure_model_artifacts_exist(
    model_path: Path = MODEL_ARTIFACT_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
) -> None:
    """Validate that both saved model and metadata files are available."""
    missing_files = [
        str(path)
        for path in (model_path, metadata_path)
        if not path.exists()
    ]
    if missing_files:
        missing_msg = ", ".join(missing_files)
        raise FileNotFoundError(
            "Required model artifacts were not found. "
            "Run training first (`python app/train.py`). "
            f"Missing: {missing_msg}"
        )


def load_trained_model(model_path: Path = MODEL_ARTIFACT_PATH) -> Pipeline:
    """Load the persisted sklearn pipeline from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            "Model artifact is missing. "
            "Run training first (`python app/train.py`). "
            f"Expected path: {model_path}"
        )

    model = joblib.load(model_path)
    if not isinstance(model, Pipeline):
        raise ArtifactLoadError(
            "Loaded model artifact is not an sklearn Pipeline instance."
        )
    return model


def load_model_metadata(metadata_path: Path = MODEL_METADATA_PATH) -> dict[str, Any]:
    """Load JSON metadata for the trained model."""
    if not metadata_path.exists():
        raise FileNotFoundError(
            "Model metadata file is missing. "
            "Run training first (`python app/train.py`). "
            f"Expected path: {metadata_path}"
        )

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ArtifactLoadError(
            f"Model metadata JSON is invalid at path: {metadata_path}"
        ) from exc

    if not isinstance(metadata, dict):
        raise ArtifactLoadError("Model metadata content must be a JSON object.")

    return metadata


def get_model_version(metadata_path: Path = MODEL_METADATA_PATH) -> str:
    """Return the model version from metadata (defaulting to v1)."""
    metadata = load_model_metadata(metadata_path)
    version = metadata.get("model_version", "v1")
    return str(version)
