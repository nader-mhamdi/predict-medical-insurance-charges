from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi.testclient import TestClient

try:
    from app.config import REPORTS_OUTPUT_DIR, ensure_output_dirs
    from app.main import app
    from app.model_utils import (
        MODEL_ARTIFACT_PATH,
        MODEL_METADATA_PATH,
        ensure_model_artifacts_exist,
        load_trained_model,
    )
    from app.train import run_training
except ModuleNotFoundError:
    from config import REPORTS_OUTPUT_DIR, ensure_output_dirs  # type: ignore
    from main import app  # type: ignore
    from model_utils import (  # type: ignore
        MODEL_ARTIFACT_PATH,
        MODEL_METADATA_PATH,
        ensure_model_artifacts_exist,
        load_trained_model,
    )
    from train import run_training  # type: ignore


SMOKE_TEST_REPORT_PATH = REPORTS_OUTPUT_DIR / "03_smoke_test_report.md"


@dataclass
class CheckResult:
    name: str
    passed: bool
    details: str


def _run_training_check() -> CheckResult:
    try:
        metadata = run_training()
        selected_model = metadata.get("best_model_name", "unknown")
        return CheckResult(
            name="Training pipeline execution",
            passed=True,
            details=f"Training completed and selected model: {selected_model}.",
        )
    except Exception as exc:
        return CheckResult(
            name="Training pipeline execution",
            passed=False,
            details=f"Training failed: {exc}",
        )


def _run_artifact_check() -> CheckResult:
    try:
        ensure_model_artifacts_exist()
        artifact_paths = f"{MODEL_ARTIFACT_PATH} and {MODEL_METADATA_PATH}"
        return CheckResult(
            name="Artifact availability",
            passed=True,
            details=f"Required artifacts exist: {artifact_paths}",
        )
    except Exception as exc:
        return CheckResult(
            name="Artifact availability",
            passed=False,
            details=f"Artifact check failed: {exc}",
        )


def _run_single_prediction_check() -> CheckResult:
    sample_payload: dict[str, Any] = {
        "age": 35,
        "sex": "female",
        "bmi": 29.4,
        "children": 2,
        "smoker": "no",
        "region": "southeast",
    }
    try:
        model = load_trained_model()
        input_df = pd.DataFrame([sample_payload])
        predicted_value = float(model.predict(input_df)[0])
        return CheckResult(
            name="Single-row prediction",
            passed=True,
            details=f"Prediction succeeded. predicted_charges={predicted_value:.4f}",
        )
    except Exception as exc:
        return CheckResult(
            name="Single-row prediction",
            passed=False,
            details=f"Single-row prediction failed: {exc}",
        )


def _run_api_health_check() -> CheckResult:
    try:
        client = TestClient(app)
        response = client.get("/health")
        body = response.json()
        if response.status_code != 200:
            return CheckResult(
                name="API /health endpoint",
                passed=False,
                details=f"Unexpected status code: {response.status_code}",
            )
        if body.get("status") != "ok":
            return CheckResult(
                name="API /health endpoint",
                passed=False,
                details=f"Unexpected response body: {body}",
            )
        return CheckResult(
            name="API /health endpoint",
            passed=True,
            details=f"Endpoint responded with status=ok and model_ready={body.get('model_ready')}.",
        )
    except Exception as exc:
        return CheckResult(
            name="API /health endpoint",
            passed=False,
            details=f"/health check failed: {exc}",
        )


def _build_report(checks: list[CheckResult]) -> str:
    timestamp = datetime.now(timezone.utc).isoformat()
    passed_count = sum(1 for check in checks if check.passed)
    total_count = len(checks)
    overall_status = "PASS" if passed_count == total_count else "FAIL"

    lines = [
        "# Smoke Test Report",
        "",
        f"- Timestamp (UTC): {timestamp}",
        f"- Overall result: **{overall_status}**",
        f"- Passed checks: {passed_count}/{total_count}",
        "",
        "## Check Details",
        "",
    ]

    for check in checks:
        mark = "PASS" if check.passed else "FAIL"
        lines.append(f"- [{mark}] {check.name}: {check.details}")

    lines.append("")
    return "\n".join(lines)


def run_smoke_tests() -> list[CheckResult]:
    return [
        _run_training_check(),
        _run_artifact_check(),
        _run_single_prediction_check(),
        _run_api_health_check(),
    ]


def main() -> None:
    ensure_output_dirs()
    checks = run_smoke_tests()
    report_text = _build_report(checks)
    SMOKE_TEST_REPORT_PATH.write_text(report_text, encoding="utf-8")

    passed_count = sum(1 for check in checks if check.passed)
    total_count = len(checks)
    print(f"Smoke tests completed: {passed_count}/{total_count} checks passed.")
    print(f"Report: {SMOKE_TEST_REPORT_PATH}")

    if passed_count != total_count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
