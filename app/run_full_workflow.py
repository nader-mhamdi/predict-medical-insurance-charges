from __future__ import annotations

import json
import socket
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

try:
    from app.config import (
        CATEGORICAL_FEATURES,
        DATASET_PATH,
        INPUT_DIR,
        NUMERIC_FEATURES,
        PROJECT_DIR,
        REPORTS_OUTPUT_DIR,
        ensure_output_dirs,
    )
    from app.model_utils import (
        MODEL_ARTIFACT_PATH,
        MODEL_METADATA_PATH,
        ensure_model_artifacts_exist,
    )
    from app.predict_batch import (
        DEFAULT_BATCH_INPUT_PATH,
        run_batch_prediction,
    )
    from app.train import (
        TRAINING_METRICS_PATH,
        TRAINING_SUMMARY_PATH,
        run_training,
    )
except ModuleNotFoundError:
    from config import (  # type: ignore
        CATEGORICAL_FEATURES,
        DATASET_PATH,
        INPUT_DIR,
        NUMERIC_FEATURES,
        PROJECT_DIR,
        REPORTS_OUTPUT_DIR,
        ensure_output_dirs,
    )
    from model_utils import (  # type: ignore
        MODEL_ARTIFACT_PATH,
        MODEL_METADATA_PATH,
        ensure_model_artifacts_exist,
    )
    from predict_batch import (  # type: ignore
        DEFAULT_BATCH_INPUT_PATH,
        run_batch_prediction,
    )
    from train import (  # type: ignore
        TRAINING_METRICS_PATH,
        TRAINING_SUMMARY_PATH,
        run_training,
    )


WORKFLOW_REPORT_PATH = REPORTS_OUTPUT_DIR / "04_full_workflow_report.md"
SAMPLE_PREDICT_PAYLOAD = {
    "age": 35,
    "sex": "female",
    "bmi": 29.4,
    "children": 2,
    "smoker": "no",
    "region": "southeast",
}


@dataclass
class WorkflowStepResult:
    name: str
    passed: bool
    details: str


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_server(base_url: str, timeout_seconds: float = 20.0) -> dict[str, Any]:
    start = time.time()
    last_error = ""
    with httpx.Client(timeout=2.0) as client:
        while time.time() - start <= timeout_seconds:
            try:
                response = client.get(f"{base_url}/health")
                if response.status_code == 200:
                    return response.json()
                last_error = f"Status {response.status_code}"
            except Exception as exc:  # pragma: no cover
                last_error = str(exc)
            time.sleep(0.4)
    raise RuntimeError(f"API server did not become ready in time. Last error: {last_error}")


def _ensure_batch_input_file(batch_input_path: Path) -> Path:
    if batch_input_path.exists():
        return batch_input_path

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Cannot create batch input sample because dataset is missing: {DATASET_PATH}"
        )

    source_df = pd.read_csv(DATASET_PATH)
    required_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    sample_df = source_df[required_columns].head(20).copy()
    batch_input_path.parent.mkdir(parents=True, exist_ok=True)
    sample_df.to_csv(batch_input_path, index=False)
    return batch_input_path


def _run_training_step() -> WorkflowStepResult:
    try:
        metadata = run_training()
        return WorkflowStepResult(
            name="1) Run training",
            passed=True,
            details=(
                f"Training completed. Selected model: {metadata.get('best_model_name')}. "
                f"Metrics file: {TRAINING_METRICS_PATH.name}"
            ),
        )
    except Exception as exc:
        return WorkflowStepResult(
            name="1) Run training",
            passed=False,
            details=f"Training step failed: {exc}",
        )


def _run_artifact_validation_step() -> WorkflowStepResult:
    try:
        ensure_model_artifacts_exist()
        if not TRAINING_SUMMARY_PATH.exists() or not TRAINING_METRICS_PATH.exists():
            raise FileNotFoundError(
                "Training report files are missing even though model artifacts exist."
            )
        return WorkflowStepResult(
            name="2) Confirm model/report files exist",
            passed=True,
            details=(
                f"Found artifacts: {MODEL_ARTIFACT_PATH.name}, {MODEL_METADATA_PATH.name}, "
                f"{TRAINING_METRICS_PATH.name}, {TRAINING_SUMMARY_PATH.name}."
            ),
        )
    except Exception as exc:
        return WorkflowStepResult(
            name="2) Confirm model/report files exist",
            passed=False,
            details=f"Artifact validation failed: {exc}",
        )


def _run_api_steps() -> list[WorkflowStepResult]:
    results: list[WorkflowStepResult] = []
    server_process: subprocess.Popen[str] | None = None
    port = _pick_free_port()
    base_url = f"http://127.0.0.1:{port}"

    try:
        server_process = subprocess.Popen(
            [
                str(PROJECT_DIR / ".venv" / "bin" / "python"),
                "-m",
                "uvicorn",
                "app.main:app",
                "--app-dir",
                str(PROJECT_DIR),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )

        health_body = _wait_for_server(base_url)
        results.append(
            WorkflowStepResult(
                name="3) Start API server and call /health",
                passed=True,
                details=f"Server started on port {port}. /health response: {json.dumps(health_body)}",
            )
        )

        with httpx.Client(timeout=10.0) as client:
            predict_response = client.post(
                f"{base_url}/predict",
                json=SAMPLE_PREDICT_PAYLOAD,
            )

        if predict_response.status_code != 200:
            raise RuntimeError(
                f"/predict returned unexpected status {predict_response.status_code}: "
                f"{predict_response.text}"
            )

        predict_body = predict_response.json()
        results.append(
            WorkflowStepResult(
                name="4) Call /predict with sample JSON",
                passed=True,
                details=f"/predict response: {json.dumps(predict_body)}",
            )
        )
    except Exception as exc:
        if not any(step.name.startswith("3)") for step in results):
            results.append(
                WorkflowStepResult(
                    name="3) Start API server and call /health",
                    passed=False,
                    details=f"API health step failed: {exc}",
                )
            )
        else:
            results.append(
                WorkflowStepResult(
                    name="4) Call /predict with sample JSON",
                    passed=False,
                    details=f"Predict step failed: {exc}",
                )
            )
    finally:
        if server_process is not None:
            server_process.terminate()
            try:
                server_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server_process.kill()
    return results


def _run_batch_step() -> WorkflowStepResult:
    try:
        batch_input_path = _ensure_batch_input_file(DEFAULT_BATCH_INPUT_PATH)
        summary = run_batch_prediction(input_path=batch_input_path)
        return WorkflowStepResult(
            name="5) Run optional batch prediction",
            passed=True,
            details=(
                f"Batch prediction completed for {summary['rows_processed']} rows. "
                f"Output file: {Path(summary['output_path']).name}."
            ),
        )
    except Exception as exc:
        return WorkflowStepResult(
            name="5) Run optional batch prediction",
            passed=False,
            details=f"Batch prediction failed: {exc}",
        )


def _build_report(step_results: list[WorkflowStepResult]) -> str:
    total_steps = len(step_results)
    passed_steps = sum(1 for result in step_results if result.passed)
    overall_status = "PASS" if total_steps == passed_steps else "FAIL"

    lines = [
        "# Full Workflow Report",
        "",
        f"- Timestamp (UTC): {datetime.now(timezone.utc).isoformat()}",
        f"- Overall result: **{overall_status}**",
        f"- Passed steps: {passed_steps}/{total_steps}",
        f"- Dataset used: `{DATASET_PATH}`",
        "",
        "## Step Results",
        "",
    ]

    for result in step_results:
        marker = "PASS" if result.passed else "FAIL"
        lines.append(f"- [{marker}] {result.name}: {result.details}")

    lines.append("")
    return "\n".join(lines)


def run_full_workflow() -> list[WorkflowStepResult]:
    step_results = [
        _run_training_step(),
        _run_artifact_validation_step(),
    ]
    step_results.extend(_run_api_steps())
    step_results.append(_run_batch_step())
    return step_results


def main() -> None:
    ensure_output_dirs()
    results = run_full_workflow()
    report = _build_report(results)
    WORKFLOW_REPORT_PATH.write_text(report, encoding="utf-8")

    passed_steps = sum(1 for result in results if result.passed)
    print(f"Full workflow completed: {passed_steps}/{len(results)} steps passed.")
    print(f"Report: {WORKFLOW_REPORT_PATH}")

    if passed_steps != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
