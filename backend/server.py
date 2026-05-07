from __future__ import annotations

import json
import mimetypes
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "stroke_model.joblib"
REPORT_PATH = ROOT / "reports" / "stroke_model_report.pdf"
FIGURE_DIR = ROOT / "reports" / "figures"


def load_bundle() -> dict[str, Any]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {MODEL_PATH}. Run: python -m src.stroke_ml.train"
        )
    return joblib.load(MODEL_PATH)


BUNDLE = load_bundle()
PIPELINE = BUNDLE["pipeline"]
THRESHOLD = float(BUNDLE["threshold"])
METADATA = BUNDLE["metadata"]
FEATURE_COLUMNS = BUNDLE["feature_columns"]
NUMERIC_FEATURES = set(BUNDLE["numeric_features"])
TOP_FEATURES = METADATA.get("top_features", [])


def json_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, indent=2).encode("utf-8")


def coerce_patient(payload: dict[str, Any]) -> pd.DataFrame:
    missing = [feature for feature in FEATURE_COLUMNS if feature not in payload]
    if missing:
        raise ValueError(f"Missing required field(s): {', '.join(missing)}")

    row: dict[str, Any] = {}
    for feature in FEATURE_COLUMNS:
        value = payload[feature]
        if feature in NUMERIC_FEATURES:
            if value in ("", None):
                row[feature] = np.nan
            else:
                try:
                    row[feature] = float(value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{feature} must be numeric") from exc
        else:
            row[feature] = str(value)
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def predict_patient(payload: dict[str, Any]) -> dict[str, Any]:
    frame = coerce_patient(payload)
    probability = float(PIPELINE.predict_proba(frame)[0, 1])
    prediction = int(probability >= THRESHOLD)
    if probability >= 0.35:
        risk_level = "high"
    elif probability >= THRESHOLD:
        risk_level = "elevated"
    else:
        risk_level = "low"

    signals = []
    for item in TOP_FEATURES[:6]:
        feature = item["feature"]
        signals.append(
            {
                "feature": feature,
                "value": None if pd.isna(frame.iloc[0][feature]) else frame.iloc[0][feature],
                "importance": float(item["importance_mean"]),
            }
        )

    return {
        "stroke_probability": probability,
        "threshold": THRESHOLD,
        "prediction": prediction,
        "risk_level": risk_level,
        "top_model_signals": signals,
        "disclaimer": METADATA.get("disclaimer"),
    }


def build_patient_pdf(payload: dict[str, Any], result: dict[str, Any]) -> bytes:
    buffer = BytesIO()
    with PdfPages(buffer) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.patch.set_facecolor("white")
        fig.text(0.08, 0.94, "Stroke Risk Screening Report", fontsize=20, fontweight="bold")
        fig.text(0.08, 0.89, f"Risk level: {result['risk_level'].title()}", fontsize=15)
        fig.text(0.08, 0.85, f"Predicted probability: {result['stroke_probability']:.1%}", fontsize=13)
        fig.text(0.08, 0.82, f"Decision threshold: {result['threshold']:.1%}", fontsize=11)
        fig.text(
            0.08,
            0.77,
            "This report is generated from structured clinical attributes, not from CT/MRI brain scan images.",
            fontsize=10,
            wrap=True,
        )

        y = 0.70
        fig.text(0.08, y, "Patient Inputs", fontsize=14, fontweight="bold")
        y -= 0.04
        for feature in FEATURE_COLUMNS:
            fig.text(0.10, y, f"{feature}: {payload.get(feature)}", fontsize=9)
            y -= 0.025
            if y < 0.22:
                break
        fig.text(
            0.08,
            0.12,
            "Prototype only. Not for diagnosis or emergency triage. Please consult a qualified clinician.",
            fontsize=10,
            color="#9a3412",
            wrap=True,
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8.27, 4.8))
        signals = result["top_model_signals"]
        labels = [s["feature"] for s in signals]
        values = np.array([max(0.0, s["importance"]) for s in signals], dtype=float)
        if values.max() > 0:
            values = values / values.max()
        heatmap = values.reshape(1, -1)
        im = ax.imshow(heatmap, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")
        ax.set_title("Top Model Signal Heatmap")
        ax.set_yticks([0])
        ax.set_yticklabels(["relative importance"])
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    buffer.seek(0)
    return buffer.read()


class StrokeRequestHandler(BaseHTTPRequestHandler):
    server_version = "StrokeRiskHTTP/1.0"

    def end_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def write_response(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.write_response(204, "text/plain", b"")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path == "/":
            self.write_response(
                200,
                "application/json",
                json_bytes(
                    {
                        "service": "stroke-risk-api",
                        "routes": ["/health", "/metadata", "/predict", "/report", "/figures/{filename}", "/patient-report"],
                    }
                ),
            )
            return
        if path == "/health":
            self.write_response(200, "application/json", json_bytes({"status": "ok"}))
            return
        if path == "/metadata":
            self.write_response(200, "application/json", json_bytes(METADATA))
            return
        if path == "/report":
            if not REPORT_PATH.exists():
                self.write_response(404, "application/json", json_bytes({"error": "Report has not been generated."}))
                return
            self.write_response(200, "application/pdf", REPORT_PATH.read_bytes())
            return
        if path.startswith("/figures/"):
            filename = Path(path.removeprefix("/figures/")).name
            figure_path = FIGURE_DIR / filename
            if not figure_path.exists():
                self.write_response(404, "application/json", json_bytes({"error": "Figure not found."}))
                return
            content_type = mimetypes.guess_type(str(figure_path))[0] or "application/octet-stream"
            self.write_response(200, content_type, figure_path.read_bytes())
            return
        self.write_response(404, "application/json", json_bytes({"error": "Not found"}))

    def read_json_body(self) -> dict[str, Any]:
        content_length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(content_length)
        if not raw:
            raise ValueError("Request body is empty")
        return json.loads(raw.decode("utf-8"))

    def do_POST(self) -> None:
        try:
            payload = self.read_json_body()
            result = predict_patient(payload)
            if self.path == "/predict":
                self.write_response(200, "application/json", json_bytes(result))
                return
            if self.path == "/patient-report":
                pdf_bytes = build_patient_pdf(payload, result)
                self.write_response(200, "application/pdf", pdf_bytes)
                return
            self.write_response(404, "application/json", json_bytes({"error": "Not found"}))
        except Exception as exc:
            self.write_response(400, "application/json", json_bytes({"error": str(exc)}))


def main() -> None:
    host = "127.0.0.1"
    port = 8000
    server = ThreadingHTTPServer((host, port), StrokeRequestHandler)
    print(f"Stroke risk API running at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    server.serve_forever()


if __name__ == "__main__":
    main()
