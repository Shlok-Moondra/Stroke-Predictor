from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "raw" / "healthcare-dataset-stroke-data.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

TARGET = "stroke"
DROP_COLUMNS = ["id"]
NUMERIC_FEATURES = ["age", "hypertension", "heart_disease", "avg_glucose_level", "bmi"]
CATEGORICAL_FEATURES = [
    "gender",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass
class CandidateResult:
    name: str
    pipeline: Pipeline
    threshold: float
    validation_metrics: dict[str, float]
    test_metrics: dict[str, float]


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, na_values=["N/A", "NA", ""])
    missing = [col for col in FEATURES + [TARGET] if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return df.drop(columns=[col for col in DROP_COLUMNS if col in df.columns])


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def candidate_models() -> dict[str, Any]:
    return {
        "logistic_regression_balanced": LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            solver="lbfgs",
            random_state=42,
        ),
        "random_forest_balanced": RandomForestClassifier(
            n_estimators=450,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        ),
        "hist_gradient_boosting_weighted": HistGradientBoostingClassifier(
            learning_rate=0.045,
            max_iter=260,
            max_leaf_nodes=21,
            l2_regularization=0.08,
            early_stopping=True,
            random_state=42,
        ),
    }


def make_pipeline(model: Any) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("model", model),
        ]
    )


def fit_pipeline(pipeline: Pipeline, x: pd.DataFrame, y: pd.Series) -> Pipeline:
    weights = compute_sample_weight(class_weight="balanced", y=y)
    model = pipeline.named_steps["model"]
    supports_weight = "sample_weight" in model.fit.__code__.co_varnames
    if supports_weight:
        pipeline.fit(x, y, model__sample_weight=weights)
    else:
        pipeline.fit(x, y)
    return pipeline


def predict_scores(pipeline: Pipeline, x: pd.DataFrame) -> np.ndarray:
    if hasattr(pipeline.named_steps["model"], "predict_proba"):
        return pipeline.predict_proba(x)[:, 1]
    decision = pipeline.decision_function(x)
    return 1 / (1 + np.exp(-decision))


def tune_threshold(y_true: pd.Series, scores: np.ndarray) -> tuple[float, float]:
    best_threshold = 0.5
    best_score = -1.0
    for threshold in np.linspace(0.03, 0.75, 145):
        preds = (scores >= threshold).astype(int)
        score = fbeta_score(y_true, preds, beta=2, zero_division=0)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold, float(best_score)


def compute_metrics(y_true: pd.Series, scores: np.ndarray, threshold: float) -> dict[str, float]:
    preds = (scores >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "brier_score": float(brier_score_loss(y_true, scores)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "f2": float(fbeta_score(y_true, preds, beta=2, zero_division=0)),
        "threshold": float(threshold),
    }


def choose_best(results: list[CandidateResult]) -> CandidateResult:
    return max(
        results,
        key=lambda r: (
            r.validation_metrics["average_precision"],
            r.validation_metrics["f2"],
            r.validation_metrics["roc_auc"],
        ),
    )


def clean_feature_name(name: str) -> str:
    name = name.replace("num__", "").replace("cat__", "")
    name = name.replace("gender_", "gender: ")
    name = name.replace("ever_married_", "ever married: ")
    name = name.replace("work_type_", "work type: ")
    name = name.replace("Residence_type_", "residence: ")
    name = name.replace("smoking_status_", "smoking: ")
    return name.replace("_", " ")


def save_model_artifact(
    pipeline: Pipeline,
    threshold: float,
    metadata: dict[str, Any],
    path: Path,
) -> None:
    bundle = {
        "pipeline": pipeline,
        "threshold": threshold,
        "metadata": metadata,
        "feature_columns": FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
    }
    joblib.dump(bundle, path)


def plot_class_balance(df: pd.DataFrame, path: Path) -> None:
    counts = df[TARGET].value_counts().sort_index()
    labels = ["No stroke", "Stroke"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(labels, counts.values, color=["#1f77b4", "#d95f02"])
    ax.set_title("Class Balance")
    ax.set_ylabel("Rows")
    ax.bar_label(bars)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_missingness(df: pd.DataFrame, path: Path) -> None:
    missing_pct = df[FEATURES].isna().mean().sort_values(ascending=False) * 100
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(missing_pct.index[::-1], missing_pct.values[::-1], color="#3b8ea5")
    ax.set_title("Missing Values by Feature")
    ax.set_xlabel("Missing rows (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, path: Path) -> None:
    encoded = pd.get_dummies(df[FEATURES + [TARGET]], drop_first=False, dummy_na=True)
    corr_with_target = encoded.corr(numeric_only=True)[TARGET].abs().sort_values(ascending=False)
    selected = corr_with_target.index[:15].tolist()
    corr = encoded[selected].corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_title("Correlation Heatmap: Top Stroke-Related Signals")
    ax.set_xticks(range(len(selected)))
    ax.set_yticks(range(len(selected)))
    ax.set_xticklabels([clean_feature_name(x) for x in selected], rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels([clean_feature_name(x) for x in selected], fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_confusion(y_true: pd.Series, scores: np.ndarray, threshold: float, path: Path) -> None:
    preds = (scores >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=["No stroke", "Stroke"]).plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False,
    )
    ax.set_title(f"Test Confusion Matrix at Threshold {threshold:.2f}")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_precision_recall(y_true: pd.Series, scores: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    PrecisionRecallDisplay.from_predictions(y_true, scores, ax=ax, color="#0b7285")
    baseline = y_true.mean()
    ax.axhline(baseline, color="#d9480f", linestyle="--", label=f"Baseline prevalence {baseline:.1%}")
    ax.set_title("Precision-Recall Curve on Holdout Test Set")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_feature_importance(
    pipeline: Pipeline,
    x_valid: pd.DataFrame,
    y_valid: pd.Series,
    path: Path,
) -> pd.DataFrame:
    result = permutation_importance(
        pipeline,
        x_valid,
        y_valid,
        scoring="average_precision",
        n_repeats=12,
        random_state=42,
        n_jobs=-1,
    )
    importance = pd.DataFrame(
        {
            "feature": FEATURES,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)

    top = importance.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color="#2f9e44")
    ax.set_title("Permutation Feature Importance")
    ax.set_xlabel("Drop in average precision when feature is shuffled")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return importance


def plot_patient_signal_heatmap(df: pd.DataFrame, path: Path) -> None:
    sample = df.sort_values(["stroke", "age", "avg_glucose_level"], ascending=False).iloc[0]
    signal_features = ["age", "avg_glucose_level", "bmi", "hypertension", "heart_disease"]
    values = []
    labels = []
    for feature in signal_features:
        series = df[feature].dropna()
        value = sample[feature]
        if feature in {"hypertension", "heart_disease"}:
            score = float(value)
            label = f"{feature}: {int(value)}"
        else:
            score = float((series <= value).mean())
            label = f"{feature}: {value:.1f}"
        values.append(score)
        labels.append(label)

    matrix = np.array(values).reshape(1, -1)
    fig, ax = plt.subplots(figsize=(9, 2.4))
    im = ax.imshow(matrix, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")
    ax.set_title("Example Patient Risk-Signal Heatmap")
    ax.set_yticks([0])
    ax.set_yticklabels(["relative signal"])
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def add_text_page(pdf: PdfPages, title: str, lines: list[str]) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    fig.text(0.08, 0.93, title, fontsize=20, fontweight="bold", color="#102a43")
    y = 0.86
    for line in lines:
        fig.text(0.08, y, line, fontsize=11, color="#243b53", wrap=True)
        y -= 0.045
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_image_page(pdf: PdfPages, title: str, image_paths: list[Path]) -> None:
    fig, axes = plt.subplots(len(image_paths), 1, figsize=(8.27, 11.69))
    if len(image_paths) == 1:
        axes = [axes]
    fig.suptitle(title, fontsize=18, fontweight="bold", y=0.98)
    for ax, image_path in zip(axes, image_paths):
        image = plt.imread(image_path)
        ax.imshow(image)
        ax.axis("off")
    fig.tight_layout(rect=[0.03, 0.03, 0.97, 0.95])
    pdf.savefig(fig)
    plt.close(fig)


def build_pdf_report(
    report_path: Path,
    dataset_shape: tuple[int, int],
    prevalence: float,
    best_name: str,
    model_table: pd.DataFrame,
    metrics: dict[str, float],
    figures: dict[str, Path],
) -> None:
    with PdfPages(report_path) as pdf:
        add_text_page(
            pdf,
            "Stroke Risk Model Report",
            [
                "Purpose: Train a screening-oriented model that estimates stroke risk from structured clinical attributes.",
                f"Dataset: {dataset_shape[0]} rows and {dataset_shape[1]} columns from healthcare-dataset-stroke-data.csv.",
                f"Observed stroke prevalence: {prevalence:.2%}. This is highly imbalanced, so recall, PR-AUC, F2, and threshold tuning matter more than raw accuracy.",
                f"Selected model: {best_name}. Decision threshold: {metrics['threshold']:.3f}.",
                f"Holdout ROC-AUC: {metrics['roc_auc']:.3f}. Holdout average precision: {metrics['average_precision']:.3f}.",
                f"Holdout precision: {metrics['precision']:.3f}. Holdout recall: {metrics['recall']:.3f}. Holdout F2: {metrics['f2']:.3f}.",
                "Important limitation: the provided archive contains tabular patient data, not CT/MRI scan images. This report is therefore not an image-diagnosis model.",
                "Clinical use: this is a prototype screening aid only. It requires external validation, calibration review, bias checks, and clinician oversight before any real-world use.",
            ],
        )

        table_lines = ["Validation model comparison:"]
        for _, row in model_table.iterrows():
            table_lines.append(
                f"- {row['model']}: PR-AUC {row['average_precision']:.3f}, ROC-AUC {row['roc_auc']:.3f}, recall {row['recall']:.3f}, F2 {row['f2']:.3f}, threshold {row['threshold']:.3f}"
            )
        add_text_page(pdf, "Model Selection", table_lines)
        add_image_page(pdf, "Data Quality and Class Balance", [figures["class_balance"], figures["missingness"]])
        add_image_page(pdf, "Holdout Performance", [figures["confusion"], figures["precision_recall"]])
        add_image_page(pdf, "Explainability Visuals", [figures["correlation"], figures["importance"]])
        add_image_page(pdf, "Patient-Level Heatmap Example", [figures["patient_heatmap"]])


def train(args: argparse.Namespace) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset(args.data_path)
    x = df[FEATURES]
    y = df[TARGET].astype(int)

    x_train_full, x_test, y_train_full, y_test = train_test_split(
        x,
        y,
        test_size=0.15,
        stratify=y,
        random_state=42,
    )
    x_train, x_valid, y_train, y_valid = train_test_split(
        x_train_full,
        y_train_full,
        test_size=0.1765,
        stratify=y_train_full,
        random_state=42,
    )

    results: list[CandidateResult] = []
    for name, model in candidate_models().items():
        pipeline = make_pipeline(clone(model))
        fit_pipeline(pipeline, x_train, y_train)
        valid_scores = predict_scores(pipeline, x_valid)
        threshold, _ = tune_threshold(y_valid, valid_scores)
        validation_metrics = compute_metrics(y_valid, valid_scores, threshold)
        test_scores = predict_scores(pipeline, x_test)
        test_metrics = compute_metrics(y_test, test_scores, threshold)
        results.append(
            CandidateResult(
                name=name,
                pipeline=pipeline,
                threshold=threshold,
                validation_metrics=validation_metrics,
                test_metrics=test_metrics,
            )
        )

    best = choose_best(results)
    final_pipeline = make_pipeline(clone(candidate_models()[best.name]))
    fit_pipeline(final_pipeline, x_train_full, y_train_full)
    final_test_scores = predict_scores(final_pipeline, x_test)
    final_test_metrics = compute_metrics(y_test, final_test_scores, best.threshold)

    model_table = pd.DataFrame(
        [
            {"model": r.name, **r.validation_metrics}
            for r in sorted(results, key=lambda item: item.validation_metrics["average_precision"], reverse=True)
        ]
    )
    model_table.to_csv(REPORT_DIR / "model_comparison.csv", index=False)

    figures = {
        "class_balance": FIGURE_DIR / "class_balance.png",
        "missingness": FIGURE_DIR / "missingness.png",
        "correlation": FIGURE_DIR / "correlation_heatmap.png",
        "confusion": FIGURE_DIR / "confusion_matrix.png",
        "precision_recall": FIGURE_DIR / "precision_recall_curve.png",
        "importance": FIGURE_DIR / "feature_importance.png",
        "patient_heatmap": FIGURE_DIR / "patient_signal_heatmap.png",
    }

    plot_class_balance(df, figures["class_balance"])
    plot_missingness(df, figures["missingness"])
    plot_correlation_heatmap(df, figures["correlation"])
    plot_confusion(y_test, final_test_scores, best.threshold, figures["confusion"])
    plot_precision_recall(y_test, final_test_scores, figures["precision_recall"])
    importance = plot_feature_importance(final_pipeline, x_valid, y_valid, figures["importance"])
    importance.to_csv(REPORT_DIR / "feature_importance.csv", index=False)
    plot_patient_signal_heatmap(df, figures["patient_heatmap"])

    categories = {
        col: sorted(str(v) for v in df[col].dropna().unique().tolist())
        for col in CATEGORICAL_FEATURES
    }
    metadata = {
        "selected_model": best.name,
        "threshold": best.threshold,
        "features": FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "categories": categories,
        "dataset_rows": int(df.shape[0]),
        "dataset_columns": int(df.shape[1]),
        "stroke_prevalence": float(y.mean()),
        "validation_metrics": best.validation_metrics,
        "test_metrics": final_test_metrics,
        "model_comparison": model_table.to_dict(orient="records"),
        "top_features": importance.head(8).to_dict(orient="records"),
        "disclaimer": "Prototype screening model trained on tabular clinical data, not brain scan images. Not for diagnosis.",
    }

    save_model_artifact(final_pipeline, best.threshold, metadata, MODEL_DIR / "stroke_model.joblib")
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    build_pdf_report(
        REPORT_DIR / "stroke_model_report.pdf",
        dataset_shape=df.shape,
        prevalence=float(y.mean()),
        best_name=best.name,
        model_table=model_table,
        metrics=final_test_metrics,
        figures=figures,
    )

    overview = f"""# Stroke Risk Prediction Project

This project trains a tabular clinical stroke-risk screening model from `healthcare-dataset-stroke-data.csv`.

## Dataset Reality Check

The provided archive contains structured patient attributes, not brain CT/MRI scan images. The current trained model predicts stroke risk from age, medical history, glucose, BMI, work/residence/marital status, gender, and smoking status. A scan-image model can be added later if labeled brain scan images are provided.

## Selected Model

- Model: `{best.name}`
- Decision threshold: `{best.threshold:.3f}`
- Test ROC-AUC: `{final_test_metrics['roc_auc']:.3f}`
- Test average precision: `{final_test_metrics['average_precision']:.3f}`
- Test precision: `{final_test_metrics['precision']:.3f}`
- Test recall: `{final_test_metrics['recall']:.3f}`
- Test F2: `{final_test_metrics['f2']:.3f}`

## Generated Artifacts

- `models/stroke_model.joblib`: trained pipeline, threshold, schema, and metadata
- `models/metadata.json`: model metadata for frontend/backend
- `reports/stroke_model_report.pdf`: downloadable PDF report
- `reports/figures/*.png`: charts and heatmaps
- `backend/server.py`: dependency-light prediction API
- `frontend`: React frontend scaffold

## Medical Safety Note

This is a prototype and must not be used as a medical diagnosis tool. It needs external validation, calibration checks, subgroup fairness review, and clinician oversight before any clinical use.
"""
    (REPORT_DIR / "project_overview.md").write_text(overview, encoding="utf-8")

    print(json.dumps({"selected_model": best.name, "test_metrics": final_test_metrics}, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a stroke risk prediction model.")
    parser.add_argument("--data-path", type=Path, default=DATA_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
