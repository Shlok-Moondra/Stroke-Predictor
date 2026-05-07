from __future__ import annotations

import itertools
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "stroke_model.joblib"
DATA_PATH = ROOT / "data" / "raw" / "healthcare-dataset-stroke-data.csv"


def main() -> None:
    bundle = joblib.load(MODEL_PATH)
    pipeline = bundle["pipeline"]
    features = bundle["feature_columns"]
    categories = bundle["metadata"]["categories"]

    df = pd.read_csv(DATA_PATH, na_values=["N/A", "NA", ""])
    dataset_scores = pipeline.predict_proba(df[features])[:, 1]
    scored = df.copy()
    scored["model_probability"] = dataset_scores

    columns = [
        "model_probability",
        "stroke",
        "gender",
        "age",
        "hypertension",
        "heart_disease",
        "ever_married",
        "work_type",
        "Residence_type",
        "avg_glucose_level",
        "bmi",
        "smoking_status",
    ]

    print("Highest predictions in the actual dataset:")
    print(scored.sort_values("model_probability", ascending=False)[columns].head(15).to_string(index=False))

    rows = []
    ages = [40, 50, 60, 70, 80, 82]
    glucose_values = [90, 140, 200, 260, 272]
    bmi_values = [22, 28, 35, 45, 55]

    for gender, married, work, residence, smoking in itertools.product(
        categories["gender"],
        categories["ever_married"],
        categories["work_type"],
        categories["Residence_type"],
        categories["smoking_status"],
    ):
        for age, hypertension, heart_disease, glucose, bmi in itertools.product(
            ages,
            [0, 1],
            [0, 1],
            glucose_values,
            bmi_values,
        ):
            rows.append(
                {
                    "age": age,
                    "hypertension": hypertension,
                    "heart_disease": heart_disease,
                    "avg_glucose_level": glucose,
                    "bmi": bmi,
                    "gender": gender,
                    "ever_married": married,
                    "work_type": work,
                    "Residence_type": residence,
                    "smoking_status": smoking,
                }
            )

    synthetic = pd.DataFrame(rows)[features]
    synthetic = synthetic.copy()
    synthetic["model_probability"] = pipeline.predict_proba(synthetic[features])[:, 1]

    print("\nHighest predictions from controlled feature sweep:")
    print(synthetic.sort_values("model_probability", ascending=False).head(15).to_string(index=False))


if __name__ == "__main__":
    main()
