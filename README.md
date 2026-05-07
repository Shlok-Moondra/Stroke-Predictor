# Stroke Risk Prediction Project

This project trains and serves a stroke-risk screening model from the dataset inside `archive.zip`.

## Important Dataset Note

The archive contains `healthcare-dataset-stroke-data.csv`, which is structured clinical data. It does not contain brain CT/MRI scan images. The trained model therefore predicts stroke risk from clinical attributes, not from scan images.

To train a scan-image model later, provide a labeled image dataset with folders or metadata such as:

- `stroke/` and `normal/` scan folders, or a CSV mapping image path to label
- Imaging modality, such as CT, MRI DWI, MRI FLAIR
- Train/validation/test split or patient IDs so the same patient is not split across sets
- De-identification confirmation

## Train

From `D:\RL Projects\stroke_project`:

```powershell
python -m src.stroke_ml.train
```

Generated outputs:

- `models/stroke_model.joblib`
- `models/metadata.json`
- `reports/stroke_model_report.pdf`
- `reports/figures/*.png`
- `reports/model_comparison.csv`
- `reports/feature_importance.csv`

## Run Backend

```powershell
python backend/server.py
```

API base URL: `http://127.0.0.1:8000`

Routes:

- `GET /health`
- `GET /metadata`
- `GET /report`
- `GET /figures/{filename}`
- `POST /predict`
- `POST /patient-report`

Example request:

```json
{
  "gender": "Female",
  "age": 67,
  "hypertension": 0,
  "heart_disease": 0,
  "ever_married": "Yes",
  "work_type": "Private",
  "Residence_type": "Urban",
  "avg_glucose_level": 120,
  "bmi": 29,
  "smoking_status": "never smoked"
}
```

## Run Frontend

From `D:\RL Projects\stroke_project\frontend`:

```powershell
npm.cmd install
npm.cmd run dev
```

The frontend expects the backend at `http://127.0.0.1:8000`. To use another API URL:

```powershell
$env:VITE_API_BASE="http://127.0.0.1:8000"
npm.cmd run dev
```

## Medical Safety

This is a prototype. It is not a medical device, diagnosis system, or emergency triage tool. Real clinical deployment would require external validation, calibration analysis, subgroup fairness review, security hardening, audit logging, model monitoring, clinician oversight, and regulatory review.
