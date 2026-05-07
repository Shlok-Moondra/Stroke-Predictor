# Stroke Risk Prediction Project

This project trains a tabular clinical stroke-risk screening model from `healthcare-dataset-stroke-data.csv`.

## Dataset Reality Check

The provided archive contains structured patient attributes, not brain CT/MRI scan images. The current trained model predicts stroke risk from age, medical history, glucose, BMI, work/residence/marital status, gender, and smoking status. A scan-image model can be added later if labeled brain scan images are provided.

## Selected Model

- Model: `hist_gradient_boosting_weighted`
- Decision threshold: `0.030`
- Test ROC-AUC: `0.837`
- Test average precision: `0.242`
- Test precision: `0.126`
- Test recall: `0.838`
- Test F2: `0.392`

## Generated Artifacts

- `models/stroke_model.joblib`: trained pipeline, threshold, schema, and metadata
- `models/metadata.json`: model metadata for frontend/backend
- `reports/stroke_model_report.pdf`: downloadable PDF report
- `reports/figures/*.png`: charts and heatmaps
- `backend/server.py`: dependency-light prediction API
- `frontend`: React frontend scaffold

## Medical Safety Note

This is a prototype and must not be used as a medical diagnosis tool. It needs external validation, calibration checks, subgroup fairness review, and clinician oversight before any clinical use.
