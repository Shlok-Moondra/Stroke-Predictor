import { Activity, Download, FileText, HeartPulse, Loader2, ShieldAlert } from "lucide-react";
import React, { useMemo, useState } from "react";

const API_BASE = import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:8000";

const defaults = {
  gender: "Female",
  age: 67,
  hypertension: 0,
  heart_disease: 0,
  ever_married: "Yes",
  work_type: "Private",
  Residence_type: "Urban",
  avg_glucose_level: 120,
  bmi: 29,
  smoking_status: "never smoked",
};

const options = {
  gender: ["Female", "Male", "Other"],
  ever_married: ["Yes", "No"],
  work_type: ["Private", "Self-employed", "Govt_job", "children", "Never_worked"],
  Residence_type: ["Urban", "Rural"],
  smoking_status: ["never smoked", "formerly smoked", "smokes", "Unknown"],
};

function Field({ label, children }) {
  return (
    <label className="field">
      <span>{label}</span>
      {children}
    </label>
  );
}

function SelectField({ label, name, value, onChange }) {
  return (
    <Field label={label}>
      <select name={name} value={value} onChange={onChange}>
        {options[name].map((item) => (
          <option key={item} value={item}>
            {item}
          </option>
        ))}
      </select>
    </Field>
  );
}

function NumberField({ label, name, value, onChange, min, max, step = 1 }) {
  return (
    <Field label={label}>
      <input name={name} type="number" value={value} min={min} max={max} step={step} onChange={onChange} />
    </Field>
  );
}

function Toggle({ label, name, value, onChange }) {
  return (
    <button
      type="button"
      className={`toggle ${Number(value) === 1 ? "active" : ""}`}
      onClick={() => onChange({ target: { name, value: Number(value) === 1 ? 0 : 1 } })}
      aria-pressed={Number(value) === 1}
    >
      <span>{label}</span>
      <strong>{Number(value) === 1 ? "Yes" : "No"}</strong>
    </button>
  );
}

export default function App() {
  const [form, setForm] = useState(defaults);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const gaugeStyle = useMemo(() => {
    const probability = result?.stroke_probability ?? 0;
    return { "--risk": `${Math.min(100, Math.round(probability * 100))}%` };
  }, [result]);

  function updateField(event) {
    const { name, value } = event.target;
    setForm((current) => ({ ...current, [name]: value }));
  }

  async function predict() {
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const response = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(form),
      });
      const body = await response.json();
      if (!response.ok) throw new Error(body.error ?? "Prediction failed");
      setResult(body);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function downloadPatientReport() {
    setError("");
    try {
      const response = await fetch(`${API_BASE}/patient-report`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(form),
      });
      if (!response.ok) {
        const body = await response.json();
        throw new Error(body.error ?? "Could not create report");
      }
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "stroke_patient_report.pdf";
      link.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(err.message);
    }
  }

  return (
    <main className="app">
      <section className="topbar">
        <div>
          <p className="eyebrow">Clinical screening prototype</p>
          <h1>Stroke Risk Workbench</h1>
        </div>
        <a className="iconButton" href={`${API_BASE}/report`} title="Download model PDF report">
          <Download size={18} />
          <span>Model report</span>
        </a>
      </section>

      <section className="workspace">
        <form className="panel" onSubmit={(event) => event.preventDefault()}>
          <div className="panelHeader">
            <HeartPulse size={22} />
            <div>
              <h2>Patient Inputs</h2>
              <p>Structured clinical data, not scan-image diagnosis.</p>
            </div>
          </div>

          <div className="grid">
            <SelectField label="Gender" name="gender" value={form.gender} onChange={updateField} />
            <NumberField label="Age" name="age" value={form.age} min="0" max="120" step="0.1" onChange={updateField} />
            <SelectField label="Married" name="ever_married" value={form.ever_married} onChange={updateField} />
            <SelectField label="Work type" name="work_type" value={form.work_type} onChange={updateField} />
            <SelectField label="Residence" name="Residence_type" value={form.Residence_type} onChange={updateField} />
            <SelectField label="Smoking" name="smoking_status" value={form.smoking_status} onChange={updateField} />
            <NumberField label="Average glucose" name="avg_glucose_level" value={form.avg_glucose_level} min="40" max="350" step="0.01" onChange={updateField} />
            <NumberField label="BMI" name="bmi" value={form.bmi} min="5" max="120" step="0.1" onChange={updateField} />
          </div>

          <div className="toggles">
            <Toggle label="Hypertension" name="hypertension" value={form.hypertension} onChange={updateField} />
            <Toggle label="Heart disease" name="heart_disease" value={form.heart_disease} onChange={updateField} />
          </div>

          <div className="actions">
            <button className="primary" type="button" onClick={predict} disabled={loading}>
              {loading ? <Loader2 className="spin" size={18} /> : <Activity size={18} />}
              <span>Predict risk</span>
            </button>
            <button className="secondary" type="button" onClick={downloadPatientReport}>
              <FileText size={18} />
              <span>Patient PDF</span>
            </button>
          </div>
        </form>

        <aside className="resultPanel">
          <div className="panelHeader">
            <ShieldAlert size={22} />
            <div>
              <h2>Risk Result</h2>
              <p>Decision support output for review.</p>
            </div>
          </div>

          {!result && !error && (
            <div className="emptyState">
              Enter patient attributes and run a prediction.
            </div>
          )}

          {error && <div className="error">{error}</div>}

          {result && (
            <>
              <div className={`riskBadge ${result.risk_level}`}>
                {result.risk_level}
              </div>
              <div className="gauge" style={gaugeStyle}>
                <div className="gaugeFill" />
              </div>
              <div className="scoreLine">
                <strong>{Math.round(result.stroke_probability * 1000) / 10}%</strong>
                <span>threshold {Math.round(result.threshold * 1000) / 10}%</span>
              </div>
              <div className="signalList">
                {result.top_model_signals.map((signal) => (
                  <div className="signal" key={signal.feature}>
                    <span>{signal.feature}</span>
                    <strong>{String(signal.value)}</strong>
                  </div>
                ))}
              </div>
              <p className="disclaimer">{result.disclaimer}</p>
            </>
          )}
        </aside>
      </section>
    </main>
  );
}
