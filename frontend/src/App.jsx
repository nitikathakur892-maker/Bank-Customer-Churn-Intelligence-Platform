
import { useState } from "react";
import "./App.css";

function App() {
  const [form, setForm] = useState({
    CreditScore: 650,
    Geography: "Germany",
    Gender: "Female",
    Age: 40,
    Tenure: 3,
    Balance: 100000,
    NumOfProducts: 1,
    HasCrCard: 1,
    IsActiveMember: 0,
    EstimatedSalary: 100000,
  });

  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleChange = (e) => {
    const { name, value } = e.target;

    setForm({
    ...form,
    [name]: value,
  });
};

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setResult(null);
    setError("");

    try {
      const response = await fetch("http://127.0.0.1:8000/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
  ...form,
  CreditScore: Number(form.CreditScore),
  Age: Number(form.Age),
  Tenure: Number(form.Tenure),
  Balance: Number(form.Balance),
  NumOfProducts: Number(form.NumOfProducts),
  HasCrCard: Number(form.HasCrCard),
  IsActiveMember: Number(form.IsActiveMember),
  EstimatedSalary: Number(form.EstimatedSalary),
}),
      });

      if (!response.ok) {
        throw new Error("Prediction request failed.");
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError("Unable to connect to the prediction server. Please check that FastAPI is running.");
    } finally {
      setLoading(false);
    }
  };

const fields = [
  ["CreditScore", "Credit Score", 350, 850],
  ["Age", "Customer Age", 18, 100],
  ["Tenure", "Tenure (Years)", 0, 10],
  ["Balance", "Account Balance", 0, undefined],
  ["NumOfProducts", "Number of Products", 1, 4],
  ["EstimatedSalary", "Estimated Salary", 0, undefined],
];

  return (
    <div className="app">
      <header className="header">
        <div>
          <h1>CUSTOMER RISK INSIGHTS</h1>
          <p>AI-Powered Bank Customer Churn Intelligence Platform</p>
        </div>
        <span className="status">● AI MODEL READY</span>
      </header>

      <main className="main">
        <section className="intro">
          <p className="eyebrow">PREDICTIVE ANALYTICS</p>
          <h2>Customer Churn Prediction</h2>
          <p>Enter customer information to estimate churn probability and identify customer risk.</p>
        </section>

        <div className="content">
          <form className="form-card" onSubmit={handleSubmit}>
            <h3>Customer Information</h3>
            <p className="muted">Enter the customer's details below.</p>

            <div className="form-grid">
              {fields.map(([name, label,min,max]) => (
                <label key={name}>
                  {label}
  <input
  type="number"
  step="any"
  name={name}
  value={form[name]}
  onChange={handleChange}
  min={min}
  max={max}
  required
/>
                </label>
              ))}

              <label>
                Geography
                <select name="Geography" value={form.Geography} onChange={handleChange}>
                  <option>France</option>
                  <option>Germany</option>
                  <option>Spain</option>
                </select>
              </label>

              <label>
                Gender
                <select name="Gender" value={form.Gender} onChange={handleChange}>
                  <option>Female</option>
                  <option>Male</option>
                </select>
              </label>

              <label>
                Credit Card
                <select name="HasCrCard" value={form.HasCrCard} onChange={handleChange}>
                  <option value={1}>Yes</option>
                  <option value={0}>No</option>
                </select>
              </label>

              <label>
                Active Member
                <select name="IsActiveMember" value={form.IsActiveMember} onChange={handleChange}>
                  <option value={1}>Yes</option>
                  <option value={0}>No</option>
                </select>
              </label>
            </div>

            <button className="predict-btn" type="submit" disabled={loading}>
              {loading ? "Analyzing Customer..." : "Predict Customer Churn →"}
            </button>
          </form>

          <section className="result-card">
            <h3>Prediction Results</h3>

            {!result && !error && (
              <div className="empty-result">
                <div className="result-icon">✦</div>
                <h4>Ready for Analysis</h4>
                <p>Submit customer information to view the AI prediction.</p>
              </div>
            )}

            {error && <p className="error">{error}</p>}

            {result && (
              <div className="prediction">
                <p className="muted">CHURN PROBABILITY</p>
                <h2>{result.churn_probability}%</h2>
                <div className="progress">
                  <div style={{ width: `${result.churn_probability}%` }} />
                </div>

                <p className="muted">CUSTOMER RISK LEVEL</p>
                <span className={`risk ${result.risk_level.toLowerCase()}`}>
                  {result.risk_level} Risk
                </span>

                <h4>{result.message}</h4>

                <div className="recommendation">
                  <strong>Suggested next action</strong>
                  <p>
                    {result.risk_level === "High"
                      ? "Prioritize this customer for a retention call and investigate their service needs."
                      : result.risk_level === "Medium"
                      ? "Monitor customer activity and consider a personalized engagement offer."
                      : "Maintain regular engagement and continue monitoring customer satisfaction."}
                  </p>
                </div>
              </div>
            )}
          </section>
        </div>
      </main>

      <footer>Bank Customer Churn Intelligence Platform | Machine Learning Powered</footer>
    </div>
  );
}

export default App;
