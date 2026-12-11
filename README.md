# AI-Powered Bank Customer Churn Intelligence Platform

An end-to-end data analytics and machine learning project that analyzes bank customer behaviour, identifies churn patterns, predicts customer churn probability, and provides actionable retention insights.

## Project Overview

Customer churn is a major challenge for banks because losing existing customers can affect revenue and long-term business growth.

This project uses Python, SQL, Machine Learning, Power BI, FastAPI, and React to build a customer churn intelligence platform.

The platform helps analyze historical customer data, identify high-risk customer segments, and predict whether a customer is likely to leave the bank.

## Project Objectives

- Analyze customer behaviour and identify churn patterns.
- Perform data cleaning and exploratory data analysis.
- Use SQL to extract meaningful business insights.
- Build interactive Power BI dashboards.
- Train machine learning models to predict customer churn.
- Develop an API to serve machine learning predictions.
- Build a web application for customer risk assessment.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Data analysis and machine learning |
| Pandas & NumPy | Data processing |
| Matplotlib & Seaborn | Data visualization |
| Scikit-learn | Machine learning |
| MySQL | Database management and SQL analysis |
| Power BI | Interactive dashboards |
| FastAPI | Machine learning prediction API |
| React | Frontend web application |
| Joblib | Saving and loading the trained model |

## Dataset

The project uses a bank customer churn dataset containing 10,000 customer records and 13 columns.

Important features include:

- Customer ID
- Credit Score
- Geography
- Gender
- Age
- Tenure
- Account Balance
- Number of Products
- Credit Card Status
- Active Member Status
- Estimated Salary
- Customer Exit Status

### Dataset Summary

| Metric | Value |
|---|---:|
| Total Customers | 10,000 |
| Retained Customers | 7,963 |
| Churned Customers | 2,037 |
| Overall Churn Rate | 20.37% |

## Exploratory Data Analysis & Business Insights

The analysis identified several important customer churn patterns:

- Germany recorded a churn rate of 32.44%.
- Middle-aged customers recorded a churn rate of 51.12%.
- Customers with three products recorded a churn rate of 82.71%.
- Inactive members recorded a churn rate of 26.85%.
- Customers with four products had a 100% churn rate, but this group contained only 60 customers.

These findings can help banks identify customer segments that may need additional attention. Small segment sizes should be considered when interpreting churn rates.

## Machine Learning Model

Two classification algorithms were trained and evaluated:

1. Logistic Regression
2. Random Forest Classifier

Random Forest was selected based on its cross-validation ROC-AUC performance.

### Model Comparison

| Model | Cross-Validation ROC-AUC |
|---|---:|
| Logistic Regression | 0.7664 |
| Random Forest | 0.8556 |

### Random Forest Test Results

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 84.05% |
| Precision | 61.22% |
| Recall | 58.97% |
| F1 Score | 60.08% |
| ROC-AUC | 84.85% |

The trained Random Forest pipeline is saved using Joblib and used by the prediction API.

## Power BI Dashboard

The Power BI report contains two pages:

**1. Bank Customer Churn Analysis**
- Total customers
- Churned customers
- Churn rate
- Retained customers
- Geography, gender and age analysis
- Activity and product analysis
- Interactive slicers

**2. Customer Risk Insights**
- Churn rates across customer segments
- High-risk customer groups
- Key business insights
- Segment-level churn comparisons

## Web Application

The React application allows users to enter customer information and receive a machine learning prediction.

The application displays:

- Churn probability
- Customer risk level (Low, Medium or High)
- Churn prediction
- Suggested next action

The frontend communicates with a FastAPI backend, which loads the trained Random Forest model and returns prediction results.

## Project Structure

```text
Bank_Customer_Churn_Project/
│
├── data/
│   ├── Bank_Churn.csv
│   ├── Bank_Churn_Data_Dictionary.csv
│   └── Bank_Churn_Messy.xlsx
│
├── python/
│   ├── 01_dataset_inspection.py
│   └── 02_complete_analysis_ml.py
│
├── sql/
│
├── powerbi/
│   └── Bank_Customer_Churn_Analysis_Recovered.pbix
│
├── backend/
│   └── main.py
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   └── App.css
│   └── package.json
│
├── outputs/
│   ├── charts/
│   ├── reports/
│   └── models/
│       └── best_churn_model.joblib
│
└── README.md
```

## How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/nitikathakur892-maker/Bank-Customer-Churn-Intelligence-Platform.git

cd Bank-Customer-Churn-Intelligence-Platform
```

### 2. Install Python Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib fastapi uvicorn
```

### 3. Run the Backend

From the project root directory:

```bash
python -m uvicorn backend.main:app --reload
```

Backend URL:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

### 4. Run the Frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the local URL displayed by Vite in your browser.

### 5. Explore the Power BI Dashboard

Open the `.pbix` file inside the `powerbi` folder using Power BI Desktop.

## Project Screenshots

### 1. Power BI – Bank Customer Churn Analysis

![Bank Customer Churn Analysis](screenshots/powerbi_churn_analysis.png)

### 2. Power BI – Customer Risk Insights

![Customer Risk Insights](screenshots/powerbi_risk_insights.png)

### 3. React – Customer Prediction Form

![Customer Prediction Form](screenshots/react_customer_form.png)

### 4. React – High Risk Prediction

![High Risk Prediction](screenshots/react_high_risk_prediction.png)

## Future Improvements

- Add an AI-powered natural language interface for business questions.
- Integrate customer retention recommendations.
- Add automated model monitoring.
- Improve churn prediction through model experimentation.
- Deploy the application to a cloud platform.

## Conclusion

This project demonstrates an end-to-end data analytics and machine learning workflow, from raw customer data and business analysis to predictive modelling and an interactive web application.

It showcases practical skills in data analytics, SQL, machine learning, dashboard development, API integration, and frontend development.
