# AI-Assisted Customer Churn Analysis & Prediction System

## Overview

This project implements an end-to-end Artificial Intelligence pipeline for customer churn prediction using structured business data. The system demonstrates the complete lifecycle of an applied AI solution, including data ingestion, validation, exploratory data analysis (EDA), feature engineering, model training, evaluation, and model persistence.

The objective is to simulate a real-world AI workflow where machine learning models are used to identify customers at risk of churn and support data-driven decision making.

---

## Problem Statement

Customer churn is a critical business problem across telecom, SaaS, and subscription-based industries. Early identification of customers likely to leave enables organizations to take proactive retention measures.

This project builds a predictive system that:

* Analyzes customer behavior patterns
* Predicts churn probability using machine learning
* Provides a modular and reusable AI pipeline structure

---

## Project Architecture

```
Raw Data
   ↓
Data Ingestion
   ↓
Data Validation
   ↓
Exploratory Data Analysis (EDA)
   ↓
Feature Engineering
   ↓
Model Training
   ↓
Model Evaluation
   ↓
Model Persistence
```

---

## Features

* Modular AI pipeline design
* Data validation and preprocessing
* Exploratory data analysis with visualization
* Feature engineering and categorical encoding
* Logistic Regression baseline model
* Performance evaluation using classification metrics
* Model saving for reuse in production workflows

---

## Tech Stack

**Programming Language**

* Python

**Libraries**

* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn
* Joblib

**Tools**

* VS Code
* Git & GitHub

---

## Dataset

The project uses the Telco Customer Churn dataset containing customer demographics, service usage information, and churn labels.

Key features include:

* Tenure
* Monthly Charges
* Contract Type
* Internet Services
* Payment Method
* Customer Support Services

---

## Model Performance

Baseline Logistic Regression model achieved:

* Accuracy: ~80%
* Strong performance in predicting non-churn customers
* Moderate recall for churn class due to dataset imbalance

This reflects a realistic business scenario where further improvements can be achieved through feature scaling, class balancing, or advanced models.

---

## Project Structure

```
ai-churn-analysis-system/
│
├── data/
│   └── raw/
│
├── models/
│
├── src/
│   ├── ingestion/
│   ├── validation/
│   ├── eda/
│   ├── features/
│   ├── training/
│   └── evaluation/
│
├── main.py
├── requirements.txt
└── README.md
```

---

## How to Run

### 1. Create Environment

```
python -m venv venv
```

### 2. Activate Environment

```
venv\Scripts\activate
```

### 3. Install Dependencies

```
pip install -r requirements.txt
```

### 4. Run Pipeline

```
python main.py
```

---

## Future Improvements

* Feature scaling and hyperparameter tuning
* Handling class imbalance (SMOTE / class weighting)
* Model comparison (Random Forest, XGBoost)
* Deployment as API using FastAPI
* GenAI-based explanation layer for prediction interpretation

---

## Author

**Sanket Ingale**
Artificial Intelligence & Data Science Graduate
GitHub: [https://github.com/Ingale-Sanket](https://github.com/Ingale-Sanket)
