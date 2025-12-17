# 📉 Customer Churn Prediction using Machine Learning

## 📌 Project Overview

Customer churn is a major concern for subscription-based businesses. This project aims to **predict whether a customer is likely to churn** using machine learning, enabling companies to take proactive retention measures.

The project uses a **Random Forest Classifier** trained on the **Telco Customer Churn dataset** and is deployed as an **interactive Streamlit web application**.

---

## 🚀 Live Application
🔗 https://prashantgupta77-customer-churn-prediction-main-bbgyxi.streamlit.app/


---

## 🧠 Problem Statement

Predict whether a customer will **churn (Yes/No)** based on demographic information, service usage, and billing details.

This is a **binary classification problem**.

---

## 📊 Dataset

* **Source:** IBM Telco Customer Churn Dataset
* **File:** `WA_Fn-UseC-Telco-Customer-Churn.csv`
* **Target Variable:** `Churn`

### Key Features:

* Demographics: Gender, SeniorCitizen, Partner, Dependents
* Services: InternetService, OnlineSecurity, StreamingTV, TechSupport, etc.
* Account Info: Contract, PaymentMethod, MonthlyCharges, TotalCharges, Tenure

---

## 🏗️ Project Architecture

```
Customer_Churn_Prediction/
│── main.py                     # Streamlit app
│── best_rf_model.pkl           # Trained Random Forest model
│── features.pkl                # Training feature columns
│── requirements.txt            # Dependencies
│── Churn_Prediction.ipynb      # Model training & analysis
│── README.md
```

---

## ⚙️ Machine Learning Approach

* **Algorithm:** Random Forest Classifier
* **Handling Class Imbalance:** `class_weight='balanced'`
* **Feature Engineering:** One-Hot Encoding
* **Evaluation Metrics:**

  * Accuracy
  * Recall (Focus metric)
  * Precision
  * F1-score

### Why Random Forest?

* Handles non-linearity well
* Robust to overfitting
* Performs well on mixed data types

---

## 📈 Model Performance (Approx.)

| Metric    | Score   |
| --------- | ------- |
| Accuracy  | ~0.75   |
| Recall    | ~0.71 ⭐ |
| Precision | ~0.53   |
| F1 Score  | ~0.60   |

> **Recall is prioritized** to identify as many churn-prone customers as possible.

---

## 🖥️ Streamlit Web App

### Features:

* Interactive input form
* Real-time churn prediction
* Churn probability display
* Clean & user-friendly UI

### Run Locally:

```bash
streamlit run main.py
```

---

## 📦 Installation

```bash
pip install -r requirements.txt
```

---

## 🧪 How Prediction Works

1. User enters customer details
2. Input is one-hot encoded using `pd.get_dummies`
3. Features aligned with training columns (`features.pkl`)
4. Model predicts churn probability

---

## 🧠 Key Learnings

* Importance of preprocessing consistency
* Handling categorical data for deployment
* Avoiding feature mismatch issues
* Model evaluation beyond accuracy

---

## 🎤 Interview-Ready Highlights

* Built an end-to-end ML pipeline
* Tuned Random Forest hyperparameters
* Focused on recall for business impact
* Deployed using Streamlit + GitHub

---

## 🔮 Future Improvements

* Integrate a full sklearn preprocessing pipeline for cleaner deployment
* Add SHAP-based explainability
* Improve UI with probability gauges
* Deploy using Docker

---

## 👤 Author

**Prashant Gupta**
MCA | Machine Learning Enthusiast

🔗 GitHub: [https://github.com/PrashantGupta77](https://github.com/PrashantGupta77)

---

⭐ *If you like this project, give it a star!*
