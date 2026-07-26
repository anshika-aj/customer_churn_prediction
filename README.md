# Customer Churn Prediction

An end-to-end Machine Learning project that predicts customer churn for a subscription-based business using advanced data preprocessing, feature engineering, class imbalance handling, hyperparameter tuning, and threshold optimization.

Built with **Python, Scikit-learn, XGBoost, Streamlit, and SHAP-ready architecture**.

---

## 🚀 Live Demo

> *(Coming Soon - Streamlit Cloud)*

---

## 📸 Application Preview

### Dashboard

> *()*

```
images/dashboard.png
```

### Prediction Result

> *(Add prediction result screenshot here)*

```
images/prediction.png
```

---

# 📌 Project Overview

Customer churn is one of the biggest challenges faced by subscription-based businesses. Retaining an existing customer is significantly cheaper than acquiring a new one, making churn prediction an important business problem.

This project builds an end-to-end machine learning pipeline capable of identifying customers who are likely to churn based on demographics, customer engagement, billing history, customer support interactions, and satisfaction metrics.

The project focuses on creating a realistic production-style workflow rather than simply maximizing accuracy.

---

# ✨ Features

- End-to-end Machine Learning pipeline
- Extensive Exploratory Data Analysis (EDA)
- Feature Engineering
- Missing value handling
- Class imbalance handling using SMOTE
- Hyperparameter tuning using RandomizedSearchCV
- Threshold optimization using Precision-Recall Curve
- Interactive Streamlit Dashboard
- Probability-based churn prediction
- Business-focused retention recommendations

---

# 📂 Dataset

**Dataset Size**

- 10,000 Customers
- 30+ Customer Features
- Binary Classification Problem

The dataset contains information such as:

- Customer Demographics
- Subscription Details
- Product Usage
- Billing Information
- Support History
- Customer Satisfaction
- Marketing Engagement
- Churn Status

---

# 🛠️ Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Imbalanced-Learn (SMOTE)
- Streamlit
- Joblib
- Matplotlib
- Seaborn

---

# ⚙️ Machine Learning Pipeline

```
Raw Dataset
      │
      ▼
Data Cleaning
      │
      ▼
Exploratory Data Analysis
      │
      ▼
Feature Engineering
      │
      ▼
Preprocessing
      │
      ▼
SMOTE
      │
      ▼
Model Training
      │
      ▼
Hyperparameter Tuning
      │
      ▼
Threshold Optimization
      │
      ▼
Evaluation
      │
      ▼
Streamlit Deployment
```

---

# 📈 Model Development

The project compares multiple classification algorithms before selecting the final model.

Models evaluated include:

- Logistic Regression
- Random Forest
- XGBoost

The workflow includes:

- Cross Validation
- Hyperparameter Optimization
- ROC-AUC Evaluation
- Precision & Recall Analysis
- Threshold Optimization

---

# 📊 Model Performance

| Metric | Score |
|---------|------:|
| ROC-AUC | **0.796** |
| Recall (Optimized Threshold) | **0.84** |
| Precision | **0.25** |
| F1 Score | **0.38** |

> Instead of relying on the default 0.5 classification threshold, the model uses an optimized decision threshold obtained from the Precision-Recall curve to better identify potential churners in this imbalanced dataset.

---

# 📁 Project Structure

```
customer-churn-prediction/

│── app.py
│── requirements.txt
│── README.md
│── LICENSE
│── customer_churn_business_dataset.csv
│── customer_churn_feature_engineered.csv
│
├── models
│   ├── customer_churn_model.joblib
│   └── best_threshold.joblib
│
├── notebooks
│   ├── 01-EDA.ipynb
│   └── 02-model.ipynb
│
└── images
    ├── dashboard.png
    └── prediction.png
```

---

# 🚀 Installation

Clone the repository

```bash
git clone https://github.com/<your-github-username>/customer-churn-prediction.git
```

Move into the project directory

```bash
cd customer-churn-prediction
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run app.py
```

---

# 🎯 Future Improvements

- Feature Importance Visualization
- Streamlit Cloud Deployment
- Customer Risk Dashboard
- Batch Prediction Support
- Downloadable Prediction Reports

---

# 👩‍💻 Author

**Anshika Jain**

Computer Science Engineering (AI & ML)

---
