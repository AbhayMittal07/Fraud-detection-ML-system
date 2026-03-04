# 🚀 Fraud Detection ML System with Real-Time API & Monitoring

## 📌 Overview

This project is a production-style End-to-End Machine Learning system for detecting fraudulent credit card transactions.

It includes:

- Data ingestion & preprocessing pipeline
- Handling class imbalance
- Model training & evaluation
- ROC-AUC performance tracking
- FastAPI deployment for real-time predictions
- Prediction logging
- Drift detection module
- Retraining pipeline

This project simulates how fraud detection systems operate in real-world financial institutions.

---

## 🧠 Problem Statement

Credit card fraud leads to massive financial losses globally.

The goal of this project is to build a real-time fraud detection system that:

- Detects fraudulent transactions
- Minimizes false positives
- Maintains performance over time
- Supports monitoring and retraining

---

## 📊 Dataset

Dataset: Credit Card Fraud Detection (Kaggle)

- Total Transactions: 284,807
- Features: 31
- Highly Imbalanced (~0.17% fraud)
- Target Column: Class (0 = Normal, 1 = Fraud)

---

## 🏗 Project Architecture

Transaction Data
        ↓
Data Preprocessing
        ↓
Random Forest Model
        ↓
Evaluation (ROC-AUC, Precision, Recall)
        ↓
Model Saved (model.pkl)
        ↓
FastAPI Deployment
        ↓
Real-Time Prediction
        ↓
Logging & Drift Detection

---

## ⚙️ Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- FastAPI
- Uvicorn
- Joblib
- SciPy

---

## 📂 Project Structure

fraud-ml-system/
│
├── data/
│   └── creditcard.csv
│
├── models/
│   └── model.pkl
│
├── logs/
│
├── src/
│   ├── data_ingestion.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── drift_detection.py
│   └── retrain.py
│
├── api/
│   └── app.py
│
├── main.py
├── requirements.txt
└── README.md

---

## 🚀 Installation

1️⃣ Clone Repository

git clone <your-repo-link>
cd fraud-ml-system

2️⃣ Create Virtual Environment (Recommended)

Windows:
python -m venv venv
venv\Scripts\activate

Mac/Linux:
python3 -m venv venv
source venv/bin/activate

3️⃣ Install Dependencies

pip install -r requirements.txt

---

## 🧪 Run Training Pipeline

python main.py

This will:

- Load dataset
- Preprocess data
- Train Random Forest model
- Evaluate model
- Save trained model in /models

---

## 📈 Model Performance

Example Results:

- ROC-AUC: ~0.95
- High precision and recall
- Class imbalance handled using class_weight="balanced"

---

## 🌐 Run API Server

python -m uvicorn api.app:app --reload

Open in browser:

http://127.0.0.1:8000/docs

Use Swagger UI to test predictions.

---

## 🔍 API Endpoint

POST /predict

Input Example:

[
  0.0, -1.359807134, -0.072781173, 2.536346738, 1.378155224,
  -0.33832077, 0.462387778, 0.239598554, 0.098697901,
  0.36378697, 0.090794172, -0.551599533, -0.617800856,
  -0.991389847, -0.311169354, 1.468176972, -0.470400525,
  0.207971242, 0.02579058, 0.40399296, 0.251412098,
  -0.018306778, 0.277837576, -0.11047391, 0.066928075,
  0.128539358, -0.189114844, 0.133558377, -0.021053053,
  149.62
]

Output Example:

{
  "prediction": 0,
  "confidence": 0.87
}

---

## 💼 Real-World Applications

This system simulates:

- Bank fraud detection systems
- Online payment risk scoring
- Suspicious transaction monitoring
- Automated financial risk control

Business Impact:

- Blocks high-risk transactions
- Triggers alerts
- Reduces financial losses
- Improves trust in digital payments

---

## 🔄 Drift Detection

Includes statistical drift detection using KS-Test.

If feature distribution changes:

- Drift is flagged
- Retraining pipeline can be triggered

This ensures long-term model reliability.

---

## 🏆 Key Highlights

- Production-style ML architecture
- Modular code design
- Real-time API deployment
- Business-focused fraud detection system
- Monitoring and retraining capability

---

## 📌 Future Improvements

- Add Streamlit dashboard
- Add SHAP explainability
- Dockerize application
- Deploy on AWS
- Add MLflow experiment tracking
- Implement CI/CD pipeline

---

## 👤 Author

Abhay Mittal
B.Tech Computer Science  
Aspiring Data Scientist / ML Engineer
