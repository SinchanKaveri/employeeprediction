# 😊 PulseHR — Employee Satisfaction Prediction

PulseHR is a machine learning pipeline that predicts employee satisfaction and attrition risk from HR data, helping organizations flag disengaged employees before they leave — achieving **89% classification accuracy**.

## 🔍 Problem
Employee dissatisfaction often goes unnoticed until resignation. HR teams need a data-driven early-warning system to identify at-risk employees and intervene proactively.

## ⚙️ How It Works
- Cleans and preprocesses HR datasets (demographics, tenure, salary, workload, performance ratings)
- Engineers features like **work-life balance score**, **promotion gap**, and **overtime frequency**
- Trains and compares three classification models:
  - **Logistic Regression** (baseline)
  - **Random Forest**
  - **XGBoost**
- Uses **SHAP values** to explain which factors most influence satisfaction predictions
- Outputs a **satisfaction risk score** per employee for HR dashboards

## 🧰 Tech Stack
- **Language:** Python
- **ML Libraries:** Scikit-learn, XGBoost, SHAP
- **Data Handling:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn

## 📊 Results
| Model | Accuracy |
|---|---|
| Logistic Regression | Baseline |
| Random Forest | Improved |
| **XGBoost** | **89% (best performer)** |

- Top predictive features: **overtime frequency, years since last promotion, work-life balance score**

## 🚀 Getting Started
```bash
git clone https://github.com/SinchanKaveri/pulsehr.git
cd pulsehr
pip install -r requirements.txt
python train.py --model xgboost
```

## 📁 Project Structure
```
pulsehr/
├── data/
│   └── hr_dataset.csv
├── preprocessing/
│   └── feature_engineering.py
├── models/
│   ├── logistic_regression.py
│   ├── random_forest.py
│   └── xgboost_model.py
├── explainability/
│   └── shap_analysis.py
└── train.py
```

## 🔮 Future Improvements
- Deploy as a live HR dashboard with real-time risk scoring
- Add time-series tracking of satisfaction trends per employee
- Extend to multi-class prediction (satisfied / neutral / at-risk / critical)

## 👤 Author
**Kaveri K K** — [LinkedIn](https://linkedin.com/in/kaverikk30) · [GitHub](https://github.com/SinchanKaveri)
