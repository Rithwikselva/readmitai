# ReadmitAI – 30-Day Patient Readmission Risk Prediction

ReadmitAI is a machine learning project designed to predict the likelihood of a patient being readmitted to the hospital within 30 days after discharge.

The project uses patient and hospitalization-related features to estimate readmission risk and presents predictions through an interactive Streamlit application.

## Model

The final prediction model is **XGBoost**, trained using 22 patient and hospitalization-related features.

The project also explores several machine learning algorithms:

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- XGBoost


## Model Performance

The final patient-level XGBoost model achieved the following evaluation results:

| Metric    | Score  |
|:----------|-------:|
| Accuracy  | 65.35% |
| Precision | 17.12% |
| Recall    | 60.31% |
| F1-Score  | 26.66% |
| ROC-AUC   | 0.6814 |

> **Note:** These results represent experimental model evaluation and do not establish clinical validity. Predictions should not be used as a substitute for professional medical judgment.


## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Joblib
- Streamlit
- Matplotlib


## Project Structure

```text
readmitai/
├── data/
│   └── README.md
├── experiments/
│   ├── feature_importance.py
│   └── feature_importance.png
├── models/
│   ├── preprocessor_simplified_final.pkl
│   └── xgboost_simplified_final.pkl
├── screenshots/
│   ├── dashboard.png
│   └── prediction.png
├── src/
│   ├── predict.py
│   └── train_balanced.py
├── app.py
├── verify_model.py
├── requirements.txt
├── .gitignore
└── README.md
```


## Installation and Setup

### 1. Clone the repository
git clone YOUR_REPOSITORY_URL

### 2. Navigate to the project directory
cd readmitai

### 3. Install dependencies
pip install -r requirements.txt

### 4. Run the application
streamlit run app.py

## Dataset
The dataset