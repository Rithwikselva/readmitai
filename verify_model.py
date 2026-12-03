
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent

# Load the exact application model and preprocessor
model = joblib.load(
    BASE_DIR / "models" / "xgboost_simplified_final.pkl"
)

preprocessor = joblib.load(
    BASE_DIR / "models" / "preprocessor_simplified_final.pkl"
)

# Load dataset
df = pd.read_csv(
    BASE_DIR / "data" / "diabetic_data.csv"
)

df = df.replace("?", pd.NA)

# Target encoding
df["readmitted"] = df["readmitted"].map({
    "<30": 1,
    "NO": 0,
    ">30": 0
})

# Feature engineering
df["total_previous_visits"] = (
    df["number_outpatient"]
    + df["number_emergency"]
    + df["number_inpatient"]
)

df["previous_acute_visits"] = (
    df["number_emergency"]
    + df["number_inpatient"]
)

features = [
    "race", "gender", "age",
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
    "diag_1", "diag_2", "diag_3",
    "insulin", "change", "diabetesMed",
    "total_previous_visits",
    "previous_acute_visits"
]

X = df[features]
y = df["readmitted"]

# Recreate the original patient-level split
patients = df["patient_nbr"].unique()

train_patients, temp_patients = train_test_split(
    patients,
    test_size=0.30,
    random_state=42
)

test_patients, val_patients = train_test_split(
    temp_patients,
    test_size=0.50,
    random_state=42
)

test_mask = df["patient_nbr"].isin(test_patients)
val_mask = df["patient_nbr"].isin(val_patients)

X_test = X[test_mask]
y_test = y[test_mask]

X_val = X[val_mask]
y_val = y[val_mask]

# Transform using the application's actual preprocessor
X_test_processed = preprocessor.transform(X_test)
X_val_processed = preprocessor.transform(X_val)


def evaluate(name, X_data, y_data, threshold):

    probabilities = model.predict_proba(X_data)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    print(f"\n{name} | Threshold: {threshold}")

    print("Accuracy :", round(
        accuracy_score(y_data, predictions), 4
    ))

    print("Precision:", round(
        precision_score(y_data, predictions, zero_division=0), 4
    ))

    print("Recall   :", round(
        recall_score(y_data, predictions, zero_division=0), 4
    ))

    print("F1-score :", round(
        f1_score(y_data, predictions, zero_division=0), 4
    ))

    print("ROC-AUC  :", round(
        roc_auc_score(y_data, probabilities), 4
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_data, predictions))


print("Test encounters:", len(X_test))
print("Validation encounters:", len(X_val))

print("\nMODEL PARAMETERS")
print("Estimators:", model.n_estimators)
print("Max depth:", model.max_depth)
print("Scale positive weight:", model.scale_pos_weight)

for threshold in [0.50, 0.60]:

    evaluate(
        "TEST RESULTS",
        X_test_processed,
        y_test,
        threshold
    )

    evaluate(
        "VALIDATION RESULTS",
        X_val_processed,
        y_val,
        threshold
    )
