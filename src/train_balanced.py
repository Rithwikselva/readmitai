import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "diabetic_data.csv"

MODEL_PATH = BASE_DIR / "models" / "xgboost_balanced.pkl"

PREPROCESSOR_PATH = (
    BASE_DIR / "models" / "preprocessor_balanced.pkl"
)


# ----------------------------------------
# LOAD DATA
# ----------------------------------------

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

df = df.replace("?", pd.NA)


# ----------------------------------------
# CREATE TARGET
# ----------------------------------------

df["readmitted"] = df["readmitted"].map({
    "<30": 1,
    "NO": 0,
    ">30": 0
})


# ----------------------------------------
# FEATURE ENGINEERING
# ----------------------------------------

df["total_previous_visits"] = (
    df["number_outpatient"]
    + df["number_emergency"]
    + df["number_inpatient"]
)

df["previous_acute_visits"] = (
    df["number_emergency"]
    + df["number_inpatient"]
)


# ----------------------------------------
# SELECT FEATURES
# ----------------------------------------

features = [
    "race",
    "gender",
    "age",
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
    "diag_1",
    "diag_2",
    "diag_3",
    "insulin",
    "change",
    "diabetesMed",
    "total_previous_visits",
    "previous_acute_visits"
]

X = df[features].copy()
y = df["readmitted"].copy()


# ----------------------------------------
# PATIENT-LEVEL SPLIT
# ----------------------------------------

print("\nCreating patient-level split...")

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

train_mask = df["patient_nbr"].isin(train_patients)
test_mask = df["patient_nbr"].isin(test_patients)
val_mask = df["patient_nbr"].isin(val_patients)


X_train = X[train_mask].copy()
X_test = X[test_mask].copy()
X_val = X[val_mask].copy()

y_train = y[train_mask].copy()
y_test = y[test_mask].copy()
y_val = y[val_mask].copy()


# ----------------------------------------
# DATASET INFORMATION
# ----------------------------------------

print("\nDataset Sizes:")
print("Training:", len(X_train))
print("Testing:", len(X_test))
print("Validation:", len(X_val))

print("\nTraining Distribution BEFORE Balancing:")
print(y_train.value_counts())

print("\nTraining Readmission Rate:")
print(round(y_train.mean(), 4))


# ----------------------------------------
# BALANCE TRAINING DATA
# ----------------------------------------

print("\nBalancing Training Dataset...")

train_data = X_train.copy()

train_data["target"] = y_train.values


readmitted_data = train_data[
    train_data["target"] == 1
]

not_readmitted_data = train_data[
    train_data["target"] == 0
]


print("\nBefore Balancing:")
print("Readmitted:", len(readmitted_data))
print("Not Readmitted:", len(not_readmitted_data))


# Randomly select equal number of non-readmitted encounters

not_readmitted_sample = not_readmitted_data.sample(
    n=len(readmitted_data),
    random_state=42
)


# Combine the two classes

balanced_train = pd.concat([
    readmitted_data,
    not_readmitted_sample
])


# Shuffle the balanced dataset

balanced_train = balanced_train.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


X_train_balanced = balanced_train.drop(
    columns=["target"]
)

y_train_balanced = balanced_train["target"]


print("\nAfter Balancing:")
print(y_train_balanced.value_counts())

print("\nBalanced Training Size:")
print(len(X_train_balanced))

print(
    "\nBalanced Readmission Rate:",
    round(y_train_balanced.mean(), 4)
)


# ----------------------------------------
# IDENTIFY FEATURE TYPES
# ----------------------------------------

categorical = X_train_balanced.select_dtypes(
    include=["object", "string"]
).columns

numerical = X_train_balanced.select_dtypes(
    exclude=["object", "string"]
).columns


# ----------------------------------------
# PREPROCESSING
# ----------------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    (
        "encoder",
        OneHotEncoder(
            handle_unknown="ignore"
        )
    )
])

preprocessor = ColumnTransformer([
    (
        "num",
        numeric_pipeline,
        numerical
    ),
    (
        "cat",
        categorical_pipeline,
        categorical
    )
])


# ----------------------------------------
# PREPROCESS DATA
# ----------------------------------------

print("\nPreprocessing data...")

X_train_processed = preprocessor.fit_transform(
    X_train_balanced
)

X_test_processed = preprocessor.transform(
    X_test
)

X_val_processed = preprocessor.transform(
    X_val
)


# ----------------------------------------
# TRAIN MODEL
# ----------------------------------------

print("\nTraining Balanced XGBoost...")


model = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)


model.fit(
    X_train_processed,
    y_train_balanced
)


# ----------------------------------------
# EVALUATION FUNCTION
# ----------------------------------------

def evaluate_model(name, X_data, y_data):

    probabilities = model.predict_proba(
        X_data
    )[:, 1]

    predictions = (
        probabilities >= 0.50
    ).astype(int)

    accuracy = accuracy_score(
        y_data,
        predictions
    )

    precision = precision_score(
        y_data,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_data,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_data,
        predictions,
        zero_division=0
    )

    auc = roc_auc_score(
        y_data,
        probabilities
    )


    print(f"\n{name} Results")
    print("-" * 30)

    print(
        "Accuracy :",
        round(accuracy, 4)
    )

    print(
        "Precision:",
        round(precision, 4)
    )

    print(
        "Recall   :",
        round(recall, 4)
    )

    print(
        "F1-Score :",
        round(f1, 4)
    )

    print(
        "ROC-AUC  :",
        round(auc, 4)
    )


    print("\nConfusion Matrix:")

    print(
        confusion_matrix(
            y_data,
            predictions
        )
    )


# ----------------------------------------
# TEST EVALUATION
# ----------------------------------------

evaluate_model(
    "Test",
    X_test_processed,
    y_test
)


# ----------------------------------------
# VALIDATION EVALUATION
# ----------------------------------------

evaluate_model(
    "Validation",
    X_val_processed,
    y_val
)


# ----------------------------------------
# SAVE MODEL
# ----------------------------------------

joblib.dump(
    model,
    MODEL_PATH
)

joblib.dump(
    preprocessor,
    PREPROCESSOR_PATH
)


print("\nModel saved as:")
print(MODEL_PATH)

print("\nPreprocessor saved as:")
print(PREPROCESSOR_PATH)