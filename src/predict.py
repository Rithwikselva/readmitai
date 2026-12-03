import pandas as pd
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

model = joblib.load(
    BASE_DIR / "models" / "xgboost_simplified_final.pkl"
)

preprocessor = joblib.load(
    BASE_DIR / "models" / "preprocessor_simplified_final.pkl"
)

FEATURES = [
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
    "diabetesMed"
]


def predict_readmission(patient_data):
    df = pd.DataFrame([patient_data])

    df["total_previous_visits"] = (
        df["number_outpatient"]
        + df["number_emergency"]
        + df["number_inpatient"]
    )

    df["previous_acute_visits"] = (
        df["number_emergency"]
        + df["number_inpatient"]
    )

    df = df[
        FEATURES + [
            "total_previous_visits",
            "previous_acute_visits"
        ]
    ]

    df = df.replace("?", pd.NA)

    processed = preprocessor.transform(df)

    probability = model.predict_proba(processed)[0][1]

    prediction = int(probability >= 0.60)

    return probability, prediction