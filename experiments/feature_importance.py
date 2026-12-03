import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from xgboost import XGBClassifier

df = pd.read_csv("data/diabetic_data.csv")

df = df.replace("?", pd.NA)

df = df.drop(columns=[
    "encounter_id",
    "patient_nbr",
    "weight",
    "max_glu_serum",
    "A1Cresult"
])

df["readmitted"] = df["readmitted"].map({
    "<30": 1,
    "NO": 0,
    ">30": 0
})

df["total_previous_visits"] = (
    df["number_outpatient"] +
    df["number_emergency"] +
    df["number_inpatient"]
)

df["previous_acute_visits"] = (
    df["number_emergency"] +
    df["number_inpatient"]
)

df["medications_per_day"] = (
    df["num_medications"] /
    df["time_in_hospital"].replace(0, 1)
)

df["procedures_per_day"] = (
    df["num_procedures"] /
    df["time_in_hospital"].replace(0, 1)
)

patients = pd.read_csv("data/diabetic_data.csv")["patient_nbr"].unique()

train_patients, temp_patients = train_test_split(
    patients,
    test_size=0.30,
    random_state=42
)

test_patients, _ = train_test_split(
    temp_patients,
    test_size=0.50,
    random_state=42
)

original = pd.read_csv("data/diabetic_data.csv")

train = df[original["patient_nbr"].isin(train_patients)].copy()

X_train = train.drop(columns="readmitted")
y_train = train["readmitted"]

categorical = X_train.select_dtypes(
    include=["object", "string"]
).columns

numerical = X_train.select_dtypes(
    exclude=["object", "string"]
).columns

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numerical),
    ("cat", categorical_pipeline, categorical)
])

X_train = preprocessor.fit_transform(X_train)

model = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

print("Training XGBoost...")

model.fit(X_train, y_train)

feature_names = preprocessor.get_feature_names_out()
importance = model.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
)

print("\nTop 20 Features:")
print(importance_df.head(20).to_string(index=False))

top = importance_df.head(15).sort_values("Importance")

plt.figure(figsize=(10, 7))
plt.barh(top["Feature"], top["Importance"])
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Top 15 XGBoost Features")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300)
plt.show()