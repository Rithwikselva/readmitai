import streamlit as st
import pandas as pd
from pathlib import Path

from src.predict import predict_readmission


st.set_page_config(
    page_title="30-Day Readmission Risk",
    page_icon="🏥",
    layout="wide"
)


st.markdown("""
<style>

.stApp {
    background-color: #fce4ec;
}

h1 {
    font-size: 50px !important;
}

h2 {
    font-size: 35px !important;
}

p, label {
    font-size: 20px !important;
}

.stButton > button {
    font-size: 20px !important;
    padding: 10px 25px;
}

div[data-baseweb="select"] > div {
    font-size: 20px !important;
}

div[data-baseweb="select"] span {
    font-size: 20px !important;
}

div[role="option"] {
    font-size: 20px !important;
}

div[data-testid="stSelectbox"] label {
    font-size: 22px !important;
}

input {
    font-size: 20px !important;
}

label {
    font-size: 22px !important;
}

</style>
""", unsafe_allow_html=True)


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "diabetic_data.csv"


@st.cache_data
def load_patient_data():
    if not DATA_PATH.exists():
        return None

    return pd.read_csv(DATA_PATH)

def get_patient_record(patient_id):

    df = load_patient_data()

    if df is None:
        return None

    patient_records = df[
        df["patient_nbr"].astype(str) == str(patient_id)
    ]

    if patient_records.empty:
        return None

    return patient_records.iloc[-1]


st.title("🏥 30-Day Patient Readmission Risk")

st.write(
    "Estimate the likelihood of a patient being readmitted "
    "within 30 days after hospitalization."
)

st.divider()


st.header("Patient Type")

patient_type = st.radio(
    "Select Patient Type",
    ["🆕 New Patient", "👤 Existing Patient"],
    horizontal=True
)


default_values = {
    "race": "Caucasian",
    "gender": "Male",
    "age": "[50-60)",
    "admission_type_id": 1,
    "discharge_disposition_id": 1,
    "admission_source_id": 7,
    "time_in_hospital": 5,
    "num_lab_procedures": 40,
    "num_procedures": 1,
    "num_medications": 15,
    "number_outpatient": 2,
    "number_emergency": 1,
    "number_inpatient": 3,
    "number_diagnoses": 7,
    "diag_1": "428",
    "diag_2": "250",
    "diag_3": "401",
    "insulin": "No",
    "change": "No",
    "diabetesMed": "No"
}


if patient_type == "👤 Existing Patient":
    if not DATA_PATH.exists():

        st.warning(
            "Existing patient lookup is unavailable "
            "because the original dataset is not included."
        )

    st.header("Existing Patient Lookup")

    patient_id = st.text_input(
        "Enter Patient ID"
    )

    search_button = st.button(
        "🔍 Search Patient",
        use_container_width=True
    )

    if search_button:

        if patient_id:

            record = get_patient_record(patient_id)

            if record is not None:

                for key in default_values:

                    if key in record.index:

                        value = record[key]

                        if pd.notna(value):

                            default_values[key] = value

                st.success(
                    "Patient found! Information has been loaded."
                )

                st.session_state["loaded_patient"] = default_values.copy()
                st.session_state["loaded_patient_id"] = patient_id

            else:

                st.error(
                    "Patient ID not found in the demo dataset."
                )

        else:

            st.warning(
                "Please enter a Patient ID."
            )


if "loaded_patient" in st.session_state:

    if patient_type == "👤 Existing Patient":

        default_values.update(
            st.session_state["loaded_patient"]
        )


st.divider()


st.header("Patient Information")

col1, col2, col3 = st.columns(3)


age_options = [
    "[0-10)", "[10-20)", "[20-30)", "[30-40)",
    "[40-50)", "[50-60)", "[60-70)", "[70-80)",
    "[80-90)", "[90-100)"
]

gender_options = [
    "Male",
    "Female"
]

race_options = [
    "Caucasian",
    "AfricanAmerican",
    "Asian",
    "Hispanic",
    "Other"
]


with col1:

    age = st.selectbox(
        "Age",
        age_options,
        index=age_options.index(
            default_values["age"]
        )
        if default_values["age"] in age_options
        else 0
    )


with col2:

    gender = st.selectbox(
        "Gender",
        gender_options,
        index=gender_options.index(
            default_values["gender"]
        )
        if default_values["gender"] in gender_options
        else 0
    )


with col3:

    race = st.selectbox(
        "Race",
        race_options,
        index=race_options.index(
            default_values["race"]
        )
        if default_values["race"] in race_options
        else 0
    )


st.header("Hospitalization Details")


admission_types = {
    "Emergency": 1,
    "Urgent": 2,
    "Elective": 3,
    "Newborn": 4,
    "Other": 5
}


admission_sources = {
    "Emergency Room": 7,
    "Physician Referral": 1,
    "Clinic Referral": 2,
    "Transfer": 4,
    "Other": 9
}


discharge_types = {
    "Home": 1,
    "Transfer to another facility": 2,
    "Skilled Nursing Facility": 3,
    "Other": 11
}


def get_key_from_value(dictionary, value):

    for key, val in dictionary.items():

        if val == value:
            return key

    return list(dictionary.keys())[0]


col1, col2, col3 = st.columns(3)


with col1:

    admission_default = get_key_from_value(
        admission_types,
        default_values["admission_type_id"]
    )

    admission_type = st.selectbox(
        "Admission Type",
        list(admission_types.keys()),
        index=list(admission_types.keys()).index(
            admission_default
        )
    )


with col2:

    source_default = get_key_from_value(
        admission_sources,
        default_values["admission_source_id"]
    )

    admission_source = st.selectbox(
        "Admission Source",
        list(admission_sources.keys()),
        index=list(admission_sources.keys()).index(
            source_default
        )
    )


with col3:

    discharge_default = get_key_from_value(
        discharge_types,
        default_values["discharge_disposition_id"]
    )

    discharge_type = st.selectbox(
        "Discharge Destination",
        list(discharge_types.keys()),
        index=list(discharge_types.keys()).index(
            discharge_default
        )
    )


col1, col2, col3 = st.columns(3)


with col1:

    time_in_hospital = st.number_input(
        "Time in Hospital (days)",
        min_value=1,
        max_value=14,
        value=int(
            default_values["time_in_hospital"]
        )
    )


with col2:

    num_lab_procedures = st.number_input(
        "Lab Procedures",
        min_value=0,
        max_value=200,
        value=int(
            default_values["num_lab_procedures"]
        )
    )


with col3:

    num_procedures = st.number_input(
        "Procedures",
        min_value=0,
        max_value=10,
        value=int(
            default_values["num_procedures"]
        )
    )


st.header("Previous Healthcare Visits")


col1, col2, col3 = st.columns(3)


with col1:

    number_outpatient = st.number_input(
        "Previous Outpatient Visits",
        min_value=0,
        max_value=100,
        value=int(
            default_values["number_outpatient"]
        )
    )


with col2:

    number_emergency = st.number_input(
        "Previous Emergency Visits",
        min_value=0,
        max_value=100,
        value=int(
            default_values["number_emergency"]
        )
    )


with col3:

    number_inpatient = st.number_input(
        "Previous Inpatient Visits",
        min_value=0,
        max_value=100,
        value=int(
            default_values["number_inpatient"]
        )
    )


st.header("Clinical Information")


col1, col2, col3 = st.columns(3)


with col1:

    num_medications = st.number_input(
        "Number of Medications",
        min_value=0,
        max_value=100,
        value=int(
            default_values["num_medications"]
        )
    )


with col2:

    number_diagnoses = st.number_input(
        "Number of Diagnoses",
        min_value=1,
        max_value=20,
        value=int(
            default_values["number_diagnoses"]
        )
    )


with col3:

    insulin_options = [
        "No",
        "Steady",
        "Down",
        "Up"
    ]

    insulin = st.selectbox(
        "Insulin",
        insulin_options,
        index=insulin_options.index(
            default_values["insulin"]
        )
        if default_values["insulin"] in insulin_options
        else 0
    )


col1, col2, col3 = st.columns(3)


with col1:

    diag_1 = st.text_input(
        "Primary Diagnosis (ICD-9)",
        value=str(default_values["diag_1"])
    )


with col2:

    diag_2 = st.text_input(
        "Secondary Diagnosis (ICD-9)",
        value=str(default_values["diag_2"])
    )


with col3:

    diag_3 = st.text_input(
        "Third Diagnosis (ICD-9)",
        value=str(default_values["diag_3"])
    )


st.header("Diabetes Treatment")


col1, col2 = st.columns(2)


with col1:

    change_options = [
        "No",
        "Ch"
    ]

    change = st.selectbox(
        "Medication Change",
        change_options,
        index=change_options.index(
            default_values["change"]
        )
        if default_values["change"] in change_options
        else 0
    )


with col2:

    diabetes_options = [
        "No",
        "Yes"
    ]

    diabetes_med = st.selectbox(
        "Diabetes Medication",
        diabetes_options,
        index=diabetes_options.index(
            default_values["diabetesMed"]
        )
        if default_values["diabetesMed"] in diabetes_options
        else 0
    )


st.divider()


predict_button = st.button(
    "Predict 30-Day Readmission Risk",
    type="primary",
    use_container_width=True
)


if predict_button:

    patient = {

        "race": race,
        "gender": gender,
        "age": age,

        "admission_type_id":
            admission_types[admission_type],

        "discharge_disposition_id":
            discharge_types[discharge_type],

        "admission_source_id":
            admission_sources[admission_source],

        "time_in_hospital":
            time_in_hospital,

        "num_lab_procedures":
            num_lab_procedures,

        "num_procedures":
            num_procedures,

        "num_medications":
            num_medications,

        "number_outpatient":
            number_outpatient,

        "number_emergency":
            number_emergency,

        "number_inpatient":
            number_inpatient,

        "number_diagnoses":
            number_diagnoses,

        "diag_1":
            diag_1,

        "diag_2":
            diag_2,

        "diag_3":
            diag_3,

        "insulin":
            insulin,

        "change":
            change,

        "diabetesMed":
            diabetes_med
    }


    probability, prediction = predict_readmission(patient)


    st.divider()


    st.header("Prediction Result")


    col1, col2 = st.columns(2)


    with col1:

        st.metric(
            "Estimated 30-Day Readmission Risk",
            f"{probability * 100:.2f}%"
        )


    with col2:

        if prediction == 1:

            st.error(
                "High Readmission Risk"
            )

        else:

            st.success(
                "Lower Readmission Risk"
            )


    st.progress(float(probability))


    st.caption(
        "This is an ML-based risk estimate "
        "and is not a medical diagnosis."
    )