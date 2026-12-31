import os
import pickle
import pandas as pd
import sklearn
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

st.set_page_config(page_title="F1 Driver Fingerprint & Telemetry Anomaly Detector", layout="wide")


def train_fallback_bundle(df: pd.DataFrame) -> dict:
    features = ["lap", "lap_time", "stint", "s1", "s2", "s3", "life", "pos", "compound"]
    num_cols = ["lap", "lap_time", "stint", "s1", "s2", "s3", "life", "pos"]
    cat_cols = ["compound"]
    le = LabelEncoder()
    y = le.fit_transform(df["driver"])
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    pipe = Pipeline([("preprocessor", preprocessor), ("model", RandomForestClassifier(n_estimators=100, random_state=42))])
    pipe.fit(df[features], y)
    iso = IsolationForest(contamination=0.05, random_state=42).fit(df[["lap_time", "s1", "s2", "s3", "life"]])
    return {
        "model": pipe,
        "model_name": "RandomForestClassifier",
        "anomaly_model": iso,
        "label_encoder": le,
        "features": features,
        "sklearn_version": sklearn.__version__,
    }


@st.cache_resource
def load_assets():
    df = pd.read_csv("cleaned_f1_telemetry.csv")
    try:
        with open("f1_fingerprint_model.pkl", "rb") as f:
            bundle = pickle.load(f)
        if bundle.get("sklearn_version") != sklearn.__version__:
            bundle = train_fallback_bundle(df)
    except Exception:
        bundle = train_fallback_bundle(df)
    return df, bundle


df, bundle = load_assets()
model = bundle["model"]
iso = bundle["anomaly_model"]
le = bundle["label_encoder"]

st.title("F1 Driver Fingerprint & Telemetry Anomaly Detector")

with st.sidebar:
    st.header("Telemetry Overview")
    st.write(f"Classifier: {bundle.get('model_name', 'RandomForestClassifier')}")
    st.write(f"Cleaned laps: {len(df)}")
    st.write(f"Flagged anomalies: {int(df['anomaly'].sum())}")

with st.container(border=True):
    st.subheader("Lap Telemetry Inputs")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        lap = st.number_input("Lap", min_value=1, max_value=70, value=18)
        stint = st.number_input("Stint", min_value=1, max_value=6, value=1)
        pos = st.number_input("Position", min_value=1, max_value=20, value=3)
    with c2:
        lap_time = st.number_input("Lap Time (s)", min_value=60.0, max_value=180.0, value=83.0, step=0.1)
        life = st.number_input("Tyre Life", min_value=1, max_value=60, value=12)
    with c3:
        s1 = st.number_input("Sector 1 (s)", min_value=15.0, max_value=70.0, value=28.1, step=0.1)
        s2 = st.number_input("Sector 2 (s)", min_value=15.0, max_value=70.0, value=23.6, step=0.1)
    with c4:
        s3 = st.number_input("Sector 3 (s)", min_value=15.0, max_value=70.0, value=31.3, step=0.1)
        compound = st.selectbox("Compound", sorted(df["compound"].dropna().unique().tolist()))

    if st.button("Analyze Telemetry", type="primary"):
        row = pd.DataFrame([{
            "lap": lap, "lap_time": lap_time, "stint": stint,
            "s1": s1, "s2": s2, "s3": s3, "life": life, "pos": pos, "compound": compound,
        }])
        drv_idx = int(model.predict(row)[0])
        drv_name = le.inverse_transform([drv_idx])[0]
        is_anom = int(iso.predict(row[["lap_time", "s1", "s2", "s3", "life"]])[0] == -1)
        m1, m2 = st.columns(2)
        m1.metric("Closest Driver Fingerprint", drv_name)
        m2.metric("Telemetry Status", "Anomaly Detected" if is_anom else "Nominal")
