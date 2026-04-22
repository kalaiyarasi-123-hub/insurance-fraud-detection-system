# =====================================================
# IMPORTS
# =====================================================
import os
import joblib
import pandas as pd
import numpy as np
import logging
from datetime import datetime

# =====================================================
# LOGGING
# =====================================================
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

# =====================================================
# PATHS
# =====================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "insurance_pipeline.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")
COLUMNS_PATH = os.path.join(BASE_DIR, "model_columns.pkl")
CATEGORY_ENCODER_PATH = os.path.join(BASE_DIR, "category_encoder.pkl")
STATE_ENCODER_PATH = os.path.join(BASE_DIR, "state_encoder.pkl")

# =====================================================
# GLOBAL CACHE
# =====================================================
model = None
scaler = None
model_columns = None
le_category = None
le_state = None
MODEL_LOADED_AT = None

# =====================================================
# CONFIG
# =====================================================
THRESHOLD_HIGH = 0.60
THRESHOLD_MED = 0.30

# =====================================================
# LOAD ALL FILES
# =====================================================
def load_all():
    global model, scaler, model_columns, le_category, le_state, MODEL_LOADED_AT

    if model is None:
        try:
            model = joblib.load(MODEL_PATH)
            scaler = joblib.load(SCALER_PATH)
            model_columns = joblib.load(COLUMNS_PATH)
            le_category = joblib.load(CATEGORY_ENCODER_PATH)
            le_state = joblib.load(STATE_ENCODER_PATH)

            MODEL_LOADED_AT = datetime.now()
            print("✅ Model + Encoders Loaded")

        except Exception as e:
            raise RuntimeError(f"❌ Loading failed: {e}")

# =====================================================
# SAFE ENCODER
# =====================================================
def safe_transform(le, series):
    return series.map(lambda x: le.transform([x])[0] if x in le.classes_ else -1)

# =====================================================
# PREPROCESS FUNCTION (FINAL FIXED)
# =====================================================
def preprocess_dataframe(df):

    df.columns = df.columns.str.strip().str.lower()

    # -------------------------------
    # 🧠 AUTO FEATURE CREATION
    # -------------------------------
    if 'transaction_date' in df.columns:
        df['transaction_date'] = pd.to_datetime(df['transaction_date'], errors='coerce')

        df['trans_hour'] = df['transaction_date'].dt.hour
        df['trans_day'] = df['transaction_date'].dt.day
        df['trans_month'] = df['transaction_date'].dt.month
        df['trans_year'] = df['transaction_date'].dt.year

    # -------------------------------
    # 🧠 HANDLE MISSING COLUMNS
    # -------------------------------
    for col in model_columns:
        if col not in df.columns:
            df[col] = 0

    # -------------------------------
    # 🧠 ENCODING
    # -------------------------------
    if 'category' in df.columns:
        df['category'] = safe_transform(le_category, df['category'])

    if 'state' in df.columns:
        df['state'] = safe_transform(le_state, df['state'])

    # -------------------------------
    # 🧠 FINAL ALIGNMENT
    # -------------------------------
    df = df[model_columns]

    return df

# =====================================================
# CLASSIFICATION
# =====================================================
def classify_bulk(fraud_probs):

    status = np.full(len(fraud_probs), "Approved", dtype=object)
    risk = np.full(len(fraud_probs), "LOW", dtype=object)

    high_mask = fraud_probs >= THRESHOLD_HIGH
    med_mask = (fraud_probs >= THRESHOLD_MED) & (fraud_probs < THRESHOLD_HIGH)

    status[high_mask] = "Investigation Required"
    status[med_mask] = "Manual Review"

    risk[high_mask] = "HIGH"
    risk[med_mask] = "MEDIUM"

    return status, risk

# =====================================================
# MAIN PREDICTION FUNCTION
# =====================================================
def predict_dataframe(df):

    load_all()

    try:
        # ✅ preprocess
        df_processed = preprocess_dataframe(df)

        # ✅ scale
        df_scaled = scaler.transform(df_processed)

        # ✅ predict
        probs = model.predict_proba(df_scaled)

        fraud_probs = probs[:, 1]
        genuine_probs = probs[:, 0]

        status, risk = classify_bulk(fraud_probs)

        results = [
            {
                "fraud_prob": round(float(f * 100), 2),
                "genuine_prob": round(float(g * 100), 2),
                "status": s,
                "risk": r,
                "confidence": round(float(max(f, g) * 100), 2)
            }
            for f, g, s, r in zip(
                fraud_probs,
                genuine_probs,
                status,
                risk
            )
        ]

        return results

    except Exception as e:
        print("❌ Prediction Error:", e)
        raise RuntimeError(f"Prediction error: {str(e)}")