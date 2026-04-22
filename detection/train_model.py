# =====================================================
# TRAIN REAL MODEL (FINAL FIXED)
# =====================================================

import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier


# ---------------- PATH SETUP ----------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

DATASET_PATH = os.path.join(BASE_DIR, "..", "dataset", "insurance_fraud.csv")
MODEL_DIR = os.path.join(BASE_DIR, "..", "model")

os.makedirs(MODEL_DIR, exist_ok=True)


# ---------------- DEBUG PRINT ----------------
print("Dataset path:", DATASET_PATH)
print("Model save path:", MODEL_DIR)


# ---------------- LOAD DATA ----------------
if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(f"❌ Dataset not found: {DATASET_PATH}")

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully ✅")
print("Columns:", df.columns)


# ---------------- TARGET ----------------
TARGET = "fraud"

if TARGET not in df.columns:
    raise Exception("❌ 'fraud' column not found in dataset")

X = df.drop(columns=[TARGET])
y = df[TARGET]


# ---------------- SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ---------------- SCALING ----------------
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ---------------- MODEL ----------------
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)

model.fit(X_train_scaled, y_train)


# ---------------- SAVE MODEL ----------------
model_path = os.path.join(MODEL_DIR, "model.pkl")
scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")

joblib.dump(model, model_path)
joblib.dump(scaler, scaler_path)


print("✅ Model trained successfully!")
print("Saved model at:", model_path)
print("Saved scaler at:", scaler_path)