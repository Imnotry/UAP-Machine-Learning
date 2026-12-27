
import os
import time
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from xgboost import XGBClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# =====================================
# 1. KONFIGURASI
# =====================================

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

np.random.seed(42)
tf.random.set_seed(42)

# =====================================
# 2. MEMUAT DATA
# =====================================

X_train = np.load("X_train.npy")
X_test = np.load("X_test.npy")
y_train = np.load("y_train.npy")
y_test = np.load("y_test.npy")

print("Data berhasil dimuat!")
print("X Train:", X_train.shape)
print("X Test:", X_test.shape)

# =====================================
# 3. FUNGSI EVALUASI
# =====================================

results = []

def evaluate_model(name, model, X_test, y_test, duration):
    y_pred = (model.predict(X_test).ravel() >= 0.5).astype(int) \
        if name == "MLP" else model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"\n===== HASIL {name} =====")
    print("Accuracy :", accuracy)
    print("Precision:", precision)
    print("Recall   :", recall)
    print("F1-Score :", f1)

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Neutral/Dissatisfied", "Satisfied"]
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "Training Time (seconds)": duration
    })

# =====================================
# 4. MODEL MLP
# =====================================

print("\nMEMULAI TRAINING MLP...")

mlp = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(64, activation="relu"),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dropout(0.2),
    Dense(1, activation="sigmoid")
])

mlp.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

start = time.time()

mlp.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=256,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

mlp_time = time.time() - start

mlp.save("models/mlp_model.keras")

evaluate_model(
    "MLP", mlp, X_test, y_test, mlp_time
)

# =====================================
# 5. MODEL XGBOOST
# =====================================

print("\nMEMULAI TRAINING XGBOOST...")

xgb = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

start = time.time()

xgb.fit(X_train, y_train)

xgb_time = time.time() - start

joblib.dump(xgb, "models/xgb_model.pkl")

evaluate_model(
    "XGBoost", xgb, X_test, y_test, xgb_time
)

# =====================================
# 6. PERBANDINGAN HASIL
# =====================================

results_df = pd.DataFrame(results)

print("\n===== PERBANDINGAN MODEL =====")
print(results_df.to_string(index=False))

results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

print("\nSEMUA TRAINING SELESAI!")
print("Model tersimpan di folder models/")
print("Hasil evaluasi tersimpan di folder results/")
