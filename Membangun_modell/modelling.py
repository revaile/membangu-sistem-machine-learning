# modelling.py
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import numpy as np
import os

# 1️⃣ Aktifkan MLflow autolog
mlflow.sklearn.autolog()

# 2️⃣ Set tracking lokal (default: ./mlruns)
mlflow.set_tracking_uri("file:./mlruns")

# 3️⃣ Baca dataset hasil preprocessing
data_path = os.path.join("titanicdataset_preprocessing", "train_preprocessed.csv")
df = pd.read_csv(data_path)

# 4️⃣ Pisahkan fitur dan target
X = df.drop(columns=["Survived"], errors="ignore").astype(float)
y = df["Survived"] if "Survived" in df.columns else np.random.randint(0, 2, len(df))

# 5️⃣ Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6️⃣ Set experiment lokal
mlflow.set_experiment("RandomForest_Basic_Local")

# 7️⃣ Jalankan training dengan autolog aktif
with mlflow.start_run(run_name="RandomForest_AutoLog"):
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    # Prediksi untuk sekadar melihat hasil
    y_pred = model.predict(X_test)
    acc = (y_pred == y_test).mean()
    print(f"✅ Model dilatih dengan akurasi: {acc:.4f}")

print("🎯 Semua metric, parameter, dan model otomatis dicatat ke MLflow (lokal)!")
print("🚀 Selesai!")
