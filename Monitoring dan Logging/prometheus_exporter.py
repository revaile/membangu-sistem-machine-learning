from flask import Flask, request, jsonify
from prometheus_client import start_http_server, Summary, Counter, Gauge
import joblib
import time
import random
import json
import pandas as pd
import threading

# =========================================================
# Load model dan metrik
# =========================================================
MODEL_PATH = "Membangun_modell/random_forest_model.pkl"
METRICS_PATH = "Membangun_modell/metrics.json"

model = joblib.load(MODEL_PATH)

# =========================================================
# Prometheus metrics
# =========================================================
REQUEST_COUNT = Counter('model_request_total', 'Total number of prediction requests')
REQUEST_LATENCY = Summary('model_request_latency_seconds', 'Time spent processing request')
MODEL_ACCURACY = Gauge('model_accuracy', 'Accuracy of the current model')



# Set akurasi dari metrics.json
try:
    with open(METRICS_PATH, "r") as f:
        metrics = json.load(f)
        acc = metrics.get("accuracy", None)
        if acc:
            MODEL_ACCURACY.set(acc)
            print(f"✅ Akurasi model: {acc:.4f}")
except Exception as e:
    print(f"⚠️ Gagal baca metrics.json: {e}")

# =========================================================
# Flask API untuk prediksi
# =========================================================
app = Flask(__name__)

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

@REQUEST_LATENCY.time()
@app.route("/predict", methods=["POST"])
def predict():
    REQUEST_COUNT.inc()

    data = request.json
    if not data:
        return jsonify({"error": "No input data"}), 400

    try:
        X = pd.DataFrame([data], columns=FEATURES)
        pred = model.predict(X)[0]
        return jsonify({"prediction": int(pred), "input": data})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# =========================================================
# Jalankan Prometheus exporter di thread terpisah
# =========================================================
def start_metrics_server():
    start_http_server(8000)
    print("🚀 Metrics exposed at http://localhost:8000/metrics")

if __name__ == "__main__":
    threading.Thread(target=start_metrics_server, daemon=True).start()
    app.run(host="0.0.0.0", port=5000)
