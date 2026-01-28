# modelling_tuning_advance.py
import dagshub
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import pandas as pd
import numpy as np
import os

# 1️⃣ Setup DagsHub MLflow
dagshub.init(
    repo_owner='revaile', 
    repo_name='Eksperimen_SML_Ade-Ripaldi-Nuralim', 
    mlflow=True
)

# 2️⃣ Load dataset
data_path = os.path.join("titanicdataset_preprocessing", "train_preprocessed.csv")
df = pd.read_csv(data_path)

# 3️⃣ Split feature-target
X = df.drop(columns=["Survived"], errors="ignore").astype(float)
y = df["Survived"] if "Survived" in df.columns else np.random.randint(0, 2, len(df))

# 4️⃣ Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5️⃣ Hyperparameter tuning
param_grid = {
    "n_estimators": [50, 100, 150],
    "max_depth": [3, 5, 7, None],
    "min_samples_split": [2, 5, 10],
}
grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=3, scoring="accuracy")
grid.fit(X_train, y_train)

# 6️⃣ Ambil model terbaik
best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:, 1]  # Untuk ROC AUC

# 7️⃣ Hitung metrik
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_proba)  # metric tambahan

# 8️⃣ Manual logging ke MLflow (DagsHub)
mlflow.set_experiment("RandomForest_Advance")
with mlflow.start_run(run_name="RandomForest_Advance_Tuning"):
    # Log hyperparameters
    mlflow.log_params(grid.best_params_)

    # Log metrics (autolog + 2 metric tambahan)
    mlflow.log_metrics({
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "roc_auc": roc_auc
    })

    import joblib

    # Simpan dan log model sebagai artifact
    model_path = "random_forest_model.pkl"
    joblib.dump(best_model, model_path)
    mlflow.log_artifact(model_path)


    print("🎯 Best Params:", grid.best_params_)
    print(f"✅ Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f} | ROC_AUC: {roc_auc:.4f}")

print("🚀 Advance tuning selesai dan model tersimpan di MLflow DagsHub!")
