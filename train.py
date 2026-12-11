"""Rebuild the final XGBoost model selected in the notebook and save it."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).parent
CATEGORICAL = ["Type"]
NUMERICAL = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

df = pd.read_csv(ROOT / "data/raw/ai4i2020.csv")
X = df[CATEGORICAL + NUMERICAL]
y = df["Machine failure"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Pipeline([
    ("preprocessor", ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), NUMERICAL),
    ])),
    ("classifier", XGBClassifier(
        random_state=42, n_jobs=1, eval_metric="logloss",
        subsample=0.9, reg_lambda=1, n_estimators=100, min_child_weight=1,
        max_depth=6, learning_rate=0.05, gamma=0.3, colsample_bytree=0.9,
    )),
])
model.fit(X_train, y_train)

predictions = model.predict_proba(X_test)[:, 1] >= 0.20
print("Precision:", round(precision_score(y_test, predictions), 3))
print("Recall:", round(recall_score(y_test, predictions), 3))

joblib.dump(model, ROOT / "model.joblib")
