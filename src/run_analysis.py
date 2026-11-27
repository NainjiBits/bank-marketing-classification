"""
UCI Bank Marketing classification study.
Downloads the official UCI archive when the raw dataset is not present.
Run: python src/run_analysis.py
"""
from __future__ import annotations

import io
import json
import urllib.request
import zipfile
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, ConfusionMatrixDisplay, RocCurveDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model"
REPORT_DIR = ROOT / "reports"
RANDOM_STATE = 42
UCI_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"

def get_dataset() -> pd.DataFrame:
    """Read bank-full.csv from the official nested UCI ZIP archive."""
    candidates = [
        DATA_DIR / "bank-full.csv",
        DATA_DIR / "bank" / "bank-full.csv",
    ]
    for path in candidates:
        if path.exists():
            return pd.read_csv(path, sep=";", keep_default_na=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = DATA_DIR / "uci_bank_marketing.zip"
    print("Downloading the official UCI Bank Marketing archive...")
    request = urllib.request.Request(UCI_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=90) as response:
        archive_path.write_bytes(response.read())

    with zipfile.ZipFile(archive_path) as outer:
        inner_name = next((n for n in outer.namelist() if n.lower().endswith("bank.zip")), None)
        if inner_name is None:
            raise FileNotFoundError("The downloaded UCI archive did not contain bank.zip.")
        inner_bytes = outer.read(inner_name)

    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
        csv_name = next((n for n in inner.namelist() if n.lower().endswith("bank-full.csv")), None)
        if csv_name is None:
            raise FileNotFoundError("bank-full.csv was not found in the UCI bank.zip archive.")
        raw = inner.read(csv_name)
    out_path = DATA_DIR / "bank-full.csv"
    out_path.write_bytes(raw)
    return pd.read_csv(out_path, sep=";", keep_default_na=True)

def main() -> None:
    for folder in (DATA_DIR, MODEL_DIR, REPORT_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    df = get_dataset()
    print(f"Loaded dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")

    required_target = "y"
    if required_target not in df.columns:
        raise ValueError("Expected target column 'y' was not found.")

    # The UCI documentation warns that call duration is only known after a call.
    # It is excluded to avoid target leakage in a realistic pre-call prediction task.
    if "duration" in df.columns:
        df = df.drop(columns=["duration"])

    # Normalize the dataset's explicit 'unknown' category into missing values.
    df = df.replace("unknown", np.nan)
    before_duplicates = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before_duplicates - len(df)

    X = df.drop(columns=[required_target])
    y = df[required_target].map({"no": 0, "yes": 1})
    if y.isna().any():
        raise ValueError("Unexpected target labels. Expected 'yes' and 'no'.")

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    print("\nDataset overview")
    print(f"Rows after duplicate removal: {len(df):,}")
    print(f"Features used: {X.shape[1]}")
    print(f"Numeric features: {len(numeric_features)}")
    print(f"Categorical features: {len(categorical_features)}")
    print(f"Duplicates removed: {duplicates_removed}")
    print("\nClass distribution:")
    print(y.value_counts().rename(index={0: "no", 1: "yes"}))

    # A stratified 80:20 split preserves the original target proportions.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessing = ColumnTransformer(transformers=[
        ("numeric", numeric_pipe, numeric_features),
        ("categorical", categorical_pipe, categorical_features),
    ], remainder="drop")

    # GaussianNB needs dense numeric arrays; the encoder is configured accordingly.
    estimators = {
        "Logistic Regression": LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=10, min_samples_leaf=8, class_weight="balanced",
            random_state=RANDOM_STATE
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=9),
        "Gaussian Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=16, min_samples_leaf=3,
            class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE
        ),
    }

    rows = []
    fitted_models = {}
    predictions = {}
    probabilities = {}

    for name, estimator in estimators.items():
        print(f"\nTraining {name}...")
        pipeline = Pipeline(steps=[
            ("preprocessing", clone(preprocessing)),
            ("classifier", estimator),
        ])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_score = pipeline.predict_proba(X_test)[:, 1]

        values = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "AUC": roc_auc_score(y_test, y_score),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1": f1_score(y_test, y_pred, zero_division=0),
            "MCC": matthews_corrcoef(y_test, y_pred),
        }
        rows.append(values)
        fitted_models[name] = pipeline
        predictions[name] = y_pred
        probabilities[name] = y_score
        safe_name = name.lower().replace(" ", "_").replace("-", "")
        joblib.dump(pipeline, MODEL_DIR / f"{safe_name}.joblib")
        print("  " + " | ".join(f"{k}: {v:.4f}" for k, v in values.items() if k != "Model"))

    results = pd.DataFrame(rows).sort_values("F1", ascending=False)
    results.to_csv(REPORT_DIR / "model_metrics.csv", index=False)
    # The requested test_data.csv is the exact held-out test partition used in evaluation.
    test_export = X_test.copy()
    test_export[required_target] = y_test.map({0: "no", 1: "yes"})
    test_export.to_csv(ROOT / "test_data.csv", index=False)

    # Class distribution plot
    plt.figure(figsize=(7, 5))
    sns.countplot(x=y.map({0: "No subscription", 1: "Subscribed"}))
    plt.title("Target class distribution")
    plt.xlabel("Term-deposit subscription")
    plt.ylabel("Number of clients")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "class_distribution.png", dpi=160)
    plt.close()

    # Metric comparison plot
    metric_cols = ["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]
    plot_df = results.set_index("Model")[metric_cols]
    ax = plot_df.plot(kind="bar", figsize=(13, 6), ylim=(-1, 1), rot=15)
    ax.set_title("Classifier performance comparison")
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "metrics_comparison.png", dpi=160)
    plt.close()

    # ROC curves and confusion matrices
    fig, ax = plt.subplots(figsize=(8, 7))
    for name, score in probabilities.items():
        RocCurveDisplay.from_predictions(y_test, score, name=name, ax=ax)
    ax.set_title("ROC curves on the held-out test set")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "roc_curves.png", dpi=160)
    plt.close()

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    for axis, (name, pred) in zip(axes.flat, predictions.items()):
        ConfusionMatrixDisplay.from_predictions(
            y_test, pred, display_labels=["No", "Yes"], cmap="Blues",
            colorbar=False, ax=axis
        )
        axis.set_title(name)
    axes.flat[-1].axis("off")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "confusion_matrices.png", dpi=160)
    plt.close()

    winner = results.iloc[0]["Model"]
    summary = {
        "dataset": "UCI Bank Marketing (bank-full.csv)",
        "rows_after_deduplication": int(len(df)),
        "features_used": int(X.shape[1]),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "duplicates_removed": int(duplicates_removed),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "random_state": RANDOM_STATE,
        "excluded_feature": "duration (potential target leakage; known only after a call)",
        "winner_by_f1": winner,
        "metrics": results.to_dict(orient="records"),
    }
    (REPORT_DIR / "run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\nFinal comparison:")
    print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nBest model by F1 on this split: {winner}")
    print("\nGenerated: test_data.csv, model/*.joblib, reports/*.csv, *.png, run_summary.json")

if __name__ == "__main__":
    main()
