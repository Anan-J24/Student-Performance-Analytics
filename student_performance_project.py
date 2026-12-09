"""
Student Performance Analytics & Prediction
End-to-end Data Science portfolio project.

Run:
    python student_performance_project.py

Then:
    streamlit run app.py

Dataset:
    UCI Student Performance (id=320), downloaded using ucimlrepo.
"""

from pathlib import Path
import json
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
for folder in (DATA_DIR, MODEL_DIR, REPORT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TARGET = "pass_fail"

def main():
    print("\n" + "=" * 65)
    print(" STUDENT PERFORMANCE ANALYTICS & PREDICTION")
    print("=" * 65)

    # 1. Load dataset
    print("\n[1/8] Downloading UCI Student Performance dataset...")
    dataset = fetch_ucirepo(id=320)
    features = dataset.data.features.copy()
    targets = dataset.data.targets.copy()
    raw = pd.concat([features, targets], axis=1)

    if "G3" not in raw.columns:
        raise ValueError("Expected final-grade column G3 was not found.")

    # Define target: pass = final grade >= 10 (Portuguese grading scale)
    raw[TARGET] = (pd.to_numeric(raw["G3"], errors="coerce") >= 10).astype(int)
    raw = raw.dropna(subset=["G3"]).drop_duplicates().reset_index(drop=True)
    raw.to_csv(DATA_DIR / "student_performance_cleaned.csv", index=False)
    print(f"Loaded {len(raw)} rows and {len(raw.columns)} columns.")

    # 2. EDA
    print("\n[2/8] Performing exploratory data analysis...")
    print("\nDataset shape:", raw.shape)
    print("\nTarget distribution:\n", raw[TARGET].value_counts().rename(index={0:"Fail",1:"Pass"}))
    print("\nMissing values:", int(raw.isna().sum().sum()))

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(7, 5))
    sns.countplot(data=raw, x=TARGET)
    plt.xticks([0, 1], ["Fail", "Pass"])
    plt.title("Student Pass/Fail Distribution")
    plt.xlabel("Outcome")
    plt.ylabel("Number of students")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "pass_fail_distribution.png", dpi=160)
    plt.close()

    numeric_for_plot = raw.select_dtypes(include=np.number)
    if "G3" in numeric_for_plot.columns:
        plt.figure(figsize=(8, 5))
        sns.histplot(data=raw, x="G3", bins=15, kde=True)
        plt.title("Distribution of Final Grades")
        plt.tight_layout()
        plt.savefig(REPORT_DIR / "final_grade_distribution.png", dpi=160)
        plt.close()

    # 3. Prepare features. Exclude G1/G2 to avoid leakage from earlier grades
    # if the intended use is prediction before final assessment.
    X = raw.drop(columns=[TARGET, "G3"], errors="ignore")
    y = raw[TARGET]

    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=np.number).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_cols),
        ("categorical", categorical_pipeline, categorical_cols)
    ])

    # 4. Split data
    print("\n[3/8] Splitting data into training and testing sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    # 5. Train and compare models
    print("\n[4/8] Training machine learning models...")
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=5, random_state=RANDOM_STATE,
            class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=3,
            random_state=RANDOM_STATE, class_weight="balanced"
        )
    }

    fitted = {}
    rows = []
    for name, estimator in candidates.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        predictions = pipe.predict(X_test)
        probabilities = pipe.predict_proba(X_test)[:, 1]
        scores = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1 Score": f1_score(y_test, predictions, zero_division=0),
            "ROC AUC": roc_auc_score(y_test, probabilities)
        }
        rows.append(scores)
        fitted[name] = pipe
        print(f"{name}: accuracy={scores['Accuracy']:.3f}, F1={scores['F1 Score']:.3f}")

    results = pd.DataFrame(rows).sort_values("F1 Score", ascending=False)
    results.to_csv(REPORT_DIR / "model_comparison.csv", index=False)

    # Select by F1, a useful balance of precision and recall.
    best_name = str(results.iloc[0]["Model"])
    best_model = fitted[best_name]
    print(f"\nBest model by F1 score: {best_name}")

    # 6. Save evaluation outputs
    print("\n[5/8] Generating evaluation reports...")
    best_predictions = best_model.predict(X_test)
    best_probabilities = best_model.predict_proba(X_test)[:, 1]
    report = classification_report(
        y_test, best_predictions, target_names=["Fail", "Pass"], zero_division=0
    )
    (REPORT_DIR / "classification_report.txt").write_text(report, encoding="utf-8")

    cm = confusion_matrix(y_test, best_predictions)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Fail", "Pass"], yticklabels=["Fail", "Pass"])
    plt.title(f"Confusion Matrix — {best_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "confusion_matrix.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plot_df = results.melt(id_vars="Model", var_name="Metric", value_name="Score",
                           value_vars=["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"])
    sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric")
    plt.ylim(0, 1.05)
    plt.title("Machine Learning Model Comparison")
    plt.xticks(rotation=12)
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "model_comparison.png", dpi=160)
    plt.close()

    # Permutation importance on held-out test set (works with full pipeline).
    print("\n[6/8] Calculating feature importance...")
    perm = permutation_importance(
        best_model, X_test, y_test, n_repeats=8,
        random_state=RANDOM_STATE, scoring="f1"
    )
    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": perm.importances_mean
    }).sort_values("Importance", ascending=False)
    importance.to_csv(REPORT_DIR / "feature_importance.csv", index=False)

    plt.figure(figsize=(9, 6))
    top = importance.head(12).sort_values("Importance")
    sns.barplot(data=top, x="Importance", y="Feature")
    plt.title("Top Predictive Features (Permutation Importance)")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "feature_importance.png", dpi=160)
    plt.close()

    # 7. Save model and metadata
    print("\n[7/8] Saving model and project metadata...")
    joblib.dump(best_model, MODEL_DIR / "best_student_performance_model.joblib")
    metadata = {
        "best_model": best_name,
        "target_definition": "Pass if G3 >= 10; Fail otherwise",
        "target_column": TARGET,
        "excluded_columns": ["G3"],
        "feature_columns": X.columns.tolist(),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "test_size": 0.20,
        "random_state": RANDOM_STATE,
        "dataset": "UCI Student Performance (id=320)",
        "warning": "This is an educational model, not a high-stakes student assessment tool."
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # 8. Save small sample prediction output and summary
    sample = X_test.head(10).copy()
    sample["actual_outcome"] = y_test.head(10).map({0: "Fail", 1: "Pass"}).values
    sample["predicted_outcome"] = pd.Series(best_model.predict(X_test.head(10))).map(
        {0: "Fail", 1: "Pass"}
    ).values
    sample["pass_probability"] = best_model.predict_proba(X_test.head(10))[:, 1]
    sample.to_csv(REPORT_DIR / "sample_predictions.csv", index=False)

    summary = {
        "rows": int(raw.shape[0]),
        "features": int(X.shape[1]),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "best_model": best_name,
        "best_model_metrics": results.iloc[0].to_dict()
    }
    (REPORT_DIR / "project_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n[8/8] PROJECT COMPLETED")
    print("=" * 65)
    print(results.to_string(index=False))
    print("\nFiles created:")
    print("  data/student_performance_cleaned.csv")
    print("  models/best_student_performance_model.joblib")
    print("  models/metadata.json")
    print("  reports/*.png, *.csv, *.txt, *.json")
    print("\nNext: run `streamlit run app.py` to open the dashboard.")
    print("=" * 65)

if __name__ == "__main__":
    main()
