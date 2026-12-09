from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_student_performance_model.joblib"
META_PATH = ROOT / "models" / "metadata.json"
REPORTS = ROOT / "reports"

st.set_page_config(page_title="Student Performance Analytics", page_icon="🎓", layout="wide")

st.title("🎓 Student Performance Analytics")
st.caption("Machine learning insights and academic outcome exploration")

if not MODEL_PATH.exists() or not META_PATH.exists():
    st.error("Model files are missing. First run: python student_performance_project.py")
    st.stop()

model = joblib.load(MODEL_PATH)
metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
data_path = ROOT / "data" / "student_performance_cleaned.csv"
df = pd.read_csv(data_path)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Students in dataset", f"{len(df):,}")
c2.metric("Input features", len(metadata["feature_columns"]))
c3.metric("Selected model", metadata["best_model"])
c4.metric("Pass rate", f"{df['pass_fail'].mean()*100:.1f}%")

st.divider()
tab1, tab2, tab3 = st.tabs(["📊 Dataset insights", "🤖 Predict outcome", "📈 Model evaluation"])

with tab1:
    st.subheader("Dataset preview")
    st.dataframe(df.head(20), use_container_width=True)
    left, right = st.columns(2)
    with left:
        st.subheader("Pass / fail distribution")
        st.image(str(REPORTS / "pass_fail_distribution.png"), use_container_width=True)
    with right:
        grade_plot = REPORTS / "final_grade_distribution.png"
        if grade_plot.exists():
            st.subheader("Final grade distribution")
            st.image(str(grade_plot), use_container_width=True)
    st.subheader("Missing values by column")
    missing = df.isna().sum().sort_values(ascending=False)
    st.dataframe(missing[missing > 0].rename("Missing values").to_frame(), use_container_width=True)

with tab2:
    st.subheader("Enter student information")
    st.info("This model excludes final grade G3 and earlier term grades G1/G2 to avoid using grades that may reveal the outcome. Predictions are educational estimates, not definitive judgments.")
    input_data = {}
    columns = st.columns(2)
    for i, feature in enumerate(metadata["feature_columns"]):
        with columns[i % 2]:
            if feature in metadata["numeric_columns"]:
                series = pd.to_numeric(df[feature], errors="coerce").dropna()
                default = float(series.median()) if not series.empty else 0.0
                minimum = float(series.min()) if not series.empty else 0.0
                maximum = float(series.max()) if not series.empty else max(default + 1, 1.0)
                if minimum == maximum:
                    maximum = minimum + 1.0
                input_data[feature] = st.number_input(
                    feature.replace("_", " ").title(),
                    min_value=minimum, max_value=maximum, value=min(max(default, minimum), maximum)
                )
            else:
                options = sorted(df[feature].dropna().astype(str).unique().tolist())
                if not options:
                    options = ["Unknown"]
                input_data[feature] = st.selectbox(feature.replace("_", " ").title(), options)

    if st.button("Predict student outcome", type="primary"):
        input_df = pd.DataFrame([input_data], columns=metadata["feature_columns"])
        prediction = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0, 1])
        if prediction == 1:
            st.success("Model prediction: Likely to pass")
        else:
            st.warning("Model prediction: May need additional academic support")
        st.metric("Estimated pass probability", f"{probability*100:.1f}%")
        st.progress(probability)
        st.caption("Prediction is uncertain and should never be used alone to make decisions about a student.")

with tab3:
    st.subheader("Model comparison")
    comparison = REPORTS / "model_comparison.csv"
    if comparison.exists():
        st.dataframe(pd.read_csv(comparison).style.format({
            "Accuracy": "{:.3f}", "Precision": "{:.3f}", "Recall": "{:.3f}",
            "F1 Score": "{:.3f}", "ROC AUC": "{:.3f}"
        }), use_container_width=True)
    for title, filename in [
        ("Model comparison chart", "model_comparison.png"),
        ("Confusion matrix", "confusion_matrix.png"),
        ("Feature importance", "feature_importance.png")
    ]:
        path = REPORTS / filename
        if path.exists():
            st.subheader(title)
            st.image(str(path), use_container_width=True)
    report_path = REPORTS / "classification_report.txt"
    if report_path.exists():
        with st.expander("Classification report"):
            st.code(report_path.read_text(encoding="utf-8"))

st.divider()
st.caption("Built with Python, Pandas, Scikit-learn, Matplotlib, Seaborn and Streamlit | UCI Student Performance dataset")
