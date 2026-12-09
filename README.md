# Student Performance Analytics & Prediction

An end-to-end Data Science portfolio project using the UCI Student Performance dataset.

## Features
- Dataset loading and cleaning
- Exploratory data analysis (EDA)
- Train/test split with stratification
- Logistic Regression, Decision Tree and Random Forest comparison
- Accuracy, precision, recall, F1 and ROC-AUC evaluation
- Confusion matrix and permutation feature importance
- Saved preprocessing + model pipeline
- Streamlit dashboard for dataset exploration and predictions

## Dataset
UCI Student Performance dataset, fetched with `ucimlrepo` (dataset ID 320).

Target definition: `Pass = G3 >= 10`, otherwise `Fail`.

The final grade (`G3`) is excluded from predictors. Earlier period grades (`G1`, `G2`) are also not used, to avoid target leakage and make the prediction scenario more meaningful.

## Setup

```bash
pip install -r requirements.txt
python student_performance_project.py
streamlit run app.py
```

The first run downloads the dataset and generates `data/`, `models/`, and `reports/`.

## Generated outputs
- `data/student_performance_cleaned.csv`
- `models/best_student_performance_model.joblib`
- `models/metadata.json`
- `reports/model_comparison.csv`
- `reports/classification_report.txt`
- `reports/pass_fail_distribution.png`
- `reports/final_grade_distribution.png`
- `reports/model_comparison.png`
- `reports/confusion_matrix.png`
- `reports/feature_importance.png`
- `reports/sample_predictions.csv`

## Limitations and responsible use
This is an educational portfolio project. A model trained on historical student records can reflect dataset-specific patterns and bias. Predictions are uncertain and should not be used as the sole basis for decisions about individual students.

## Author
## Author

**Ananthika**  
Computer Science and Engineering Student

- GitHub: https://github.com/Anan-J24
- Project Repository: https://github.com/Anan-J24/Student-Performance-Analytics

