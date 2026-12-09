# Student Performance Analytics & Prediction

End-to-end Student Performance Prediction and Analytics using Python, Scikit-learn and Streamlit.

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

**Ananthika**  
Computer Science and Engineering Student

- GitHub: https://github.com/Anan-J24
- Project Repository: https://github.com/Anan-J24/Student-Performance-Analytics

<img width="1878" height="890" alt="image" src="https://github.com/user-attachments/assets/0874812f-8c7a-4543-aaca-55bf0e30d0c8" />
<img width="1804" height="843" alt="image" src="https://github.com/user-attachments/assets/97d088ce-10db-4b97-adb4-dca79ef3a598" />
<img width="1769" height="842" alt="image" src="https://github.com/user-attachments/assets/6ef06078-9548-43fb-a1c1-bd60d2ca06f6" />
<img width="1833" height="900" alt="image" src="https://github.com/user-attachments/assets/b36be54f-76c8-4647-be0e-5f2ede57c34c" />
<img width="1771" height="585" alt="image" src="https://github.com/user-attachments/assets/9376d3c0-5bed-48af-9944-6cff69053352" />

