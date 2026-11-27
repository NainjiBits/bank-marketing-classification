# Bank Marketing Subscription Classification

**GitHub Repository:** https://github.com/NainjiBits/bank-marketing-classification

## 1. Problem Statement

Build and compare five supervised classification models to predict whether a client subscribed to a Portuguese bank term deposit (`y`: yes/no).

## 2. Dataset Description

- **Dataset:** UCI Bank Marketing (`bank-full.csv`), dataset ID 222
- **Official page:** https://archive.ics.uci.edu/dataset/222/bank+marketing
- **DOI:** https://doi.org/10.24432/C5K306
- **Original records:** 45,211
- **Original input features:** 16
- **Features used for modelling:** 15
- **Target:** `y`

The dataset contains numerical and categorical client and campaign information. The `duration` feature is intentionally excluded because call duration is only known after a call and could cause target leakage for a prediction made before the call.

The official UCI archive is downloaded on first execution; internet access is required for that initial download.

## 3. Data Preprocessing

1. Treat `unknown` category values as missing.
2. Identify and remove duplicate records.
3. Impute numerical missing values using the median.
4. Impute categorical missing values using the most frequent value.
5. Apply One-Hot Encoding to categorical features.
6. Apply StandardScaler to numerical features.
7. Use a stratified 80:20 train-test split.
8. Use random seed 42.

Preprocessing is implemented inside scikit-learn pipelines so transformers are fitted on training data only.

## 4. Machine Learning Models

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbors (KNN)
4. Gaussian Naive Bayes
5. Random Forest

## 5. Evaluation Metrics

All models are evaluated on the same test set using Accuracy, ROC-AUC, Precision, Recall, F1-score and Matthews Correlation Coefficient (MCC).

Because the target classes are imbalanced, accuracy alone is not sufficient to select the best model.

## 6. Model Comparison Results

The following results were obtained from execution in the BITS Virtual Lab.

| Model | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.8610 | 0.7871 | 0.4223 | 0.5113 | 0.4626 | 0.3859 |
| Gaussian Naive Bayes | 0.8466 | 0.7340 | 0.3689 | 0.4376 | 0.4003 | 0.3146 |
| Decision Tree | 0.7744 | 0.7341 | 0.2752 | 0.5681 | 0.3708 | 0.2777 |
| Logistic Regression | 0.7622 | 0.7518 | 0.2681 | 0.5964 | 0.3699 | 0.2788 |
| K-Nearest Neighbors | 0.8904 | 0.7184 | 0.6136 | 0.1711 | 0.2676 | 0.2837 |

## 7. Results and Observations

### Best overall model: Random Forest

Random Forest achieved the highest F1-score (0.4626), AUC (0.7871) and MCC (0.3859), providing the best overall balance between precision and recall among the evaluated models.

### Highest recall: Logistic Regression

Logistic Regression achieved the highest recall (0.5964), identifying the largest proportion of actual positive subscribers.

### Highest accuracy and precision: K-Nearest Neighbors

KNN achieved the highest accuracy (0.8904) and precision (0.6136), but its recall was only 0.1711. It therefore missed many actual positive subscribers. This illustrates why accuracy alone is not reliable for this imbalanced classification problem.

### Class imbalance

The dataset contains substantially more negative than positive subscription examples. Recall, F1-score, AUC and MCC therefore provide important information beyond accuracy.

## 8. Visualizations

The `reports/` directory contains:
- `class_distribution.png` — target class distribution
- `metrics_comparison.png` — comparison across six metrics
- `roc_curves.png` — ROC curves for the five classifiers
- `confusion_matrices.png` — confusion matrices for the five classifiers

## 9. Final Conclusion

Based on the BITS Virtual Lab evaluation, Random Forest is the preferred overall model because it achieved the highest F1-score, AUC and MCC.

Logistic Regression may be preferable when identifying as many potential subscribers as possible is the primary objective because it achieved the highest recall. KNN achieved the highest accuracy and precision, but its low recall makes it less suitable for this imbalanced classification task.

The final model choice should depend on the business objective and the relative costs of false-positive and false-negative predictions.

Decision Tree: Achieved a recall of 0.5681, identifying a relatively large proportion of actual positive subscribers. However, its precision of 0.2752 and F1-score of 0.3708 indicate a higher number of false positives.

Gaussian Naive Bayes: Achieved an accuracy of 0.8466 and F1-score of 0.4003. It provides a more balanced precision-recall trade-off than KNN, although its overall performance is below Random Forest.
## 10. Project Structure

```text
bank-marketing-classification/
├── data/
│   └── bank-full.csv
├── model/
│   ├── decision_tree.joblib
│   ├── gaussian_naive_bayes.joblib
│   ├── knn.joblib
│   ├── logistic_regression.joblib
│   └── random_forest.joblib
├── notebooks/
│   └── analysis.ipynb
├── reports/
│   ├── confusion_matrices.png
│   ├── metrics_comparison.png
│   ├── model_metrics.csv
│   ├── roc_curves.png
│   └── run_summary.json
├── src/
│   └── run_analysis.py
├── test_data.csv
├── requirements.txt
└── README.md
```

## 11. Installation and Execution

### Clone the repository

```bash
git clone https://github.com/NainjiBits/bank-marketing-classification.git
cd bank-marketing-classification
```

### Create and activate a virtual environment

```bash
python -m venv .venv
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Run the analysis script

```bash
python src/run_analysis.py
```

The script downloads the dataset if it is not already available, preprocesses the data, trains all five models, evaluates them and saves the generated outputs.

### Run the Jupyter notebook

Open `notebooks/analysis.ipynb` and execute the cells in order.

## 12. Generated Outputs

| Output | Description |
|---|---|
| `test_data.csv` | Held-out test partition used for evaluation |
| `model/*.joblib` | Saved trained model pipelines |
| `reports/model_metrics.csv` | Model comparison results |
| `reports/class_distribution.png` | Target class distribution |
| `reports/metrics_comparison.png` | Evaluation metric comparison |
| `reports/roc_curves.png` | ROC curves |
| `reports/confusion_matrices.png` | Confusion matrices |
| `reports/run_summary.json` | Execution summary |

## 13. Reproducibility and Academic Integrity

- A fixed random seed of 42 is used.
- All models use the same stratified train-test split.
- Preprocessing is fitted on training data only.
- The `duration` feature is excluded to avoid target leakage.
- Six complementary evaluation metrics are reported.
- Results may vary slightly with software versions or execution environments.

Review the implementation and ensure you can explain preprocessing, stratification, leakage prevention, evaluation metrics and model trade-offs.

## 14. Limitations

- The target variable is imbalanced.
- Model performance depends on the classification threshold.
- Customer behaviour may vary across campaigns and time periods.
- Evaluation uses a single stratified train-test split.
- Cross-validation and threshold optimization could provide further insights.

## 15. Dataset Citation

Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing*. UCI Machine Learning Repository.

https://doi.org/10.24432/C5K306

Dataset license: Creative Commons Attribution 4.0 International (CC BY 4.0).
