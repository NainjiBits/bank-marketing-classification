# Bank Marketing Subscription Classification

## 1. Problem Statement

The objective of this project is to build and compare five supervised machine learning classification algorithms to predict whether a client will subscribe to a Portuguese bank term deposit.

The target variable is `y`, which has two possible values:

- `yes`: The client subscribed to a term deposit.
- `no`: The client did not subscribe.

The project compares five classification models using multiple evaluation metrics to identify the most suitable model for this imbalanced classification problem.

## 2. Dataset Description

- **Dataset:** Bank Marketing (`bank-full.csv`)
- **Source:** UCI Machine Learning Repository
- **Dataset ID:** 222
- **Official URL:** https://archive.ics.uci.edu/dataset/222/bank+marketing
- **DOI:** https://doi.org/10.24432/C5K306
- **Original records:** 45,211
- **Original input features:** 16
- **Target variable:** `y`

The dataset contains information about bank clients, their previous campaign interactions and other campaign-related attributes.

It includes both numerical and categorical features.

### Feature Selection and Data Leakage

The `duration` feature is intentionally excluded from model training.

Call duration is only known after a call has taken place. Since the objective is to predict subscription before or during a campaign interaction, including this feature could introduce data leakage and produce unrealistic results.

Therefore, the models use the remaining 15 input features.

The project downloads the official UCI dataset archive during the first execution. Internet access is required for the initial download. The downloaded dataset is stored in `data/bank-full.csv`.

## 3. Dataset Preprocessing

The following preprocessing steps are performed:

1. **Missing Values:** Values represented as `unknown` are treated as missing.
2. **Duplicate Removal:** Duplicate records are identified and removed.
3. **Numerical Features:** Missing values are handled using median imputation.
4. **Categorical Features:** Missing values are handled using most-frequent imputation.
5. **Categorical Encoding:** One-Hot Encoding is applied to categorical features.
6. **Feature Scaling:** StandardScaler is applied to numerical features.
7. **Train-Test Split:** The dataset is divided into 80% training and 20% testing data using stratified sampling.
8. **Reproducibility:** Random seed 42 is used.

All preprocessing transformations are implemented inside scikit-learn pipelines. This ensures that preprocessing parameters are learned from training data only, preventing information leakage from the test set.

## 4. Machine Learning Models

Five supervised classification algorithms are implemented and evaluated.

### 4.1 Logistic Regression

Logistic Regression is a linear classification algorithm that estimates the probability of a client subscribing to a term deposit.

### 4.2 Decision Tree Classifier

Decision Tree learns decision rules from the input features and uses them to classify customers into subscription categories.

### 4.3 K-Nearest Neighbors (KNN)

KNN classifies a customer based on the labels of its nearest neighboring observations.

### 4.4 Gaussian Naive Bayes

Gaussian Naive Bayes is a probabilistic classification algorithm based on Bayes' theorem and the assumption of conditional independence between features.

### 4.5 Random Forest

Random Forest is an ensemble learning algorithm that combines multiple decision trees to improve predictive performance and reduce overfitting.

## 5. Evaluation Metrics

All five models are evaluated using the same test dataset and six evaluation metrics.

| Metric | Purpose |
|---|---|
| Accuracy | Measures the overall proportion of correct predictions. |
| AUC | Measures the model's ability to distinguish between positive and negative classes. |
| Precision | Measures how many predicted positive cases are actually positive. |
| Recall | Measures how many actual positive cases are correctly identified. |
| F1-score | Harmonic mean of precision and recall. |
| MCC | Measures the quality of binary classifications while considering all four confusion matrix outcomes. |

Since the dataset contains imbalanced target classes, accuracy alone is not sufficient to determine the best-performing model.

## 6. Model Comparison Results

All five models were evaluated using the same stratified 80:20 train-test split with random seed 42.

The following table contains the results obtained from the local notebook execution.

| Model | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.8603 | 0.7875 | 0.4204 | 0.5113 | 0.4614 | 0.3845 |
| Gaussian Naive Bayes | 0.8466 | 0.7339 | 0.3689 | 0.4376 | 0.4003 | 0.3146 |
| Decision Tree | 0.7744 | 0.7341 | 0.2752 | 0.5681 | 0.3708 | 0.2777 |
| Logistic Regression | 0.7622 | 0.7518 | 0.2681 | 0.5964 | 0.3699 | 0.2788 |
| K-Nearest Neighbors | 0.8904 | 0.7184 | 0.6136 | 0.1711 | 0.2676 | 0.2837 |

## 7. Results and Observations

### Best Overall Model: Random Forest

Random Forest achieved:

- F1-score: 0.4614
- AUC: 0.7875
- MCC: 0.3845

It provides the best overall balance between precision and recall among the evaluated models and achieved the highest F1-score, AUC and MCC.

### Highest Recall: Logistic Regression

Logistic Regression achieved the highest recall of 0.5964.

This means it identified the largest proportion of actual positive subscribers among the five evaluated models. It may be useful when missing potential subscribers is considered costly.

### Highest Accuracy: K-Nearest Neighbors

KNN achieved the highest accuracy of 0.8904 and precision of 0.6136.

However, its recall was only 0.1711. This indicates that it missed a substantial proportion of actual positive subscribers.

Therefore, the highest accuracy does not necessarily indicate the best model for an imbalanced classification problem.

### Class Imbalance

The dataset contains substantially more negative subscription examples than positive subscription examples.

This imbalance affects model evaluation and makes metrics such as Recall, F1-score, AUC and MCC particularly important.

## 8. Visualizations

The project generates the following visualizations to support model evaluation:

1. **Class Distribution:** Shows the distribution of positive and negative target classes.
2. **Model Metrics Comparison:** Compares all five models across the six evaluation metrics.
3. **ROC Curve Comparison:** Compares the classification performance of models at different decision thresholds.
4. **Confusion Matrices:** Shows true positives, true negatives, false positives and false negatives for each model.

All generated visualizations are stored in the `reports/` directory.

## 9. Final Conclusion

Based on the evaluation results, Random Forest is the preferred overall model because it achieved the highest F1-score, AUC and MCC.

Logistic Regression may be considered when identifying as many potential subscribers as possible is the primary objective because it achieved the highest recall.

KNN achieved the highest accuracy, but its low recall makes it less suitable for this particular imbalanced classification task.

The final model selection should depend on the business objective and the relative costs of false-positive and false-negative predictions.

## 10. Project Structure

```text
bank_marketing_classification_project/
│
├── data/
│   └── bank-full.csv
│
├── model/
│   ├── logistic_regression.joblib
│   ├── decision_tree.joblib
│   ├── knn.joblib
│   ├── gaussian_nb.joblib
│   └── random_forest.joblib
│
├── notebooks/
│   └── assignment_walkthrough.ipynb
│
├── reports/
│   ├── class_distribution.png
│   ├── metrics_comparison.png
│   ├── roc_curves.png
│   ├── confusion_matrices.png
│   ├── model_metrics.csv
│   └── run_summary.json
│
├── src/
│   └── run_analysis.py
│
├── test_data.csv
├── requirements.txt
└── README.md
```

## 11. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd bank_marketing_classification_project
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with the actual repository URL.

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**macOS/Linux**

```bash
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Run the Python Script

```bash
python src/run_analysis.py
```

The script downloads the dataset if it is not already available, performs preprocessing, trains all five models, evaluates them and saves the generated outputs.

### Step 5: Run the Jupyter Notebook

Open:

```text
notebooks/assignment_walkthrough.ipynb
```

Execute the notebook cells in order to explore the dataset, preprocessing steps, individual models, evaluation metrics, visualizations and final observations.

## 12. Generated Outputs

After successful execution, the project generates:

| Output | Description |
|---|---|
| `test_data.csv` | Held-out test dataset used for evaluation. |
| `model/*.joblib` | Saved trained machine learning pipelines. |
| `reports/model_metrics.csv` | Model comparison results. |
| `reports/class_distribution.png` | Target class distribution. |
| `reports/metrics_comparison.png` | Comparison of evaluation metrics. |
| `reports/roc_curves.png` | ROC curves for all models. |
| `reports/confusion_matrices.png` | Confusion matrices for all models. |
| `reports/run_summary.json` | Execution summary and model results. |

## 13. Reproducibility and Academic Integrity

- A fixed random seed of 42 is used for reproducibility.
- All models use the same stratified train-test split.
- Preprocessing is fitted on training data only.
- The `duration` feature is excluded to avoid target leakage.
- Model performance is evaluated using six complementary metrics.
- Results may vary slightly with different software versions or execution environments.

The project should be reviewed and executed independently. The implementation, preprocessing decisions, evaluation metrics and observations should be understood and explained by the student.

## 14. Limitations

- The target variable is imbalanced.
- Model performance depends on the selected classification threshold.
- Customer behaviour may differ across campaigns and time periods.
- Evaluation is based on a single stratified train-test split.
- Further evaluation using cross-validation and threshold optimization could provide additional insights.

## 15. Dataset Citation

Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing*. UCI Machine Learning Repository.

https://doi.org/10.24432/C5K306

The dataset is distributed under the Creative Commons Attribution 4.0 International (CC BY 4.0) license.