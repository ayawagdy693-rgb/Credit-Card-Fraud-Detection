# Credit Card Fraud Detection

A machine learning project for detecting fraudulent credit card transactions using and comparing six classification models on a stratified sample of anonymized transaction data.

## Training Project

This project was completed as a **team-based final project during the NTI Machine Learning Training Program**, as part of a collaborative team effort.

## Project Overview

Credit card fraud detection is a challenging classification problem because fraudulent transactions are rare compared with normal transactions. In this project, the focus is not only on overall accuracy, but also on **fraud-class precision, fraud-class recall, and ROC-AUC**.

The project compares six machine learning classifiers:

- Support Vector Classifier (SVC)
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Extra Trees

The best overall performer was **Extra Trees**, achieving a test accuracy of **99.6%**, fraud precision of **97.9%**, fraud recall of **88.0%**, and ROC-AUC of **97.3%**.

## Dataset

The project uses the `creditcard.csv` dataset and works with a stratified sample of:

- **15,000 transactions**
- **14,550 normal transactions (97%)**
- **450 fraudulent transactions (3%)**
- **31 original columns**
- No missing values after data investigation
- Duplicate rows were removed before modeling

The dataset contains:

- `Time` — seconds elapsed since the first transaction
- `Amount` — transaction amount
- `V1`–`V28` — anonymized PCA-transformed features
- `Class` — target variable (`0` = Normal, `1` = Fraud)

> **Note:** The full `creditcard.csv` dataset is not included in this repository. The notebook expects the dataset to be available in the working directory when it is executed.

## Data Preparation

The preprocessing workflow includes:

1. Sampling 15,000 transactions with a fixed 3% fraud ratio.
2. Removing duplicate rows and checking for missing values.
3. Removing six weakly correlated components:
   - `V13`
   - `V15`
   - `V22`
   - `V23`
   - `V25`
   - `V26`
4. Splitting the data into **75% training** and **25% testing** sets using `random_state=42`.
5. Detecting outliers in the `Amount` feature using the IQR method.
6. Capping `Amount` outliers using IQR-based fences.
7. Standardizing `Time` and `Amount` using `StandardScaler`.

## Machine Learning Models

### 1. Support Vector Classifier (SVC)

The final SVC configuration used:

- Kernel: `sigmoid`
- `C = 0.1`
- Degree: `2`
- `random_state = 42`
- `probability = True`

`GridSearchCV` was also used to search over kernel, `C`, and degree values.

### 2. Logistic Regression

Used as a simple linear classification baseline for the fraud/non-fraud classification task.

### 3. K-Nearest Neighbors

Configured with:

- `n_neighbors = 2`
- `weights = "distance"`

### 4. Decision Tree

Configured with:

- `random_state = 42`

### 5. Random Forest

Configured with:

- `n_estimators = 100`
- `random_state = 42`

### 6. Extra Trees

Configured with:

- `n_estimators = 150`
- `random_state = 42`

## Model Evaluation

Because the dataset is imbalanced, accuracy alone is not sufficient. The project evaluates:

- **Accuracy**
- **Precision (Fraud)**
- **Recall (Fraud)**
- **F1-Score (Fraud)**
- **ROC-AUC**
- Train vs. test accuracy to identify overfitting

### Results

| Model | Test Accuracy | Precision (Fraud) | Recall (Fraud) | ROC-AUC |
|---|---:|---:|---:|---:|
| Extra Trees | 99.60% | 97.94% | 87.96% | **97.31%** |
| Random Forest | 99.60% | 97.94% | 87.96% | 96.97% |
| Logistic Regression | 99.49% | 97.85% | 84.26% | 95.93% |
| Decision Tree | 98.91% | 77.24% | 87.96% | 93.60% |
| KNN | 95.81% | 24.21% | 21.30% | 60.77% |
| SVC | 97.12% | 0.00% | 0.00% | 53.22% |

## Best Model: Extra Trees

Extra Trees achieved the strongest overall balance among the evaluated models:

- **Test Accuracy:** 99.60%
- **Fraud Precision:** 97.94%
- **Fraud Recall:** 87.96%
- **ROC-AUC:** 97.31%
- **Number of Trees:** 150

The model showed only a small train-test accuracy gap.

The project also examines feature importance from the tree-based models. The strongest predictive signals highlighted in the project include:

- `V14`
- `V10`
- `V4`
- `V12`

## Visualizations

The notebook includes visual analysis and model evaluation plots, including:

- Data distributions and class distribution
- Correlation analysis
- Outlier analysis for `Amount`
- ROC curves for individual models
- ROC curve comparison across all models
- Confusion matrices for all six models
- Feature importance plots for tree-based models
- Model performance comparison

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Project Files

- `Final_Project (3).ipynb` — complete machine learning workflow
- `Credit_Card_Fraud_Detection.pptx` — project presentation

## Key Takeaways

1. **Accuracy can be misleading** for imbalanced fraud detection problems. SVC achieved about 97% accuracy but detected none of the fraud cases in the test set.
2. **Ensemble tree methods performed best**, with Random Forest and Extra Trees achieving the strongest overall results.
3. **KNN and Decision Tree showed stronger overfitting signals**, reaching 100% training accuracy while performing worse on the test set.
4. **Extra Trees achieved the highest ROC-AUC (97.31%)** and provided the best overall balance among the evaluated models.
5. **V14, V10, V4, and V12** were among the strongest predictive features in the tree-based models.
