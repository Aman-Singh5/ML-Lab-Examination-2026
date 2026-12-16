# Machine Learning Laboratory Examination 2026

**Name:** Aman Singh
**Roll Number:** 26901331  
**Environment:** Python, Jupyter Notebook (Anaconda)  
**Libraries:** NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, KaggleHub

## 1. Project Overview

This repository contains the solutions to three Machine Learning Laboratory Examination tasks. The tasks cover classification, regression, model evaluation, feature engineering, hyperparameter tuning and comparison of machine learning algorithms.

The examination contains three tasks:

| Task | Problem | Algorithm | Marks |
|---|---|---|---:|
| Easy | Red Wine Quality Prediction | Gaussian Naive Bayes | 20 |
| Moderate | Advertising Sales Prediction | CART Regression Tree and OLS | 35 |
| Hard | Heart Disease Prediction | Logistic Regression and Linear SVM | 45 |

Each task is implemented in a separate Jupyter Notebook.

## 2. Repository Structure

```text
26901331/
│
├── easy.ipynb
├── moderate.ipynb
├── hard.ipynb
├── README.md
└── requirements.txt
```

- `easy.ipynb`: Wine quality classification using Gaussian Naive Bayes.
- `moderate.ipynb`: Sales prediction using CART Regression Tree and OLS.
- `hard.ipynb`: Heart disease classification using Logistic Regression and Linear SVM.
- `requirements.txt`: Required Python libraries.
- `README.md`: Project description, methodology and instructions.
- 

## 4. Datasets

The datasets are downloaded programmatically using KaggleHub, except the Advertising dataset, which is loaded from a public CSV source.

| Task | Dataset | Source |
|---|---|---|
| Easy | Red Wine Quality | [Kaggle Dataset](https://www.kaggle.com/datasets/uciml/red-wine-quality-cortez-et-al-2009) |
| Moderate | Advertising | [Advertising CSV Dataset](https://github.com/selva86/datasets/blob/master/Advertising.csv) |
| Hard | Heart Disease | [Kaggle Dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset) |

The datasets are not included in this repository. They are downloaded or loaded when the notebooks are executed.

## 5. Common Methodology and Preprocessing

The following steps are followed across the three experiments wherever applicable:

1. **Data Loading:** Load the datasets using Pandas.
2. **Dataset Inspection:** Check dataset dimensions, column names, data types and descriptive statistics.
3. **Data Cleaning:** Identify duplicate records, missing values and invalid values. Handle them where necessary.
4. **Exploratory Data Analysis (EDA):** Examine distributions, target variables, relationships between features and correlation heatmaps.
5. **Train-Test Split:** Divide the data into 80% training data and 20% testing data using `random_state=42`.
6. **Preprocessing:** Apply appropriate imputation, encoding and scaling where required.
7. **Feature Engineering:** Create additional features when required by the assigned task.
8. **Model Training:** Train the specified machine learning algorithms.
9. **Model Evaluation:** Evaluate performance using appropriate classification or regression metrics.
10. **Interpretation:** Compare model performance and discuss observations and limitations.

For classification tasks, stratification is used where appropriate to maintain class proportions. Model selection and preprocessing are performed using training data only. The test set is kept separate for final evaluation.

## 6. Experiment 1: Wine Quality Prediction (Easy)

### Objective

Predict whether a red wine is of good quality using Gaussian Naive Bayes.

### Dataset

Red Wine Quality dataset.

### Features Used

- Alcohol
- pH
- Density

### Target Variable

A binary target named `good_quality` is created:

- `1`: Wine quality is greater than or equal to 6.
- `0`: Wine quality is less than 6.

### Algorithm

Gaussian Naive Bayes.

### Evaluation Metrics

- Confusion Matrix
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

### Test Results

| Metric | Result |
|---|---:|
| Accuracy | 66.18% |
| Precision | 76.53% |
| Recall | 52.08% |
| F1-score | 61.98% |
| ROC-AUC | 0.7323 |

### Interpretation

The model achieved an accuracy of 66.18% and ROC-AUC of 0.7323, indicating moderate classification performance. Precision was 76.53%, while recall was 52.08%. This means the model was relatively accurate when predicting good-quality wine but missed some actual good-quality samples.

The confusion matrix contained 105 true negatives, 23 false positives, 69 false negatives and 75 true positives.

Only three chemical features were used: alcohol, pH and density. Gaussian Naive Bayes assumes that features are conditionally independent given the class and approximately follow Gaussian distributions within each class. These assumptions may limit its performance.

## 7. Experiment 2: Advertising Sales Prediction (Moderate)

### Objective

Predict product sales based on advertising expenditure using a CART Regression Tree and compare its performance with Ordinary Least Squares (OLS) Linear Regression.

### Dataset

Advertising dataset containing advertising expenditure on TV, radio and newspaper, along with sales.

### Input Features

- TV advertising expenditure
- Radio advertising expenditure
- Newspaper advertising expenditure
- Engineered feature: Radio share of total advertising expenditure

### Target Variable

Sales.

### Models Used

1. CART Regression Tree
2. OLS Linear Regression

A training-mean baseline is also used for comparison.

### Feature Engineering

An additional feature is created to represent the radio share of total advertising expenditure:

`Radio Share = Radio / (TV + Radio + Newspaper)`

This feature represents the proportion of total advertising expenditure allocated to radio.

### Hyperparameter Tuning

The maximum depth (`max_depth`) of the CART Regression Tree is tuned to identify a suitable tree complexity and reduce overfitting.

### Evaluation Metrics

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)
- Actual vs Predicted Sales Plot

### Test Results

| Metric | CART Regression Tree | OLS Regression |
|---|---:|---:|
| MAE | 1.1502 | 1.0158 |
| RMSE | 1.5579 | 1.4924 |
| R² | 0.9231 | 0.9294 |

### Training-Mean Baseline

| Metric | Result |
|---|---:|
| MAE | 4.9625 |
| RMSE | 5.6315 |
| R² | -0.0048 |

### Interpretation

Both CART and OLS performed substantially better than the training-mean baseline. CART achieved an R² score of 0.9231, while OLS achieved 0.9294. OLS also had lower MAE and RMSE, indicating slightly more accurate predictions on the test set.

The CART Regression Tree can capture non-linear relationships by splitting data into decision-based regions, whereas OLS models linear relationships between input features and sales. In this experiment, OLS performed slightly better than CART.

The engineered radio-share feature provides additional information about how advertising expenditure is distributed. The results show that TV, radio and newspaper advertising expenditure contain useful information for predicting sales. However, the findings are limited to the dataset used in this experiment.

## 8. Experiment 3: Heart Disease Prediction (Hard)

### Objective

Predict the presence of heart disease by comparing Logistic Regression and Linear Support Vector Machine (SVM).

### Dataset

Heart Disease dataset.

### Models Used

1. Logistic Regression
2. Linear SVM

### Feature Engineering

An additional feature is created:

`thalach_age_ratio = thalach / age`

This feature represents the relationship between maximum heart rate achieved and the patient's age.

### Preprocessing

- Appropriate encoding of categorical features.
- Handling missing values where required.
- Feature scaling for the machine learning models.
- Stratified train-test split.
- Hyperparameter tuning using `C`.

### Hyperparameter Tuning

The regularization parameter `C` is tuned using stratified 3-fold cross-validation.

The parameter `C` controls the strength of regularization. A smaller value applies stronger regularization, while a larger value applies weaker regularization.

### Evaluation Metrics

- Confusion Matrix
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- False Negatives

### Logistic Regression Results

| Metric | Result |
|---|---:|
| Accuracy | 83.61% |
| Precision | 84.85% |
| Recall | 84.85% |
| F1-score | 84.85% |
| ROC-AUC | 0.8950 |
| False Negatives | 5 |

Confusion Matrix:

```text
[[23  5]
 [ 5 28]]
```

### Linear SVM Results

| Metric | Result |
|---|---:|
| Accuracy | 85.25% |
| Precision | 87.50% |
| Recall | 84.85% |
| F1-score | 86.15% |
| ROC-AUC | 0.8907 |
| False Negatives | 5 |

Confusion Matrix:

```text
[[24  4]
 [ 5 28]]
```

### Interpretation

Both models achieved good classification performance on the test dataset. Linear SVM achieved a slightly higher accuracy of 85.25% and F1-score of 86.15%, compared with Logistic Regression's accuracy of 83.61% and F1-score of 84.85%.

Logistic Regression achieved a slightly higher ROC-AUC of 0.8950 compared with 0.8907 for Linear SVM. Both models produced 5 false negatives, meaning that each missed five actual positive cases.

The models used encoded features and an engineered `thalach/age` feature. The test set contained only 61 observations, so the results should be interpreted with caution. These models are intended for academic prediction and comparison, not for making medical diagnoses.

## 9. Overall Comparison and Conclusion

The three experiments demonstrate different applications of supervised machine learning:

- Gaussian Naive Bayes was used for binary wine quality classification.
- CART Regression Tree and OLS were used for continuous sales prediction.
- Logistic Regression and Linear SVM were compared for heart disease classification.

The results show that model performance depends on the dataset, selected features, preprocessing and algorithm assumptions.

In the wine quality experiment, Gaussian Naive Bayes achieved moderate performance. In the advertising experiment, OLS performed slightly better than CART. In the heart disease experiment, Linear SVM achieved slightly higher accuracy and F1-score, while Logistic Regression achieved a marginally higher ROC-AUC.

Overall, the experiments helped demonstrate data preprocessing, exploratory data analysis, feature engineering, model training, hyperparameter tuning and evaluation of machine learning models.

## 11. Important Notes

- All experiments are implemented in Python using Jupyter Notebook.
- The notebooks should be executed from top to bottom.
- The reported metrics are based on the test results obtained in the notebooks.
- Dataset availability and download access may depend on the source.
- The heart disease models are for educational purposes only and should not be used as medical diagnostic tools.

**End of Submission — Roll Number: 26901331**