# KNN Heart Disease Prediction

A project-based learning notebook that teaches the K-Nearest Neighbors algorithm from the ground up through a real-world medical diagnosis problem — predicting the presence of heart disease using the UCI Cleveland dataset.

---

## Overview

This notebook is structured as a complete end-to-end machine learning pipeline. It walks through theory, data exploration, preprocessing, model building, hyperparameter tuning, and evaluation — with detailed explanations at every step. The goal is to not just build a working model but to understand *why* each decision is made.

**Dataset:** UCI Cleveland Heart Disease Dataset — 303 patients, 14 clinical features  
**Algorithm:** K-Nearest Neighbors (KNN) Classifier  
**Best Model Accuracy:** ~87% (tuned via GridSearchCV)

---

## What This Notebook Covers

### 1. KNN Theory
- What KNN is and how it classifies new data points
- Euclidean, Manhattan, and Chebyshev distance metrics
- The bias-variance tradeoff and how K controls it
- Why KNN is called a "lazy learner"

### 2. Exploratory Data Analysis
- Target class distribution and class balance check
- Histograms of continuous features split by class
- Full correlation heatmap across all 14 features
- Categorical feature vs. target bar plots
- Box plots for outlier detection

### 3. Data Preprocessing
- Train-test split with stratification
- StandardScaler normalization — why it is non-negotiable for distance-based models
- Preventing data leakage by fitting only on training data

### 4. Model Building and Hyperparameter Tuning
- Baseline KNN with default K=5
- Elbow method: testing K from 1 to 30 on train and test accuracy
- 10-Fold Cross-Validation for robust K selection
- GridSearchCV over K values, distance metrics, and weighting strategies

### 5. Evaluation
- Confusion matrix with TP/TN/FP/FN breakdown
- Classification report (Precision, Recall, F1-Score)
- ROC curve and AUC score
- Discussion of why Recall matters more than Accuracy in medical diagnosis

### 6. Advanced Analysis
- Permutation-based feature importance (KNN does not have native importance scores)
- Distance metric comparison: Euclidean vs. Manhattan vs. Chebyshev
- Side-by-side benchmark against Logistic Regression and Decision Tree

### 7. Inference
- Interactive cell for entering new patient data and getting a live prediction

---

## Dataset Features

| Feature | Description | Type |
|---|---|---|
| `age` | Age in years | Continuous |
| `sex` | 1 = Male, 0 = Female | Binary |
| `cp` | Chest pain type (0–3) | Categorical |
| `trestbps` | Resting blood pressure (mm Hg) | Continuous |
| `chol` | Serum cholesterol (mg/dl) | Continuous |
| `fbs` | Fasting blood sugar > 120 mg/dl | Binary |
| `restecg` | Resting ECG results (0–2) | Categorical |
| `thalach` | Maximum heart rate achieved | Continuous |
| `exang` | Exercise-induced angina | Binary |
| `oldpeak` | ST depression induced by exercise | Continuous |
| `slope` | Slope of peak exercise ST segment | Categorical |
| `ca` | Number of major vessels colored by fluoroscopy | Categorical |
| `thal` | Thalassemia type | Categorical |
| `target` | 1 = Heart disease present, 0 = Absent | Binary |

---

## Tech Stack

- Python 3.x
- pandas
- NumPy
- scikit-learn
- Matplotlib
- Seaborn

---

## Getting Started

**Clone the repository**

```bash
git clone https://github.com/Nipunchugh10/KNN Based Heart Disease Prediction Model.git
cd KNN Based Heart Disease Prediction Model
```

**Install dependencies**

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

**Run the notebook**

```bash
jupyter notebook KNN_Heart_Disease_Prediction.ipynb
```

The dataset is loaded automatically from a public URL inside the notebook — no manual download required.

---

## Key Results

| Model | Test Accuracy | CV Mean Accuracy |
|---|---|---|
| KNN (K=5, default) | ~82% | — |
| KNN (tuned via CV) | ~85% | ~83% |
| KNN (GridSearchCV) | ~87% | ~85% |
| Logistic Regression | ~85% | ~84% |
| Decision Tree | ~80% | ~79% |

Top predictive features identified via permutation importance: `cp` (chest pain type), `thalach` (max heart rate), `exang` (exercise angina), `oldpeak` (ST depression).

---

## Project Structure

```
KNN-Heart-Disease-Prediction/
|-- KNN_Heart_Disease_Prediction.ipynb   # Main notebook
|-- README.md
```

---

## Author

**Nipun Chugh**  
GitHub: [Nipunchugh10](https://github.com/Nipunchugh10)

---

## License

Dataset sourced from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/45/heart+disease) under the CC BY 4.0 license.
