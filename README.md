# LIS640 — Employee Attrition Prediction with Deep Learning

![Python](https://img.shields.io/badge/Python-3.x-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)
![License](https://img.shields.io/badge/License-Academic-lightgrey)

Course project for **LIS 640: Introduction to Applied Deep Learning**.  
This project applies deep learning to predict employee attrition using HR analytics data.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Repository Structure](#repository-structure)
- [Milestone 1 — Problem Definition & EDA](#milestone-1--problem-definition--eda)
- [Milestone 2 — Baseline NN & Hyperparameter Optimization](#milestone-2--baseline-nn--hyperparameter-optimization)
- [Dataset](#dataset)
- [Requirements](#requirements)
- [How to Run](#how-to-run)
- [Results](#results)

---

## Project Overview

Employee turnover is costly — it disrupts team cohesion, raises recruitment expenses, and reduces operational efficiency. Traditional HR methods often fail to capture the complex interplay of factors driving attrition.

This project uses deep learning to identify patterns in employee data (performance ratings, job satisfaction, compensation, tenure, etc.) and predict whether an individual is at risk of leaving the company, enabling proactive, data-driven retention strategies.

**Task:** Binary classification — Attrition: Yes / No  
**Dataset:** IBM HR Analytics Employee Attrition Dataset  
**Course:** LIS 640 — Introduction to Applied Deep Learning

---

## Repository Structure

```
LIS640-Attrition/
│
├── HR-Employee-Attrition.csv       # IBM HR Analytics dataset
├── LIS640_Milestone1.ipynb         # Problem definition, EDA, PyTorch Dataset class
├── LIS640_Milestone2.ipynb         # Feedforward NN baseline & Optuna HPO
└── README.md
```

---

## Milestone 1 — Problem Definition & EDA

**Goal:** Define the deep learning problem, identify relevant datasets, and explore the data.

### Steps

1. **Problem Statement**  
   Framed employee attrition prediction as a binary classification task. Argued that deep learning can capture nonlinear relationships among satisfaction scores, compensation, tenure, and performance that traditional methods miss.

2. **Dataset Identification**  
   Three datasets were identified and justified:
   - IBM HR Analytics Employee Attrition (primary)
   - US Macroeconomic Indicators (World Bank) — external labor market context
   - Job Change Prediction for Data Scientists (Kaggle) — candidate-level mobility signals

3. **Exploratory Data Analysis**
   - Summary statistics: sample counts, feature types, value ranges, missing values
   - Visualizations: attrition distribution, income vs. tenure scatter plots, satisfaction score histograms
   - Notable finding: years at company and monthly income do not have a simple linear relationship

4. **PyTorch Dataset Class**
   - Loads data from CSV
   - Normalizes numerical features
   - One-hot encodes categorical features
   - Returns `(features, label)` tensors compatible with `DataLoader`

---

## Milestone 2 — Baseline NN & Hyperparameter Optimization

**Goal:** Train a feedforward neural network baseline and automate hyperparameter search with Optuna.

### Steps

1. **DataLoader Setup**
   - Train / validation / test split
   - Normalization and one-hot encoding applied
   - Binary labels: 1 = attrition, 0 = retention

2. **Feedforward Neural Network**
   - Baseline: fully connected layers with ReLU activations
   - Regularization experiments: Dropout, BatchNorm, early stopping
   - Multiple learning rates compared

3. **Hyperparameter Optimization with Optuna**
   - Training loop wrapped in an Optuna `objective` function
   - Search space: learning rate, number of hidden units, dropout rate
   - Validation set used for evaluation (no data leakage)
   - Pruning enabled to terminate unpromising trials early

4. **Final Training**
   - Best hyperparameters applied to combined train + validation set
   - Final model evaluated on held-out test set

### Results

| Configuration | Test Accuracy |
|---|---|
| Baseline FFNN (no regularization) | ~86% |
| FFNN + Dropout + BatchNorm + Early Stopping | ~86% (more stable) |

> Adding regularization improved training stability and reduced overfitting even when final accuracy was similar. Optuna confirmed that learning rate and hidden unit count are the most sensitive hyperparameters for this dataset.

---

## Dataset

| Dataset | Source | Usage |
|---|---|---|
| IBM HR Analytics Employee Attrition | [Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) | Primary dataset — all milestones |
| US Macroeconomic Indicators | [World Bank](https://databank.worldbank.org/source/world-development-indicators#) | External economic context |
| Job Change Prediction for Data Scientists | [Kaggle](https://www.kaggle.com/datasets/arashnic/hr-analytics-job-change-of-data-scientists) | Candidate-level job mobility signals |

The IBM HR dataset contains 1,470 employee records with 35 features covering demographics, job role, compensation, satisfaction scores, and attrition labels.

---

## Requirements

```bash
pip install torch pytorch-lightning optuna pandas scikit-learn matplotlib seaborn
```

---

## How to Run

```bash
# 1. Clone the repository
git clone https://github.com/your-username/LIS640-Attrition.git
cd LIS640-Attrition

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Jupyter and run notebooks in order
jupyter notebook
# LIS640_Milestone1.ipynb → LIS640_Milestone2.ipynb
```

---

## Results

| Milestone | Model | Test Accuracy |
|---|---|---|
| M2 | FFNN baseline | ~86% |
| M2 | FFNN + Dropout + BatchNorm | ~86% (more stable) |

---

*For academic use only — LIS 640, University of Wisconsin–Madison.*

