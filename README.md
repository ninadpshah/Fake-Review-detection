# Fake Review Detection Using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A comparative study of **16 machine learning classifiers** for detecting fake reviews on Amazon and Yelp, achieving up to **90.2% accuracy** on Amazon data and **89.7% accuracy** on Yelp data through engineered features including sentiment analysis, readability scoring, and behavioral signals.

---

## Table of Contents

- [Overview](#overview)
- [Key Results](#key-results)
- [Datasets](#datasets)
- [Feature Engineering](#feature-engineering)
- [Models Evaluated](#models-evaluated)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Methodology](#methodology)
- [Skills Demonstrated](#skills-demonstrated)

---

## Overview

Online reviews move purchasing decisions, which makes them worth faking and therefore worth detecting. This project benchmarks 16 classifiers on two real-world datasets (Amazon and Yelp) to separate genuine reviews from fraudulent ones, and compares what the two datasets reward: raw text features on Amazon, engineered behavioural and readability signals on Yelp.

The pipeline covers the full data science workflow:

1. **Exploratory Data Analysis** -- distribution analysis, correlation matrices, word clouds
2. **Feature Engineering** -- sentiment scores (VADER), readability metrics (Flesch Reading Ease), behavioral features
3. **Model Training & Comparison** -- 15-16 classifiers including ensemble methods and gradient boosting
4. **Evaluation & Visualization** -- ROC curves, confusion matrices, precision-recall curves, calibration plots

---

## Key Results

### Amazon Dataset -- Text-Based Classification

| Rank | Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|------|-------|----------|-----------|--------|----------|---------|
| 1 | **Logistic Regression** | **90.21%** | 0.902 | 0.902 | 0.902 | 0.968 |
| 2 | SGD Classifier | 89.85% | 0.899 | 0.898 | 0.898 | -- |
| 3 | Extra Trees | 89.35% | 0.896 | 0.894 | 0.893 | 0.966 |
| 4 | CatBoost | 89.09% | 0.891 | 0.891 | 0.891 | 0.962 |
| 5 | LightGBM | 88.46% | 0.885 | 0.885 | 0.885 | 0.958 |

### Yelp Dataset -- Behavioral Feature Classification

| Rank | Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|------|-------|----------|-----------|--------|----------|---------|
| 1 | **LinearSVC** | **89.70%** | 0.897 | 1.000 | 0.946 | -- |
| 2 | Random Forest | 89.65% | 0.901 | 0.994 | 0.945 | 0.764 |
| 3 | LightGBM | 89.58% | 0.900 | 0.995 | 0.945 | 0.764 |
| 4 | AdaBoost | 89.58% | 0.900 | 0.994 | 0.945 | 0.765 |
| 5 | CatBoost | 89.15% | 0.898 | 0.992 | 0.943 | 0.771 |

---

## Datasets

### Amazon Fake Reviews Dataset
- **Size:** ~40,000 reviews
- **Features:** `category`, `rating`, `text_` (review text), `label`
- **Class balance:** Approximately balanced (50/50 fake vs. genuine)
- **Source:** [Kaggle - Fake Reviews Dataset](https://www.kaggle.com/datasets)

### Yelp Fake Reviews Dataset
- **Size:** 20,000 reviews
- **Features:** 15 columns including user behavior, product metadata, and review text
- **Class balance:** Imbalanced (~89.6% genuine, ~10.4% fake)
- **Source:** Academic research dataset

---

## Feature Engineering

### Text Features (Amazon)
- **Bag-of-Words** via `CountVectorizer` for text representation
- **Sentiment polarity** using NLTK VADER compound scores
- **Text length** distribution analysis

### Behavioral & Linguistic Features (Yelp)

| Feature | Description |
|---------|-------------|
| `RATING` | Individual review rating (1-5) |
| `AVERAGE_RATING` | Product's average rating |
| `TOTAL_PRODUCT_REVIEWS` | Number of reviews for the product |
| `REVIEW_LENGTH` | Character count of the review |
| `SAME_DATE_MULTIPLE_REVIEWS` | Whether the user posted multiple reviews on the same day |
| `READABILITY_FRE` | Flesch Reading Ease score |
| `AVERAGE_USER_REVIEW_LENGTH` | Average length of all reviews by the user |
| `TOTAL_USER_REVIEWS` | Total number of reviews by the user |
| `SENTIMENT_SCORE` | VADER compound sentiment score |

---

## Models Evaluated

**Classical ML:**
Logistic Regression, Ridge Classifier, SGD Classifier, Multinomial Naive Bayes, Bernoulli Naive Bayes, K-Nearest Neighbors, SVM (LinearSVC, SVC)

**Tree-Based:**
Decision Tree, Extra Tree, Random Forest, Extra Trees

**Ensemble & Boosting:**
AdaBoost, Bagging, XGBoost, LightGBM, CatBoost

Each model is evaluated with: **Accuracy, Precision, Recall, F1 Score, ROC AUC**

Visualizations generated per model: **ROC Curve, Confusion Matrix, Precision-Recall Curve, Calibration Curve**

---

## Project Structure

```
Fake-Review-detection/
|
|-- Amazon_Fake_Reviews_Traditional.ipynb   # ML pipeline for Amazon reviews (15 models)
|-- Data_Visualization_Amazon.ipynb         # EDA & visualizations for Amazon dataset
|-- Yelp_Fake_Reviews.ipynb                 # Full pipeline for Yelp reviews (16 models)
|-- DM_Final_Report.pdf                     # Detailed project report
|-- requirements.txt                        # Python dependencies
|-- README.md
```

---

## Getting Started

### Prerequisites

- Python 3.8+
- Jupyter Notebook or Google Colab

### Installation

```bash
git clone https://github.com/ninadpshah/Fake-Review-detection.git
cd Fake-Review-detection
pip install -r requirements.txt
```

### Running the Notebooks

The notebooks are designed to run in **Google Colab** with data loaded from Google Drive. To run locally:

1. Download the datasets and place them in a `data/` directory
2. Update the file paths in each notebook to point to your local data
3. Launch Jupyter and open any notebook:

```bash
jupyter notebook
```

---

## Methodology

```
Raw Data --> Data Cleaning --> EDA & Visualization --> Feature Engineering
    --> Train/Test Split (80/20) --> Model Training (16 classifiers)
    --> Evaluation (Accuracy, Precision, Recall, F1, ROC AUC)
    --> Visualization (ROC, Confusion Matrix, PR Curve, Calibration)
```

### Amazon Pipeline
1. Load and encode labels
2. Vectorize review text using `CountVectorizer`
3. Train 15 classifiers on text features
4. Evaluate and compare all models

### Yelp Pipeline
1. Load data, map labels, drop irrelevant columns
2. Compute sentiment scores (VADER) and readability (Flesch Reading Ease)
3. Preprocess text (lowercase, remove special characters, tokenize)
4. Scale features with `MinMaxScaler`
5. Train 16 classifiers on 9 engineered features
6. Evaluate with ROC curves, confusion matrices, and per-metric comparisons

---

## Skills Demonstrated

| Area | Details |
|------|---------|
| **Machine Learning** | Classification, model selection, hyperparameter comparison across 16 algorithms |
| **NLP** | Sentiment analysis (VADER), text preprocessing, tokenization, bag-of-words, word clouds |
| **Data Analysis** | EDA, feature engineering, correlation analysis, statistical profiling |
| **Data Visualization** | matplotlib, seaborn -- ROC curves, confusion matrices, heatmaps, word clouds, radial charts |
| **Python** | pandas, NumPy, scikit-learn, XGBoost, LightGBM, CatBoost, NLTK, textstat |
| **Evaluation** | ROC AUC, precision-recall tradeoffs, calibration analysis, multi-metric benchmarking |

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
