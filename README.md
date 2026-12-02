# 💳 Credit Card Fraud Detection

Machine learning model that detects fraudulent credit card transactions in a **highly imbalanced dataset** (only 0.17% of transactions are fraud).

The final model, **XGBoost with a tuned decision threshold**, catches **72 of 95 frauds** in the test set with only **2 false positives** out of 56,651 legitimate transactions.

| Metric (test set) | Value |
|---|---|
| Precision | **0.973** |
| Recall | **0.758** |
| F1-score | **0.852** |
| AUPRC | **0.834** |
| 5-fold CV AUPRC | 0.852 ± 0.029 |

<p align="center">
  <img src="resultados/matriz_confusao_teste.png" width="45%"/>
  <img src="resultados/tradeoff_limiar.png" width="45%"/>
</p>

---

## 🎯 The problem

Fraud is rare, and that is exactly what makes it hard. In this dataset, a model that labels every transaction as legitimate is **99.8% accurate and catches zero frauds**. So accuracy is useless here: the project focuses on **precision, recall and AUPRC**, and on handling class imbalance without leaking information from the test set.

## 📊 Dataset

[Credit Card Fraud Detection (Kaggle, mlg-ulb)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284,807 transactions made by European cardholders in September 2013, of which 492 are fraud.
Features `V1`–`V28` are PCA components (anonymized by the original authors), plus `Time`, `Amount` and `Class` (1 = fraud).

## 🛠️ Approach

1. **Exploratory analysis**: class distribution, correlations, `Amount`/`Time` distributions
2. **Data preparation**: duplicate removal, stratified 60/20/20 train/validation/test split, scaling fitted on training data only
3. **Model comparison**: Logistic Regression, Random Forest and XGBoost, each with **SMOTE** and with **class weights**, inside `imblearn` pipelines to avoid data leakage
4. **Tuning**: `RandomizedSearchCV` on XGBoost optimizing AUPRC, then a decision threshold chosen by **F2-score** (recall matters more than precision in fraud)
5. **Validation**: feature importance and stratified 5-fold cross-validation to check stability

## 📈 Results

| Model | Precision | Recall | F1 | AUPRC |
|---|---|---|---|---|
| Baseline (always "legitimate") | 0.000 | 0.000 | 0.000 | 0.002 |
| Logistic Regression (class_weight) | 0.051 | 0.874 | 0.096 | 0.692 |
| Random Forest (SMOTE) | 0.913 | 0.768 | 0.834 | 0.810 |
| XGBoost (class_weight) | 0.913 | 0.768 | 0.834 | 0.810 |
| **Tuned XGBoost + threshold 0.73 (final)** | **0.973** | **0.758** | **0.852** | **0.834** |

## ⚖️ Ethics

The dataset is public and already anonymized. Still, fraud models affect real people: a **false positive** blocks a legitimate customer's card, and a **false negative** costs the bank and the customer money. That trade-off guided the threshold choice. 

## 🚀 How to run

```bash
git clone https://github.com/ajprm/credit-card-fraud-detection.git
cd credit-card-fraud-detection
pip install -r requirements.txt
```

1. Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into a `dataset/` folder
2. Run the notebooks in order: `analise_exploratoria_1` → `analise_exploratoria_2` → `preparacao_dados` → `modelagem` (the modeling notebook takes 5–10 minutes)

## 📁 Structure

```
├── notebooks/
│   ├── analise_exploratoria_1.ipynb   # EDA: nulls, duplicates, class imbalance
│   ├── analise_exploratoria_2.ipynb   # EDA: distributions and correlation
│   ├── preparacao_dados.ipynb         # Split, scaling, SMOTE
│   └── modelagem.ipynb                # Modeling, tuning and evaluation
├── resultados/                        # Metrics (.csv) and charts (.png)
└── requirements.txt
```

## 🧰 Stack

Python · Pandas · NumPy · scikit-learn · imbalanced-learn · XGBoost · Matplotlib · Seaborn

---

Originally developed for the Artificial Intelligence course at Universidade Presbiteriana Mackenzie (2026).
