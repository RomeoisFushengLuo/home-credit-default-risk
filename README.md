# Home Credit Default Risk: Leakage-Proof Predictive Pipeline

## Executive Summary
This project implements a robust credit-scoring engine to predict loan default probability. The core focus was transitioning from a high-bias baseline to a high-performance **GPU-accelerated GBDT ensemble** while maintaining strict **model risk management** standards.

## Key Highlights
* **Leakage Prevention:** Utilized `imblearn` pipelines to nest SMOTE and scaling within Stratified K-Fold CV, preventing data contamination.
* **Model Ensemble:** Integrated **CatBoost, XGBoost, and LightGBM** into a Soft-Voting Ensemble.
* **Benchmarking:** Established a **Random Forest baseline**, achieving a **4.7% lift** in AUC through advanced boosting architectures.
* **Interpretability:** Used **SHAP** values to align model drivers with banking economic intuition.

## Performance Results
| Model | CV ROC-AUC | Training Time |
| :--- | :--- | :--- |
| CatBoost | 0.7647 | 221s |
| LightGBM | 0.7425 | 233s |
| XGBoost | 0.7237 | 85s |
| **Random Forest** | **0.7176** | **5370s** |

## How to Run
1. Clone the repo: `git clone ...`
2. Install dependencies: `pip install -r requirements.txt`
3. Run the pipeline: `python src/home_credit_model.py`