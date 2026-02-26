# Home Credit Default Risk - Complete Version (Universal)
# This code is designed to run in various environments (Colab, local, Jupyter, etc.)
# Dataset path is adjusted manually
# Dependencies: pip install pandas numpy matplotlib seaborn sklearn imblearn shap

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import GradientBoostingClassifier, VotingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, auc
import shap
import os
import gc
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.utils.validation")



# Set dataset path flexibly
base_path = "/content/drive/MyDrive/home-credit-default-risk-complete/home-credit-data/"
if not os.path.exists(base_path):
    print(f"Path {base_path} not found. Ensure dataset is available.")
    raise FileNotFoundError("Dataset path invalid.")

# Loading Data
try:
    application_train = pd.read_csv(base_path + 'application_train.csv')
    application_test = pd.read_csv(base_path + 'application_test.csv')
    previous_application = pd.read_csv(base_path + 'previous_application.csv')
    bureau = pd.read_csv(base_path + 'bureau.csv')
    bureau_balance = pd.read_csv(base_path + 'bureau_balance.csv')
    pos_cash_balance = pd.read_csv(base_path + 'POS_CASH_balance.csv')
    installments_payments = pd.read_csv(base_path + 'installments_payments.csv')
    credit_card_balance = pd.read_csv(base_path + 'credit_card_balance.csv')
    print("All datasets loaded successfully.")
except FileNotFoundError as e:
    print(f"Error loading files: {e}. Ensure all CSV files are in {base_path}.")
    raise

dataframes = [application_train, application_test, previous_application, bureau, bureau_balance, pos_cash_balance, installments_payments, credit_card_balance]
dataframe_names = ['application_train', 'application_test', 'previous_application', 'bureau', 'bureau_balance', 'pos_cash_balance', 'installments_payments', 'credit_card_balance']

# Initial Data Exploration
for name, df in zip(dataframe_names, dataframes):
    print(f"--- {name} ---")
    print("Number of rows and columns:", df.shape)
    print("Variable names:", df.columns.tolist())
    print(df.head())
    print("\n")

#  Checking Missing Values and Handling Duplicates
for name, df in zip(dataframe_names, dataframes):
    print(f"--- Missing value analysis for {name} ---")
    missing_values = df.isnull().sum()
    missing_values = missing_values[missing_values > 0]
    missing_percentage = (missing_values / len(df)) * 100
    missing_info = pd.DataFrame({'Missing Count': missing_values, 'Missing Percentage (%)': missing_percentage})
    missing_info = missing_info.sort_values(by='Missing Percentage (%)', ascending=False)
    print(missing_info)
    print("\n")

    # Remove duplicates
    initial_rows = len(df)
    df.drop_duplicates(inplace=True)
    print(f"Duplicates removed for {name}: {initial_rows - len(df)} rows dropped.")

# Check for Orphan Foreign Keys
print("--- Checking for orphan foreign keys ---")
for df_name in ['previous_application', 'bureau', 'pos_cash_balance', 'installments_payments', 'credit_card_balance']:
    df = globals()[df_name]
    orphan_sk_id_curr = df[~df['SK_ID_CURR'].isin(application_train['SK_ID_CURR'])]['SK_ID_CURR'].nunique()
    print(f"Number of orphan SK_ID_CURR in {df_name}: {orphan_sk_id_curr}")
for df_name in ['pos_cash_balance', 'installments_payments', 'credit_card_balance']:
    df = globals()[df_name]
    orphan_sk_id_prev = df[~df['SK_ID_PREV'].isin(previous_application['SK_ID_PREV'])]['SK_ID_PREV'].nunique()
    print(f"Number of orphan SK_ID_PREV in {df_name}: {orphan_sk_id_prev}")
print("Proposed: Keep orphans for now.")

# Merging Datasets
bureau_balance_agg = bureau_balance.groupby('SK_ID_BUREAU').agg(
    MONTHS_BALANCE_MEAN=('MONTHS_BALANCE', 'mean'),
    STATUS_COUNT=('STATUS', 'nunique')
).reset_index()
bureau_merged = bureau.merge(bureau_balance_agg, on='SK_ID_BUREAU', how='left')
bureau_agg = bureau_merged.groupby('SK_ID_CURR').mean(numeric_only=True).reset_index()

application_train_merged = application_train.merge(bureau_agg, on='SK_ID_CURR', how='left')
application_test_merged = application_test.merge(bureau_agg, on='SK_ID_CURR', how='left')

pos_cash_agg = pos_cash_balance.groupby('SK_ID_PREV').agg(
    MONTHS_BALANCE_MEAN=('MONTHS_BALANCE', 'mean'),
    CNT_INSTALMENT_MEAN=('CNT_INSTALMENT', 'mean'),
    CNT_INSTALMENT_FUTURE_MEAN=('CNT_INSTALMENT_FUTURE', 'mean'),
    SK_DPD_MEAN=('SK_DPD', 'mean'),
    SK_DPD_DEF_MEAN=('SK_DPD_DEF', 'mean'),
    NAME_CONTRACT_STATUS_UNIQUE=('NAME_CONTRACT_STATUS', 'nunique')
).reset_index()

installments_agg = installments_payments.groupby('SK_ID_PREV').agg(
    NUM_INSTALMENT_VERSION_MEAN=('NUM_INSTALMENT_VERSION', 'mean'),
    NUM_INSTALMENT_NUMBER_MEAN=('NUM_INSTALMENT_NUMBER', 'mean'),
    DAYS_INSTALMENT_MEAN=('DAYS_INSTALMENT', 'mean'),
    DAYS_ENTRY_PAYMENT_MEAN=('DAYS_ENTRY_PAYMENT', 'mean'),
    AMT_INSTALMENT_MEAN=('AMT_INSTALMENT', 'mean'),
    AMT_PAYMENT_MEAN=('AMT_PAYMENT', 'mean')
).reset_index()

credit_card_agg = credit_card_balance.groupby('SK_ID_PREV').agg(
    MONTHS_BALANCE_MEAN=('MONTHS_BALANCE', 'mean'),
    AMT_BALANCE_MEAN=('AMT_BALANCE', 'mean'),
    AMT_CREDIT_LIMIT_ACTUAL_MEAN=('AMT_CREDIT_LIMIT_ACTUAL', 'mean'),
    AMT_DRAWINGS_ATM_CURRENT_MEAN=('AMT_DRAWINGS_ATM_CURRENT', 'mean'),
    AMT_DRAWINGS_CURRENT_MEAN=('AMT_DRAWINGS_CURRENT', 'mean'),
    AMT_DRAWINGS_OTHER_CURRENT_MEAN=('AMT_DRAWINGS_OTHER_CURRENT', 'mean'),
    AMT_DRAWINGS_POS_CURRENT_MEAN=('AMT_DRAWINGS_POS_CURRENT', 'mean'),
    AMT_INST_MIN_REGULARITY_MEAN=('AMT_INST_MIN_REGULARITY', 'mean'),
    AMT_PAYMENT_CURRENT_MEAN=('AMT_PAYMENT_CURRENT', 'mean'),
    AMT_PAYMENT_TOTAL_CURRENT_MEAN=('AMT_PAYMENT_TOTAL_CURRENT', 'mean'),
    AMT_RECEIVABLE_PRINCIPAL_MEAN=('AMT_RECEIVABLE_PRINCIPAL', 'mean'),
    AMT_RECIVABLE_MEAN=('AMT_RECIVABLE', 'mean'),
    AMT_TOTAL_RECEIVABLE_MEAN=('AMT_TOTAL_RECEIVABLE', 'mean'),
    CNT_DRAWINGS_ATM_CURRENT_MEAN=('CNT_DRAWINGS_ATM_CURRENT', 'mean'),
    CNT_DRAWINGS_CURRENT_MEAN=('CNT_DRAWINGS_CURRENT', 'mean'),
    CNT_DRAWINGS_OTHER_CURRENT_MEAN=('CNT_DRAWINGS_OTHER_CURRENT', 'mean'),
    CNT_DRAWINGS_POS_CURRENT_MEAN=('CNT_DRAWINGS_POS_CURRENT', 'mean'),
    CNT_INSTALMENT_MATURE_CUM_MEAN=('CNT_INSTALMENT_MATURE_CUM', 'mean'),
    NAME_CONTRACT_STATUS_UNIQUE=('NAME_CONTRACT_STATUS', 'nunique')
).reset_index()

previous_application_merged = previous_application.merge(pos_cash_agg, on='SK_ID_PREV', how='left')
previous_application_merged = previous_application_merged.merge(installments_agg, on='SK_ID_PREV', how='left')
previous_application_merged = previous_application_merged.merge(credit_card_agg, on='SK_ID_PREV', how='left')
previous_application_agg = previous_application_merged.groupby('SK_ID_CURR').mean(numeric_only=True).reset_index()

application_train_merged = application_train_merged.merge(previous_application_agg, on='SK_ID_CURR', how='left')
application_test_merged = application_test_merged.merge(previous_application_agg, on='SK_ID_CURR', how='left')

# Checkpoint: Save merged dataframes
application_train_merged.to_csv(base_path + 'application_train_merged.csv', index=False)
application_test_merged.to_csv(base_path + 'application_test_merged.csv', index=False)
print("Merged dataframes saved.")

# Handling Missing Values
application_train_merged = application_train_merged.replace([np.inf, -np.inf], np.nan).fillna(0)
application_test_merged = application_test_merged.replace([np.inf, -np.inf], np.nan).fillna(0)

# Drop Irrelevant Columns
id_columns_to_drop = ['SK_ID_BUREAU', 'SK_ID_PREV']
for col in id_columns_to_drop:
    if col in application_train_merged.columns:
        application_train_merged.drop(col, axis=1, inplace=True)
    if col in application_test_merged.columns:
        application_test_merged.drop(col, axis=1, inplace=True)

# Handle Outliers (IQR Capping)
def cap_outliers_iqr(df, column, lower_quantile=0.01, upper_quantile=0.99):
    Q1 = df[column].quantile(lower_quantile)
    Q3 = df[column].quantile(upper_quantile)
    df[column] = df[column].clip(lower=Q1, upper=Q3)

numerical_cols_train = application_train_merged.select_dtypes(include=['float64', 'int64']).columns.tolist()
exclude_cols = ['SK_ID_CURR', 'TARGET']
numerical_cols_train = [col for col in numerical_cols_train if col not in exclude_cols]
for col in numerical_cols_train:
    if application_train_merged[col].std() != 0:
        cap_outliers_iqr(application_train_merged, col)

numerical_cols_test = application_test_merged.select_dtypes(include=['float64', 'int64']).columns.tolist()
exclude_cols = ['SK_ID_CURR']
numerical_cols_test = [col for col in numerical_cols_test if col not in exclude_cols]
for col in numerical_cols_test:
    if application_test_merged[col].std() != 0:
        cap_outliers_iqr(application_test_merged, col)


numerical_cols_train = [col for col in numerical_cols_train if col in application_train_merged.columns]
numerical_cols_test = [col for col in numerical_cols_test if col in application_test_merged.columns]

# Feature Engineering: One-Hot Encoding
categorical_cols_train = application_train_merged.select_dtypes(include='object').columns
categorical_cols_test = application_test_merged.select_dtypes(include='object').columns
application_train_merged = pd.get_dummies(application_train_merged, columns=categorical_cols_train, dummy_na=False)
application_test_merged = pd.get_dummies(application_test_merged, columns=categorical_cols_test, dummy_na=False)
application_train_merged, application_test_merged = application_train_merged.align(
    application_test_merged, join='left', axis=1, fill_value=0
)

# Create New Numerical Features
epsilon = 1e-6
for df in [application_train_merged, application_test_merged]:
    df['INCOME_CREDIT_RATIO'] = df['AMT_INCOME_TOTAL'] / (df['AMT_CREDIT_x'] + epsilon)
    df['ANNUITY_INCOME_RATIO'] = df['AMT_ANNUITY_x'] / (df['AMT_INCOME_TOTAL'] + epsilon)
    df['CREDIT_GOODS_PRICE_RATIO'] = df['AMT_CREDIT_x'] / (df['AMT_GOODS_PRICE_x'] + epsilon)
    df['DAYS_EMPLOYED_PER_BIRTH'] = df['DAYS_EMPLOYED'] / (df['DAYS_BIRTH'] + epsilon)  # Fixed: Use df's own columns
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Checkpoint: Save featured dataframes
application_train_merged.to_csv(base_path + 'application_train_featured.csv', index=False)
application_test_merged.to_csv(base_path + 'application_test_featured.csv', index=False)
print("Featured dataframes saved.")

# Feature Importance (Random Forest)
X = application_train_merged.drop(['SK_ID_CURR', 'TARGET'], axis=1)
y = application_train_merged['TARGET']
X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=4)
model.fit(X, y)
feature_importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
top_n_features = 50
selected_features = feature_importances.head(top_n_features).index.tolist()

# Plot Feature Importances
plt.figure(figsize=(10, 8))
feature_importances.head(15).plot(kind='barh')
plt.title('Top 15 Feature Importances (Random Forest)')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.gca().invert_yaxis()
plt.show()

# ================================= #
# =======Training Process========== #
# ================================= #

import lightgbm as lgb
import xgboost as xgb
from tqdm import tqdm 
import time
from catboost import CatBoostClassifier
from sklearn.impute import SimpleImputer

# --- 1. Data Preparation ---
# Replace inf with NaN to prevent model crashes
X_clean = X[selected_features].replace([np.inf, -np.inf], np.nan)

# Split into Training and a "Clean" Hold-out set for final evaluation
X_train_full, X_test_holdout, y_train_full, y_test_holdout = train_test_split(
    X_clean, y, test_size=0.2, random_state=42, stratify=y
)

# --- 2. Hyperparameter Search Spaces ---
param_distributions = {
    "LGBM": {
        "classifier__n_estimators": [100, 300, 500],
        "classifier__learning_rate": [0.01, 0.05, 0.1],
        "classifier__num_leaves": [31, 48, 64],
        "classifier__importance_type": ['gain']
    },
    "XGB": {
        "classifier__n_estimators": [100, 300, 500],
        "classifier__max_depth": [3, 6, 9],
        "classifier__learning_rate": [0.01, 0.05, 0.1]
    },
    "CatBoost": {
        "classifier__iterations": [100, 300, 500],
        "classifier__depth": [4, 6, 8],
        "classifier__learning_rate": [0.01, 0.05, 0.1]
    }
}

# --- 3. Pipeline & Optimization Factory ---
def get_pipeline(estimator, use_smote=True):
    steps = [
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ]
    if use_smote:
        steps.append(('smote', SMOTE(random_state=42)))
    steps.append(('classifier', estimator))
    return ImbPipeline(steps)

results_report = {}
best_estimators = {}
models_to_train = {
    "LGBM": lgb.LGBMClassifier(
        random_state=42,
        device="gpu",
        gpu_platform_id=0,
        gpu_device_id=0,
        verbosity=-1
    ),
    "XGB": xgb.XGBClassifier(
        random_state=42,
        tree_method="hist",
        device="cuda",
        eval_metric="logloss",
    ),
    "CatBoost": CatBoostClassifier(
        random_state=42,
        task_type="CPU", # to avoid VRAM explosion
        auto_class_weights='Balanced',
        verbose=0
    )
}

# Add a random forest algorithm
models_to_train["RF"] = RandomForestClassifier(
    random_state=42, 
    n_jobs=-1,      # Use all CPU cores
    class_weight='balanced' # Helps with the 8% default imbalance
)
param_distributions["RF"] = {
    "classifier__n_estimators": [100, 200, 300],
    "classifier__max_depth": [10, 15],
    "classifier__min_samples_split": [2, 5, 10],
    "classifier__max_features": ['sqrt', 'log2']
}

pbar = tqdm(models_to_train.items(), desc="Total Progress")

print("Starting RandomizedSearchCV for each model with Leakage Protection...")

for name, model in pbar:
    pbar.set_description(f"Optimizing {name}")
    use_smote= (name != "CatBoost")
    pipeline = get_pipeline(model, use_smote=use_smote)
    
    rs = RandomizedSearchCV(
        pipeline,
        param_distributions[name],
        n_iter=3,
        cv=3, 
        scoring='roc_auc',
        random_state=42,
        n_jobs=1,
        error_score='raise',
        verbose=0
    )
    
    start_time = time.time()
    rs.fit(X_train_full, y_train_full)
    end_time = time.time()
    
    best_estimators[name] = rs.best_estimator_
    results_report[name] = rs.best_score_
    tqdm.write(f"Done {name}! Best CV AUC: {rs.best_score_:.4f} (Time: {end_time - start_time:.2f}s)")
    del rs
    gc.collect()
    
    try:
        import cupy as cp 
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:  
        pass

print("\nAll models optimized.")

# --- 4. Ensemble Construction (Soft Voting) ---
print("\nBuilding Final Ensemble (Soft Voting)...")
voting_clf = VotingClassifier(
    estimators=[(name, best_estimators[name]) for name in best_estimators],
    voting='soft'
)

# Fit the ensemble on the full training set
voting_clf.fit(X_train_full, y_train_full)

# Evaluate on the Hold-out set
y_pred_proba = voting_clf.predict_proba(X_test_holdout)[:, 1]
ensemble_auc = roc_auc_score(y_test_holdout, y_pred_proba)

print(f"\n--- Final Ensemble Hold-out AUC: {ensemble_auc:.4f} ---")

# --- 5. Feature Importance Comparison Visualization ---

plt.figure(figsize=(20, 7))

for i, (name, pipe) in enumerate(best_estimators.items(), 1):
    plt.subplot(1, 3, i)
    model = pipe.named_steps['classifier']
    
    if name == "CatBoost":
        importances = model.get_feature_importance()
    else:
        importances = model.feature_importances_
        
    feat_imp = pd.Series(importances, index=selected_features).sort_values(ascending=False).head(15)
    
    sns.barplot(
    x=feat_imp.values, 
    y=feat_imp.index, 
    hue=feat_imp.index, # Assign hue to index
    palette="viridis", 
    legend=False        # Disable legend to keep it clean
    )
    plt.title(f'{name} Top 15 Features')
    plt.xlabel('Importance Score')

plt.tight_layout()
plt.show()

# --- 6. Final ROC Curve ---
fpr, tpr, _ = roc_curve(y_test_holdout, y_pred_proba)
plt.figure(figsize=(10, 8))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'Ensemble (AUC = {ensemble_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Final Integrated Model ROC Curve')
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.show()

# --- 7. Generate Submission for Test Data ---
X_test_final = application_test_merged.reindex(columns=selected_features, fill_value=0)
X_test_final = X_test_final.replace([np.inf, -np.inf], np.nan)
test_predictions = voting_clf.predict_proba(X_test_final)[:, 1]

submission = pd.DataFrame({
    'SK_ID_CURR': application_test_merged['SK_ID_CURR'],
    'TARGET': test_predictions
})
submission.to_csv(base_path + 'final_ensemble_submission.csv', index=False)
print(f"Submission saved to {base_path}final_ensemble_submission.csv")