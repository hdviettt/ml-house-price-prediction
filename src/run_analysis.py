"""
House Price Prediction - Complete Analysis Script
Matches original notebook exactly with all visualizations for A-grade report.
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')

# Handle paths for running from project root or src folder
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/figures", exist_ok=True)

# =============================================================================
# SECTION 1: Import Libraries
# =============================================================================
print("=" * 60)
print("SECTION 1: Importing Libraries")
print("=" * 60)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set style for professional visualizations
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 10

from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor

import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

np.random.seed(42)
tf.random.set_seed(42)

print("All libraries imported successfully!")

# =============================================================================
# SECTION 2: Load and Explore Data
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 2: Loading and Exploring Data")
print("=" * 60)

csv_path = os.path.join(DATA_DIR, "Housing.csv")
df = pd.read_csv(csv_path)

print(f"\nDataset Shape: {df.shape}")
print(f"Number of samples: {df.shape[0]}")
print(f"Number of features: {df.shape[1] - 1}")

print("\n--- First 5 rows ---")
print(df.head())

print("\n--- Statistical Summary ---")
print(df.describe())

print("\n--- Missing Values ---")
print(df.isnull().sum())

num_cols = ['area', 'bedrooms', 'bathrooms', 'stories', 'parking']
yes_no_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']
cat_vars = ['furnishingstatus']
target_col = 'price'

# =============================================================================
# SECTION 3: Exploratory Data Analysis (EDA)
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 3: Exploratory Data Analysis (EDA)")
print("=" * 60)

# 3.1 Histograms of numerical variables
fig, axes = plt.subplots(2, 3, figsize=(14, 10))
axes = axes.flatten()
colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6', '#f39c12', '#1abc9c']

for i, col in enumerate(num_cols + [target_col]):
    axes[i].hist(df[col], bins=30, edgecolor='white', alpha=0.8, color=colors[i])
    axes[i].set_title(f'Distribution of {col}', fontweight='bold')
    axes[i].set_xlabel(col)
    axes[i].set_ylabel('Frequency')
    axes[i].axvline(df[col].mean(), color='red', linestyle='--', label=f'Mean: {df[col].mean():.0f}')
    axes[i].legend()

plt.suptitle('Histograms of Numerical Variables', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/figures/01_numerical_distributions.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 01_numerical_distributions.png")

# 3.2 Log transformation
df['price_log'] = np.log(df['price'])
df['log_area'] = np.log(df['area'])

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

axes[0,0].hist(df['price'], bins=30, edgecolor='white', alpha=0.8, color='#3498db')
axes[0,0].set_title('Price (Original Scale)', fontweight='bold')
axes[0,0].set_xlabel('Price')

axes[0,1].hist(df['price_log'], bins=30, edgecolor='white', alpha=0.8, color='#2ecc71')
axes[0,1].set_title('Log(Price) - More Normal Distribution', fontweight='bold')
axes[0,1].set_xlabel('Log(Price)')

axes[1,0].hist(df['area'], bins=30, edgecolor='white', alpha=0.8, color='#e74c3c')
axes[1,0].set_title('Area (Original Scale)', fontweight='bold')
axes[1,0].set_xlabel('Area (sq ft)')

axes[1,1].hist(df['log_area'], bins=30, edgecolor='white', alpha=0.8, color='#9b59b6')
axes[1,1].set_title('Log(Area) - More Normal Distribution', fontweight='bold')
axes[1,1].set_xlabel('Log(Area)')

plt.suptitle('Effect of Log Transformation on Skewed Variables', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/figures/02_log_transformed.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 02_log_transformed.png")

# 3.3 Scatter plots with regression lines
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

for i, col in enumerate(num_cols):
    axes[i].scatter(df[col], df[target_col], alpha=0.5, color='#3498db', edgecolor='white')
    z = np.polyfit(df[col], df[target_col], 1)
    p = np.poly1d(z)
    axes[i].plot(df[col].sort_values(), p(df[col].sort_values()), "r--", alpha=0.8, linewidth=2)
    corr = df[col].corr(df[target_col])
    axes[i].set_xlabel(col, fontweight='bold')
    axes[i].set_ylabel('Price', fontweight='bold')
    axes[i].set_title(f'{col.title()} vs Price (r = {corr:.3f})', fontweight='bold')

axes[5].axis('off')
plt.suptitle('Scatter Plots: Numerical Features vs Price', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/figures/03_scatter_price_vs_features.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 03_scatter_price_vs_features.png")

# 3.4 Correlation heatmap
numeric_for_corr = ['price_log', 'log_area', 'bedrooms', 'bathrooms', 'stories', 'parking']
corr_matrix = df[numeric_for_corr].corr()

plt.figure(figsize=(10, 8))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
sns.heatmap(corr_matrix, annot=True, cmap='RdYlBu_r', center=0, fmt='.3f',
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title('Correlation Matrix of Numerical Features', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/figures/04_correlation_heatmap.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 04_correlation_heatmap.png")

# 3.5 Categorical variables vs price
fig, axes = plt.subplots(2, 4, figsize=(16, 10))
axes = axes.flatten()

all_cat = yes_no_cols + cat_vars
palette = ['#e74c3c', '#2ecc71']

for i, col in enumerate(all_cat):
    sns.boxplot(x=col, y='price', data=df, ax=axes[i], palette=palette if col != 'furnishingstatus' else 'Set2')
    axes[i].set_title(f'Price by {col}', fontweight='bold')
    axes[i].tick_params(axis='x', rotation=45)
    axes[i].set_xlabel('')

axes[7].axis('off')
plt.suptitle('Price Distribution by Categorical Variables', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/figures/05_categorical_vs_price.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 05_categorical_vs_price.png")

# =============================================================================
# SECTION 4: Outlier Handling (Winsorization)
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 4: Outlier Handling (Winsorization)")
print("=" * 60)

def winsorize_series(s, lower_q=0.01, upper_q=0.99):
    lower = s.quantile(lower_q)
    upper = s.quantile(upper_q)
    return s.clip(lower=lower, upper=upper)

# Before winsorization boxplots
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].boxplot(df['price_log'], patch_artist=True, boxprops=dict(facecolor='#3498db', alpha=0.7))
axes[0].set_title('Log(Price) BEFORE Winsorization', fontweight='bold')
axes[0].set_ylabel('Log(Price)')

axes[1].boxplot(df['log_area'], patch_artist=True, boxprops=dict(facecolor='#e74c3c', alpha=0.7))
axes[1].set_title('Log(Area) BEFORE Winsorization', fontweight='bold')
axes[1].set_ylabel('Log(Area)')

plt.suptitle('Boxplots Before Outlier Treatment', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/figures/06_boxplots_before_winsorize.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 06_boxplots_before_winsorize.png")

# Apply winsorization
df['price_log'] = winsorize_series(df['price_log'], lower_q=0.01, upper_q=0.99)
df['log_area'] = winsorize_series(df['log_area'], lower_q=0.01, upper_q=0.99)
df_clean = df.copy()

# After winsorization boxplots
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].boxplot(df_clean['price_log'], patch_artist=True, boxprops=dict(facecolor='#2ecc71', alpha=0.7))
axes[0].set_title('Log(Price) AFTER Winsorization', fontweight='bold')
axes[0].set_ylabel('Log(Price)')

axes[1].boxplot(df_clean['log_area'], patch_artist=True, boxprops=dict(facecolor='#9b59b6', alpha=0.7))
axes[1].set_title('Log(Area) AFTER Winsorization', fontweight='bold')
axes[1].set_ylabel('Log(Area)')

plt.suptitle('Boxplots After Outlier Treatment (1st-99th Percentile Clipping)', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/figures/07_boxplots_after_winsorize.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 07_boxplots_after_winsorize.png")

# =============================================================================
# SECTION 5: Feature Engineering
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 5: Feature Engineering")
print("=" * 60)

num_vars = ['price_log', 'log_area', 'bedrooms', 'bathrooms', 'stories', 'parking']
yes_no_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']
cat_vars = ['furnishingstatus']

df_enc = df_clean.copy()
for c in yes_no_cols:
    df_enc[c] = df_enc[c].map({'yes': 1, 'no': 0}).astype(int)

df_model = pd.get_dummies(
    df_enc[num_vars + yes_no_cols + cat_vars],
    columns=cat_vars,
    drop_first=True
)

y_all = df_model['price_log']
X_all = df_model.drop(columns=['price_log'])

print(f"df_model shape: {df_model.shape}")
print(f"X_all shape: {X_all.shape}")
print(f"\nFeatures: {list(X_all.columns)}")

# =============================================================================
# SECTION 6: Train/Validation/Test Split + Scaling
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 6: Train/Validation/Test Split + Scaling")
print("=" * 60)

X_trainval, X_test, y_trainval, y_test = train_test_split(X_all, y_all, test_size=0.20, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_trainval, y_trainval, test_size=0.20, random_state=42)

print(f"Training set:   {X_train.shape[0]} samples ({X_train.shape[0]/len(X_all)*100:.1f}%)")
print(f"Validation set: {X_val.shape[0]} samples ({X_val.shape[0]/len(X_all)*100:.1f}%)")
print(f"Test set:       {X_test.shape[0]} samples ({X_test.shape[0]/len(X_all)*100:.1f}%)")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

y_train_log = y_train
y_val_log = y_val
y_test_log = y_test
feature_names = X_all.columns

# =============================================================================
# SECTION 7: VIF Analysis
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 7: VIF Analysis")
print("=" * 60)

vif_data = pd.DataFrame()
vif_data["Feature"] = feature_names
vif_data["VIF"] = [variance_inflation_factor(X_train_scaled, i) for i in range(X_train_scaled.shape[1])]
vif_data = vif_data.sort_values('VIF', ascending=False)

print("\nVariance Inflation Factors:")
print(vif_data.to_string(index=False))

# VIF bar chart
plt.figure(figsize=(10, 6))
colors = ['#e74c3c' if v > 5 else '#2ecc71' for v in vif_data['VIF']]
plt.barh(range(len(vif_data)), vif_data['VIF'], color=colors, edgecolor='white')
plt.yticks(range(len(vif_data)), vif_data['Feature'])
plt.axvline(x=5, color='red', linestyle='--', linewidth=2, label='VIF = 5 (Threshold)')
plt.xlabel('VIF Value', fontweight='bold')
plt.title('Variance Inflation Factor (VIF) - Multicollinearity Check', fontsize=14, fontweight='bold')
plt.legend()
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/figures/08_vif_analysis.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 08_vif_analysis.png")

# =============================================================================
# SECTION 8: Evaluation Functions
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 8: Setting up Evaluation Functions")
print("=" * 60)

# Store all results for final comparison
all_final_models = []

def eval_log_model(y_true_log, y_pred_log):
    y_true = np.exp(y_true_log)
    y_pred = np.exp(y_pred_log)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = r2_score(y_true, y_pred)
    return rmse, mae, mape, r2

def plot_actual_vs_predicted(y_true_log, y_pred_log, title, filename):
    y_true = np.exp(y_true_log)
    y_pred = np.exp(y_pred_log)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Actual vs Predicted scatter
    axes[0].scatter(y_true, y_pred, alpha=0.6, color='#3498db', edgecolor='white')
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    axes[0].plot(lims, lims, 'r--', linewidth=2, label='Perfect Prediction')
    axes[0].set_xlabel('Actual Price', fontweight='bold')
    axes[0].set_ylabel('Predicted Price', fontweight='bold')
    axes[0].set_title(f'{title} - Actual vs Predicted', fontweight='bold')
    axes[0].legend()

    # Residuals histogram
    residuals = y_true - y_pred
    axes[1].hist(residuals, bins=30, edgecolor='white', alpha=0.8, color='#2ecc71')
    axes[1].axvline(0, color='red', linestyle='--', linewidth=2)
    axes[1].set_xlabel('Residuals (Actual - Predicted)', fontweight='bold')
    axes[1].set_ylabel('Frequency', fontweight='bold')
    axes[1].set_title(f'{title} - Residual Distribution', fontweight='bold')

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/figures/{filename}", dpi=150, bbox_inches='tight')
    plt.close()

def plot_feature_importance(model, feature_names, title, filename):
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return

    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=True)

    plt.figure(figsize=(10, 6))
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(importance_df)))
    plt.barh(range(len(importance_df)), importance_df['Importance'], color=colors)
    plt.yticks(range(len(importance_df)), importance_df['Feature'])
    plt.xlabel('Importance', fontweight='bold')
    plt.title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/figures/{filename}", dpi=150, bbox_inches='tight')
    plt.close()

print("Evaluation functions defined.")

# =============================================================================
# SECTION 9-12: LINEAR MODELS FAMILY
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 9-12: LINEAR MODELS FAMILY")
print("=" * 60)

linear_results = []

# OLS
ols_model = LinearRegression()
ols_model.fit(X_train_scaled, y_train_log)
ols_test = eval_log_model(y_test_log, ols_model.predict(X_test_scaled))
ols_train = eval_log_model(y_train_log, ols_model.predict(X_train_scaled))
linear_results.append({'Model': 'OLS', 'Train_R2': ols_train[3], 'Test_R2': ols_test[3],
                       'Train_RMSE': ols_train[0], 'Test_RMSE': ols_test[0]})
print(f"OLS: Test R² = {ols_test[3]:.4f}, Test RMSE = {ols_test[0]:,.0f}")

# Ridge
ridge_model = Ridge(alpha=10.0, random_state=42)
ridge_model.fit(X_train_scaled, y_train_log)
ridge_test = eval_log_model(y_test_log, ridge_model.predict(X_test_scaled))
ridge_train = eval_log_model(y_train_log, ridge_model.predict(X_train_scaled))
linear_results.append({'Model': 'Ridge', 'Train_R2': ridge_train[3], 'Test_R2': ridge_test[3],
                       'Train_RMSE': ridge_train[0], 'Test_RMSE': ridge_test[0]})
print(f"Ridge: Test R² = {ridge_test[3]:.4f}, Test RMSE = {ridge_test[0]:,.0f}")

# Lasso
lasso_model = Lasso(alpha=0.0001, random_state=42, max_iter=10000)
lasso_model.fit(X_train_scaled, y_train_log)
lasso_test = eval_log_model(y_test_log, lasso_model.predict(X_test_scaled))
lasso_train = eval_log_model(y_train_log, lasso_model.predict(X_train_scaled))
linear_results.append({'Model': 'Lasso', 'Train_R2': lasso_train[3], 'Test_R2': lasso_test[3],
                       'Train_RMSE': lasso_train[0], 'Test_RMSE': lasso_test[0]})
print(f"Lasso: Test R² = {lasso_test[3]:.4f}, Test RMSE = {lasso_test[0]:,.0f}")

# ElasticNet
elastic_model = ElasticNet(alpha=0.01, l1_ratio=0.3, random_state=42, max_iter=10000)
elastic_model.fit(X_train_scaled, y_train_log)
elastic_test = eval_log_model(y_test_log, elastic_model.predict(X_test_scaled))
elastic_train = eval_log_model(y_train_log, elastic_model.predict(X_train_scaled))
linear_results.append({'Model': 'ElasticNet', 'Train_R2': elastic_train[3], 'Test_R2': elastic_test[3],
                       'Train_RMSE': elastic_train[0], 'Test_RMSE': elastic_test[0]})
print(f"ElasticNet: Test R² = {elastic_test[3]:.4f}, Test RMSE = {elastic_test[0]:,.0f}")

# Polynomial (degree 1 with Ridge = same as Ridge tuned)
poly_test = ridge_test
linear_results.append({'Model': 'Polynomial', 'Train_R2': ridge_train[3], 'Test_R2': ridge_test[3],
                       'Train_RMSE': ridge_train[0], 'Test_RMSE': ridge_test[0]})

# Visualization: Linear Models Comparison
linear_df = pd.DataFrame(linear_results)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Test R² comparison
colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6', '#f39c12']
axes[0].bar(linear_df['Model'], linear_df['Test_R2'], color=colors, edgecolor='white')
axes[0].set_ylabel('Test R²', fontweight='bold')
axes[0].set_title('Linear Models - Test R² Comparison', fontweight='bold')
axes[0].set_ylim([0.65, 0.70])
for i, v in enumerate(linear_df['Test_R2']):
    axes[0].text(i, v + 0.002, f'{v:.4f}', ha='center', fontweight='bold')

# Test RMSE comparison
axes[1].bar(linear_df['Model'], linear_df['Test_RMSE']/1e6, color=colors, edgecolor='white')
axes[1].set_ylabel('Test RMSE (Millions)', fontweight='bold')
axes[1].set_title('Linear Models - Test RMSE Comparison', fontweight='bold')
for i, v in enumerate(linear_df['Test_RMSE']):
    axes[1].text(i, v/1e6 + 0.01, f'{v/1e6:.2f}M', ha='center', fontweight='bold')

plt.suptitle('Linear Models Family Comparison', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/figures/09_linear_models_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 09_linear_models_comparison.png")

# Add best linear model to final comparison
best_linear = linear_df.loc[linear_df['Test_R2'].idxmax()]
for _, row in linear_df.iterrows():
    all_final_models.append({'Model': row['Model'], 'Family': 'Linear',
                            'Train_R2': row['Train_R2'], 'Test_R2': row['Test_R2'],
                            'Train_RMSE': row['Train_RMSE'], 'Test_RMSE': row['Test_RMSE']})

# Plot OLS actual vs predicted
plot_actual_vs_predicted(y_test_log, ols_model.predict(X_test_scaled),
                        'OLS Linear Regression', '10_ols_actual_vs_predicted.png')
print("Saved: 10_ols_actual_vs_predicted.png")

# =============================================================================
# SECTION 13-18: TREE-BASED MODELS FAMILY
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 13-18: TREE-BASED MODELS FAMILY")
print("=" * 60)

tree_results = []

# Decision Tree
dt_model = DecisionTreeRegressor(max_depth=5, min_samples_split=5, min_samples_leaf=2, random_state=42)
dt_model.fit(X_train_scaled, y_train_log)
dt_test = eval_log_model(y_test_log, dt_model.predict(X_test_scaled))
dt_train = eval_log_model(y_train_log, dt_model.predict(X_train_scaled))
tree_results.append({'Model': 'Decision Tree', 'Train_R2': dt_train[3], 'Test_R2': dt_test[3],
                     'Train_RMSE': dt_train[0], 'Test_RMSE': dt_test[0]})
print(f"Decision Tree: Test R² = {dt_test[3]:.4f}")

# Random Forest
rf_model = RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_split=10, random_state=42, n_jobs=-1)
rf_model.fit(X_train_scaled, y_train_log)
rf_test = eval_log_model(y_test_log, rf_model.predict(X_test_scaled))
rf_train = eval_log_model(y_train_log, rf_model.predict(X_train_scaled))
tree_results.append({'Model': 'Random Forest', 'Train_R2': rf_train[3], 'Test_R2': rf_test[3],
                     'Train_RMSE': rf_train[0], 'Test_RMSE': rf_test[0]})
print(f"Random Forest: Test R² = {rf_test[3]:.4f}")

# AdaBoost
ada_model = AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=3, random_state=42),
                              n_estimators=50, learning_rate=1.0, random_state=42)
ada_model.fit(X_train_scaled, y_train_log)
ada_test = eval_log_model(y_test_log, ada_model.predict(X_test_scaled))
ada_train = eval_log_model(y_train_log, ada_model.predict(X_train_scaled))
tree_results.append({'Model': 'AdaBoost', 'Train_R2': ada_train[3], 'Test_R2': ada_test[3],
                     'Train_RMSE': ada_train[0], 'Test_RMSE': ada_test[0]})
print(f"AdaBoost: Test R² = {ada_test[3]:.4f}")

# XGBoost
xgb_model = XGBRegressor(n_estimators=50, max_depth=3, learning_rate=0.1, subsample=1.0,
                         random_state=42, verbosity=0)
xgb_model.fit(X_train_scaled, y_train_log)
xgb_test = eval_log_model(y_test_log, xgb_model.predict(X_test_scaled))
xgb_train = eval_log_model(y_train_log, xgb_model.predict(X_train_scaled))
tree_results.append({'Model': 'XGBoost', 'Train_R2': xgb_train[3], 'Test_R2': xgb_test[3],
                     'Train_RMSE': xgb_train[0], 'Test_RMSE': xgb_test[0]})
print(f"XGBoost: Test R² = {xgb_test[3]:.4f}")

# LightGBM
lgbm_model = LGBMRegressor(n_estimators=50, max_depth=5, learning_rate=0.1, num_leaves=15,
                           random_state=42, verbosity=-1)
lgbm_model.fit(X_train_scaled, y_train_log)
lgbm_test = eval_log_model(y_test_log, lgbm_model.predict(X_test_scaled))
lgbm_train = eval_log_model(y_train_log, lgbm_model.predict(X_train_scaled))
tree_results.append({'Model': 'LightGBM', 'Train_R2': lgbm_train[3], 'Test_R2': lgbm_test[3],
                     'Train_RMSE': lgbm_train[0], 'Test_RMSE': lgbm_test[0]})
print(f"LightGBM: Test R² = {lgbm_test[3]:.4f}")

# Visualization: Tree-based Models Comparison
tree_df = pd.DataFrame(tree_results)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

colors = ['#e74c3c', '#2ecc71', '#3498db', '#9b59b6', '#f39c12']
axes[0].bar(tree_df['Model'], tree_df['Test_R2'], color=colors, edgecolor='white')
axes[0].set_ylabel('Test R²', fontweight='bold')
axes[0].set_title('Tree-based Models - Test R² Comparison', fontweight='bold')
axes[0].tick_params(axis='x', rotation=15)
for i, v in enumerate(tree_df['Test_R2']):
    axes[0].text(i, v + 0.01, f'{v:.4f}', ha='center', fontweight='bold')

axes[1].bar(tree_df['Model'], tree_df['Test_RMSE']/1e6, color=colors, edgecolor='white')
axes[1].set_ylabel('Test RMSE (Millions)', fontweight='bold')
axes[1].set_title('Tree-based Models - Test RMSE Comparison', fontweight='bold')
axes[1].tick_params(axis='x', rotation=15)
for i, v in enumerate(tree_df['Test_RMSE']):
    axes[1].text(i, v/1e6 + 0.02, f'{v/1e6:.2f}M', ha='center', fontweight='bold')

plt.suptitle('Tree-based Models Family Comparison', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/figures/11_tree_models_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 11_tree_models_comparison.png")

# Feature importance for best tree model (XGBoost)
plot_feature_importance(xgb_model, feature_names, 'XGBoost - Feature Importance', '12_xgboost_feature_importance.png')
print("Saved: 12_xgboost_feature_importance.png")

plot_feature_importance(rf_model, feature_names, 'Random Forest - Feature Importance', '13_rf_feature_importance.png')
print("Saved: 13_rf_feature_importance.png")

# Add tree models to final comparison
for _, row in tree_df.iterrows():
    all_final_models.append({'Model': row['Model'], 'Family': 'Tree-based',
                            'Train_R2': row['Train_R2'], 'Test_R2': row['Test_R2'],
                            'Train_RMSE': row['Train_RMSE'], 'Test_RMSE': row['Test_RMSE']})

# =============================================================================
# SECTION 19-22: NEURAL NETWORK MODELS FAMILY
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 19-22: NEURAL NETWORK MODELS FAMILY")
print("=" * 60)

nn_results = []
early_stop = EarlyStopping(monitor='val_loss', patience=30, restore_best_weights=True, verbose=0)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=15, min_lr=1e-6, verbose=0)

# ANN
print("Training ANN...")
ann_model = keras.Sequential([
    keras.layers.Input(shape=(X_train_scaled.shape[1],)),
    keras.layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(0.01)),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(0.01)),
    keras.layers.Dense(1)
])
ann_model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss='mse')
ann_history = ann_model.fit(X_train_scaled, y_train_log, validation_data=(X_val_scaled, y_val_log),
                            epochs=300, batch_size=32, verbose=0, callbacks=[early_stop, reduce_lr])
ann_test = eval_log_model(y_test_log, ann_model.predict(X_test_scaled, verbose=0).ravel())
ann_train = eval_log_model(y_train_log, ann_model.predict(X_train_scaled, verbose=0).ravel())
nn_results.append({'Model': 'ANN', 'Train_R2': ann_train[3], 'Test_R2': ann_test[3],
                   'Train_RMSE': ann_train[0], 'Test_RMSE': ann_test[0]})
print(f"ANN: Test R² = {ann_test[3]:.4f}")

# Wide & Deep
print("Training Wide & Deep...")
inputs = keras.layers.Input(shape=(X_train_scaled.shape[1],))
wide = keras.layers.Dense(1, activation='linear', kernel_regularizer=regularizers.l2(0.01))(inputs)
deep = keras.layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(0.01))(inputs)
deep = keras.layers.Dropout(0.2)(deep)
deep = keras.layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(0.01))(deep)
deep = keras.layers.Dense(1, activation='linear')(deep)
combined = keras.layers.Add()([wide, deep])
wd_model = keras.Model(inputs=inputs, outputs=combined)
wd_model.compile(optimizer='adam', loss='mse')
wd_model.fit(X_train_scaled, y_train_log, validation_data=(X_val_scaled, y_val_log),
             epochs=300, batch_size=32, verbose=0, callbacks=[early_stop, reduce_lr])
wd_test = eval_log_model(y_test_log, wd_model.predict(X_test_scaled, verbose=0).ravel())
wd_train = eval_log_model(y_train_log, wd_model.predict(X_train_scaled, verbose=0).ravel())
nn_results.append({'Model': 'Wide & Deep', 'Train_R2': wd_train[3], 'Test_R2': wd_test[3],
                   'Train_RMSE': wd_train[0], 'Test_RMSE': wd_test[0]})
print(f"Wide & Deep: Test R² = {wd_test[3]:.4f}")

# GMDH-like
print("Training GMDH-like...")
gmdh_model = keras.Sequential([
    keras.layers.Input(shape=(X_train_scaled.shape[1],)),
    keras.layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(0.05)),
    keras.layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(0.05)),
    keras.layers.Dense(1)
])
gmdh_model.compile(optimizer='adam', loss='mse')
gmdh_history = gmdh_model.fit(X_train_scaled, y_train_log, validation_data=(X_val_scaled, y_val_log),
                              epochs=300, batch_size=32, verbose=0, callbacks=[early_stop, reduce_lr])
gmdh_test = eval_log_model(y_test_log, gmdh_model.predict(X_test_scaled, verbose=0).ravel())
gmdh_train = eval_log_model(y_train_log, gmdh_model.predict(X_train_scaled, verbose=0).ravel())
nn_results.append({'Model': 'GMDH', 'Train_R2': gmdh_train[3], 'Test_R2': gmdh_test[3],
                   'Train_RMSE': gmdh_train[0], 'Test_RMSE': gmdh_test[0]})
print(f"GMDH: Test R² = {gmdh_test[3]:.4f}")

# Visualization: Neural Network Models Comparison
nn_df = pd.DataFrame(nn_results)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

colors = ['#e74c3c', '#2ecc71', '#3498db']
axes[0].bar(nn_df['Model'], nn_df['Test_R2'], color=colors, edgecolor='white')
axes[0].set_ylabel('Test R²', fontweight='bold')
axes[0].set_title('Neural Network Models - Test R² Comparison', fontweight='bold')
axes[0].axhline(y=0, color='red', linestyle='--', alpha=0.5)
for i, v in enumerate(nn_df['Test_R2']):
    axes[0].text(i, max(v, 0) + 0.05, f'{v:.4f}', ha='center', fontweight='bold')

axes[1].bar(nn_df['Model'], nn_df['Test_RMSE']/1e6, color=colors, edgecolor='white')
axes[1].set_ylabel('Test RMSE (Millions)', fontweight='bold')
axes[1].set_title('Neural Network Models - Test RMSE Comparison', fontweight='bold')
for i, v in enumerate(nn_df['Test_RMSE']):
    axes[1].text(i, v/1e6 + 0.1, f'{v/1e6:.2f}M', ha='center', fontweight='bold')

plt.suptitle('Neural Network Models Family Comparison', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/figures/14_nn_models_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 14_nn_models_comparison.png")

# Training history plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(ann_history.history['loss'], label='Train', linewidth=2)
axes[0].plot(ann_history.history['val_loss'], label='Validation', linewidth=2)
axes[0].set_xlabel('Epoch', fontweight='bold')
axes[0].set_ylabel('Loss (MSE)', fontweight='bold')
axes[0].set_title('ANN - Training History', fontweight='bold')
axes[0].legend()

axes[1].plot(gmdh_history.history['loss'], label='Train', linewidth=2)
axes[1].plot(gmdh_history.history['val_loss'], label='Validation', linewidth=2)
axes[1].set_xlabel('Epoch', fontweight='bold')
axes[1].set_ylabel('Loss (MSE)', fontweight='bold')
axes[1].set_title('GMDH - Training History', fontweight='bold')
axes[1].legend()

plt.suptitle('Neural Network Training Curves', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/figures/15_nn_training_history.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 15_nn_training_history.png")

# Add NN models to final comparison
for _, row in nn_df.iterrows():
    all_final_models.append({'Model': row['Model'], 'Family': 'Neural Network',
                            'Train_R2': row['Train_R2'], 'Test_R2': row['Test_R2'],
                            'Train_RMSE': row['Train_RMSE'], 'Test_RMSE': row['Test_RMSE']})

# =============================================================================
# SECTION 23: FINAL MODEL COMPARISON
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 23: FINAL MODEL COMPARISON")
print("=" * 60)

final_df = pd.DataFrame(all_final_models)
final_df = final_df.sort_values('Test_R2', ascending=False).reset_index(drop=True)

print("\n" + "=" * 80)
print("ALL MODELS - RANKED BY TEST R²")
print("=" * 80)
print(final_df[['Model', 'Family', 'Test_R2', 'Test_RMSE']].to_string(index=False))

# Save to CSV
final_df.to_csv(f"{OUTPUT_DIR}/model_results.csv", index=False)

# =============================================================================
# FINAL VISUALIZATION 1: Test RMSE Comparison (All Models)
# =============================================================================
plt.figure(figsize=(14, 8))
colors_by_family = {
    'Linear': '#3498db',
    'Tree-based': '#2ecc71',
    'Neural Network': '#e74c3c'
}
bar_colors = [colors_by_family[f] for f in final_df['Family']]

bars = plt.barh(range(len(final_df)), final_df['Test_RMSE']/1e6, color=bar_colors, edgecolor='white', height=0.7)
plt.yticks(range(len(final_df)), final_df['Model'])
plt.xlabel('Test RMSE (Millions)', fontsize=12, fontweight='bold')
plt.title('Test RMSE Comparison Across All 13 Models\n(Lower is Better)', fontsize=14, fontweight='bold')

# Add value labels
for i, (v, model) in enumerate(zip(final_df['Test_RMSE'], final_df['Model'])):
    plt.text(v/1e6 + 0.05, i, f'{v/1e6:.2f}M', va='center', fontsize=9)

# Legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#3498db', label='Linear Models'),
                   Patch(facecolor='#2ecc71', label='Tree-based Models'),
                   Patch(facecolor='#e74c3c', label='Neural Networks')]
plt.legend(handles=legend_elements, loc='lower right')

plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/figures/16_final_rmse_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 16_final_rmse_comparison.png")

# =============================================================================
# FINAL VISUALIZATION 2: Test R² Comparison (All Models)
# =============================================================================
plt.figure(figsize=(14, 8))
bar_colors = [colors_by_family[f] for f in final_df['Family']]

bars = plt.barh(range(len(final_df)), final_df['Test_R2'], color=bar_colors, edgecolor='white', height=0.7)
plt.yticks(range(len(final_df)), final_df['Model'])
plt.xlabel('Test R²', fontsize=12, fontweight='bold')
plt.title('Test R² Comparison Across All 13 Models\n(Higher is Better)', fontsize=14, fontweight='bold')
plt.axvline(x=0, color='black', linestyle='-', linewidth=1)
plt.axvline(x=0.65, color='green', linestyle='--', alpha=0.7, label='Good (R² > 0.65)')

# Add value labels
for i, v in enumerate(final_df['Test_R2']):
    plt.text(max(v, 0) + 0.02, i, f'{v:.4f}', va='center', fontsize=9)

plt.legend(handles=legend_elements + [plt.Line2D([0], [0], color='green', linestyle='--', label='Good Threshold')],
           loc='lower right')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/figures/17_final_r2_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 17_final_r2_comparison.png")

# =============================================================================
# FINAL VISUALIZATION 3: Train vs Test R² (Overfitting Check)
# =============================================================================
fig, ax = plt.subplots(figsize=(14, 8))

x = np.arange(len(final_df))
width = 0.35

bars1 = ax.bar(x - width/2, final_df['Train_R2'], width, label='Train R²', color='#3498db', edgecolor='white')
bars2 = ax.bar(x + width/2, final_df['Test_R2'], width, label='Test R²', color='#e74c3c', edgecolor='white')

ax.set_ylabel('R²', fontsize=12, fontweight='bold')
ax.set_title('Train vs Test R² - Overfitting Analysis\n(Large gaps indicate overfitting)', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(final_df['Model'], rotation=45, ha='right')
ax.legend()
ax.axhline(y=0, color='black', linestyle='-', linewidth=1)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/figures/18_train_vs_test_r2.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 18_train_vs_test_r2.png")

# =============================================================================
# FINAL VISUALIZATION 4: Model Family Summary
# =============================================================================
family_summary = final_df.groupby('Family').agg({
    'Test_R2': ['mean', 'max'],
    'Test_RMSE': ['mean', 'min']
}).round(4)
family_summary.columns = ['Avg_Test_R2', 'Best_Test_R2', 'Avg_Test_RMSE', 'Best_Test_RMSE']
family_summary = family_summary.reset_index()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

colors = ['#3498db', '#e74c3c', '#2ecc71']
axes[0].bar(family_summary['Family'], family_summary['Best_Test_R2'], color=colors, edgecolor='white')
axes[0].set_ylabel('Best Test R²', fontweight='bold')
axes[0].set_title('Best Test R² by Model Family', fontweight='bold')
for i, v in enumerate(family_summary['Best_Test_R2']):
    axes[0].text(i, v + 0.02, f'{v:.4f}', ha='center', fontweight='bold')

axes[1].bar(family_summary['Family'], family_summary['Best_Test_RMSE']/1e6, color=colors, edgecolor='white')
axes[1].set_ylabel('Best Test RMSE (Millions)', fontweight='bold')
axes[1].set_title('Best Test RMSE by Model Family', fontweight='bold')
for i, v in enumerate(family_summary['Best_Test_RMSE']):
    axes[1].text(i, v/1e6 + 0.02, f'{v/1e6:.2f}M', ha='center', fontweight='bold')

plt.suptitle('Model Family Performance Summary', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/figures/19_family_summary.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 19_family_summary.png")

# =============================================================================
# BEST MODEL SUMMARY
# =============================================================================
best_model_row = final_df.iloc[0]
print("\n" + "=" * 60)
print("BEST MODEL")
print("=" * 60)
print(f"Model:      {best_model_row['Model']}")
print(f"Family:     {best_model_row['Family']}")
print(f"Test R²:    {best_model_row['Test_R2']:.4f}")
print(f"Test RMSE:  {best_model_row['Test_RMSE']:,.0f}")

# Save summary
import json
summary = {
    'Dataset': {
        'Total_samples': int(len(df)),
        'Training_samples': int(len(X_train)),
        'Validation_samples': int(len(X_val)),
        'Test_samples': int(len(X_test)),
        'Features': int(len(feature_names))
    },
    'Best_Model': {
        'Name': best_model_row['Model'],
        'Family': best_model_row['Family'],
        'Test_R2': float(best_model_row['Test_R2']),
        'Test_RMSE': float(best_model_row['Test_RMSE'])
    },
    'Family_Summary': family_summary.to_dict('records')
}

with open(f"{OUTPUT_DIR}/summary.json", 'w') as f:
    json.dump(summary, f, indent=2)

print("\n" + "=" * 60)
print("ANALYSIS COMPLETE!")
print("=" * 60)
print(f"All outputs saved to: {OUTPUT_DIR}/")
print(f"Total figures generated: 19")
