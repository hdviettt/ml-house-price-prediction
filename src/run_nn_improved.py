"""
Improved Neural Network Training for House Price Prediction
"""
import os
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mstats

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Set seeds
np.random.seed(42)
tf.random.set_seed(42)

# Handle paths for running from project root or src folder
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

os.makedirs(f"{OUTPUT_DIR}/figures", exist_ok=True)

# Load and prepare data (same as before)
df = pd.read_csv(os.path.join(DATA_DIR, "Housing.csv"))
df['price_log'] = np.log(df['price'])
df['log_area'] = np.log(df['area'])

df_clean = df.copy()
df_clean['price_log'] = mstats.winsorize(df_clean['price_log'], limits=[0.01, 0.01])
df_clean['log_area'] = mstats.winsorize(df_clean['log_area'], limits=[0.01, 0.01])

df_model = df_clean.copy()
binary_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']
for col in binary_cols:
    df_model[col] = (df_model[col] == 'yes').astype(int)

furnishing_dummies = pd.get_dummies(df_model['furnishingstatus'], prefix='furnishing', drop_first=False)
furnishing_dummies = furnishing_dummies.drop('furnishing_unfurnished', axis=1)
df_model = pd.concat([df_model, furnishing_dummies], axis=1)
df_model = df_model.drop('furnishingstatus', axis=1)

feature_cols = ['log_area', 'bedrooms', 'bathrooms', 'stories', 'parking',
                'mainroad', 'guestroom', 'basement', 'hotwaterheating',
                'airconditioning', 'prefarea', 'furnishing_furnished', 'furnishing_semi-furnished']

X_all = df_model[feature_cols]
y_all = df_model['price_log']

X_trainval, X_test, y_trainval, y_test = train_test_split(X_all, y_all, test_size=0.20, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_trainval, y_trainval, test_size=0.20, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

y_train_log = y_train
y_val_log = y_val
y_test_log = y_test

print(f"Training set: {X_train_scaled.shape[0]} samples")
print(f"Validation set: {X_val_scaled.shape[0]} samples")
print(f"Test set: {X_test_scaled.shape[0]} samples")

# ============================================================================
# Improved Neural Network Functions
# ============================================================================

def evaluate_nn(model, X_train, y_train_log, X_test, y_test_log, model_name):
    """Evaluate neural network model."""
    y_train_pred_log = model.predict(X_train, verbose=0).ravel()
    y_test_pred_log = model.predict(X_test, verbose=0).ravel()

    y_train_true = np.exp(y_train_log.values)
    y_test_true = np.exp(y_test_log.values)
    y_train_pred = np.exp(y_train_pred_log)
    y_test_pred = np.exp(y_test_pred_log)

    results = {
        'Model': model_name,
        'Train_RMSE': np.sqrt(mean_squared_error(y_train_true, y_train_pred)),
        'Test_RMSE': np.sqrt(mean_squared_error(y_test_true, y_test_pred)),
        'Train_MAE': mean_absolute_error(y_train_true, y_train_pred),
        'Test_MAE': mean_absolute_error(y_test_true, y_test_pred),
        'Train_R2': r2_score(y_train_true, y_train_pred),
        'Test_R2': r2_score(y_test_true, y_test_pred),
        'Train_MAPE': np.mean(np.abs((y_train_true - y_train_pred) / y_train_true)) * 100,
        'Test_MAPE': np.mean(np.abs((y_test_true - y_test_pred) / y_test_true)) * 100
    }
    return results

# ============================================================================
# MODEL 11 - ANN (MLP) with Improved Training
# ============================================================================
print("\n" + "=" * 60)
print("MODEL 11 - ANN (MLP) - Improved Training")
print("=" * 60)

all_nn_results = []

# Better callbacks
early_stop = EarlyStopping(monitor='val_loss', patience=50, restore_best_weights=True, verbose=0)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=20, min_lr=1e-6, verbose=0)

# ANN Experiments with smaller architectures and lower learning rates
ann_configs = [
    {'name': 'ANN_baseline', 'layers': [32, 16], 'dropout': 0.1, 'activation': 'relu', 'lr': 0.001},
    {'name': 'ANN_exp1', 'layers': [64, 32], 'dropout': 0.2, 'activation': 'relu', 'lr': 0.001},
    {'name': 'ANN_exp2', 'layers': [32, 16, 8], 'dropout': 0.1, 'activation': 'relu', 'lr': 0.0005},
    {'name': 'ANN_exp3', 'layers': [64, 32], 'dropout': 0.3, 'activation': 'tanh', 'lr': 0.001},
]

best_ann_r2 = -np.inf
best_ann_model = None
best_ann_name = None
best_ann_history = None

for config in ann_configs:
    print(f"\nTraining {config['name']}...")

    # Build model
    model = keras.Sequential()
    model.add(layers.Input(shape=(X_train_scaled.shape[1],)))

    for units in config['layers']:
        model.add(layers.Dense(units, activation=config['activation'],
                               kernel_regularizer=regularizers.l2(0.01)))
        if config['dropout'] > 0:
            model.add(layers.Dropout(config['dropout']))

    model.add(layers.Dense(1))

    optimizer = keras.optimizers.Adam(learning_rate=config['lr'])
    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])

    history = model.fit(X_train_scaled, y_train_log,
                        validation_data=(X_val_scaled, y_val_log),
                        epochs=500, batch_size=16, verbose=0,
                        callbacks=[early_stop, reduce_lr])

    results = evaluate_nn(model, X_train_scaled, y_train_log,
                          X_test_scaled, y_test_log, config['name'])
    all_nn_results.append(results)

    print(f"  {config['name']}: Train R² = {results['Train_R2']:.4f}, Test R² = {results['Test_R2']:.4f}")

    if results['Test_R2'] > best_ann_r2:
        best_ann_r2 = results['Test_R2']
        best_ann_model = model
        best_ann_name = config['name']
        best_ann_history = history

print(f"\nBest ANN: {best_ann_name} with Test R² = {best_ann_r2:.4f}")

# Plot training history for best ANN
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(best_ann_history.history['loss'], label='Train')
plt.plot(best_ann_history.history['val_loss'], label='Validation')
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.title(f'{best_ann_name} - Training History')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(best_ann_history.history['mae'], label='Train')
plt.plot(best_ann_history.history['val_mae'], label='Validation')
plt.xlabel('Epoch')
plt.ylabel('MAE')
plt.title(f'{best_ann_name} - MAE History')
plt.legend()

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/figures/14_ann_training_history.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 14_ann_training_history.png")

# ============================================================================
# MODEL 12 - Wide & Deep with Improved Training
# ============================================================================
print("\n" + "=" * 60)
print("MODEL 12 - Wide & Deep - Improved Training")
print("=" * 60)

wd_configs = [
    {'name': 'WideDeep_baseline', 'layers': [32, 16], 'dropout': 0.1, 'lr': 0.001},
    {'name': 'WideDeep_exp1', 'layers': [64, 32], 'dropout': 0.2, 'lr': 0.001},
    {'name': 'WideDeep_exp2', 'layers': [32, 16, 8], 'dropout': 0.1, 'lr': 0.0005},
    {'name': 'WideDeep_exp3', 'layers': [64, 32], 'dropout': 0.3, 'lr': 0.0005},
]

best_wd_r2 = -np.inf
best_wd_name = None
best_wd_history = None

for config in wd_configs:
    print(f"\nTraining {config['name']}...")

    # Build Wide & Deep model
    inputs = layers.Input(shape=(X_train_scaled.shape[1],))

    # Wide path (linear)
    wide = layers.Dense(1, activation='linear', kernel_regularizer=regularizers.l2(0.01))(inputs)

    # Deep path
    deep = inputs
    for units in config['layers']:
        deep = layers.Dense(units, activation='relu', kernel_regularizer=regularizers.l2(0.01))(deep)
        if config['dropout'] > 0:
            deep = layers.Dropout(config['dropout'])(deep)
    deep = layers.Dense(1, activation='linear')(deep)

    # Combine
    combined = layers.Add()([wide, deep])

    model = keras.Model(inputs=inputs, outputs=combined)
    optimizer = keras.optimizers.Adam(learning_rate=config['lr'])
    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])

    history = model.fit(X_train_scaled, y_train_log,
                        validation_data=(X_val_scaled, y_val_log),
                        epochs=500, batch_size=16, verbose=0,
                        callbacks=[early_stop, reduce_lr])

    results = evaluate_nn(model, X_train_scaled, y_train_log,
                          X_test_scaled, y_test_log, config['name'])
    all_nn_results.append(results)

    print(f"  {config['name']}: Train R² = {results['Train_R2']:.4f}, Test R² = {results['Test_R2']:.4f}")

    if results['Test_R2'] > best_wd_r2:
        best_wd_r2 = results['Test_R2']
        best_wd_name = config['name']
        best_wd_history = history

print(f"\nBest Wide & Deep: {best_wd_name} with Test R² = {best_wd_r2:.4f}")

# Plot training history for best Wide & Deep
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(best_wd_history.history['loss'], label='Train')
plt.plot(best_wd_history.history['val_loss'], label='Validation')
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.title(f'{best_wd_name} - Training History')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(best_wd_history.history['mae'], label='Train')
plt.plot(best_wd_history.history['val_mae'], label='Validation')
plt.xlabel('Epoch')
plt.ylabel('MAE')
plt.title(f'{best_wd_name} - MAE History')
plt.legend()

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/figures/15_widedeep_training_history.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 15_widedeep_training_history.png")

# ============================================================================
# MODEL 13 - GMDH-like with Improved Training
# ============================================================================
print("\n" + "=" * 60)
print("MODEL 13 - GMDH-like - Improved Training")
print("=" * 60)

gmdh_configs = [
    {'name': 'GMDH_baseline', 'layers': [32, 16], 'alpha': 0.01, 'lr': 0.001},
    {'name': 'GMDH_exp1', 'layers': [64, 32], 'alpha': 0.01, 'lr': 0.001},
    {'name': 'GMDH_exp2', 'layers': [32, 16, 8], 'alpha': 0.05, 'lr': 0.0005},
    {'name': 'GMDH_exp3', 'layers': [64, 32, 16], 'alpha': 0.1, 'lr': 0.0005},
]

best_gmdh_r2 = -np.inf
best_gmdh_name = None
best_gmdh_history = None

for config in gmdh_configs:
    print(f"\nTraining {config['name']}...")

    # Build GMDH-like model (polynomial approximation with dense layers)
    model = keras.Sequential()
    model.add(layers.Input(shape=(X_train_scaled.shape[1],)))

    for units in config['layers']:
        model.add(layers.Dense(units, activation='relu',
                               kernel_regularizer=regularizers.l2(config['alpha'])))

    model.add(layers.Dense(1))

    optimizer = keras.optimizers.Adam(learning_rate=config['lr'])
    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])

    history = model.fit(X_train_scaled, y_train_log,
                        validation_data=(X_val_scaled, y_val_log),
                        epochs=500, batch_size=16, verbose=0,
                        callbacks=[early_stop, reduce_lr])

    results = evaluate_nn(model, X_train_scaled, y_train_log,
                          X_test_scaled, y_test_log, config['name'])
    all_nn_results.append(results)

    print(f"  {config['name']}: Train R² = {results['Train_R2']:.4f}, Test R² = {results['Test_R2']:.4f}")

    if results['Test_R2'] > best_gmdh_r2:
        best_gmdh_r2 = results['Test_R2']
        best_gmdh_name = config['name']
        best_gmdh_history = history

print(f"\nBest GMDH-like: {best_gmdh_name} with Test R² = {best_gmdh_r2:.4f}")

# Plot training history for best GMDH
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(best_gmdh_history.history['loss'], label='Train')
plt.plot(best_gmdh_history.history['val_loss'], label='Validation')
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.title(f'{best_gmdh_name} - Training History')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(best_gmdh_history.history['mae'], label='Train')
plt.plot(best_gmdh_history.history['val_mae'], label='Validation')
plt.xlabel('Epoch')
plt.ylabel('MAE')
plt.title(f'{best_gmdh_name} - MAE History')
plt.legend()

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/figures/16_gmdh_training_history.png", dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 16_gmdh_training_history.png")

# ============================================================================
# Save Neural Network Results
# ============================================================================
print("\n" + "=" * 60)
print("NEURAL NETWORK RESULTS SUMMARY")
print("=" * 60)

nn_results_df = pd.DataFrame(all_nn_results)
nn_results_df = nn_results_df.sort_values('Test_R2', ascending=False)

print("\nAll Neural Network Models - Ranked by Test R²:")
print(nn_results_df[['Model', 'Train_R2', 'Test_R2', 'Test_RMSE', 'Test_MAPE']].to_string(index=False))

# Save to CSV
nn_results_df.to_csv(f"{OUTPUT_DIR}/nn_results.csv", index=False)
print(f"\nNeural network results saved to {OUTPUT_DIR}/nn_results.csv")

# Best neural network summary
best_nn = nn_results_df.iloc[0]
print(f"\n{'='*60}")
print("BEST NEURAL NETWORK MODEL")
print(f"{'='*60}")
print(f"Model:      {best_nn['Model']}")
print(f"Test R²:    {best_nn['Test_R2']:.4f}")
print(f"Test RMSE:  {best_nn['Test_RMSE']:,.0f}")
print(f"Test MAPE:  {best_nn['Test_MAPE']:.2f}%")
