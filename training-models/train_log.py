# -*- coding: utf-8 -*-
"""
Train the 2026-NoOxy surrogate model (StandardScaler, log10 on skewed targets).

Hyperparameters are selected via Optuna (TPE, 100 trials, 5-fold CV) and the
final model is retrained on the full training set with the best configuration.
Outputs are saved to data/models-2026-NoOxy/.
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras.regularizers import l1_l2

sns.set(rc={"figure.figsize": (15, 15)}, font_scale=1.5, style="whitegrid", font="serif")
np.random.seed(42)

# ── Paths ─────────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent
DB_DIR = REPO_ROOT / "data" / "database" / "no_oxygenates"
OUT_DIR = REPO_ROOT / "data" / "models-2026-NoOxy"

# ── Load data ─────────────────────────────────────────────────────────────────
resultados_valid = pd.read_csv(DB_DIR / "SAF Database Valid Blend Results - No Oxy 20251212.csv")
composition_valid = pd.read_csv(DB_DIR / "SAF Database Valid Blend Composition - No Oxy 20251212.csv")

resultados_valid = resultados_valid.drop(["SO2_mole_fraction", "SO3_mole_fraction"], axis=1)

zero_sum_cols = composition_valid.iloc[:, 1:].columns[composition_valid.iloc[:, 1:].sum() == 0]
composition_valid = composition_valid.drop(list(zero_sum_cols), axis=1)

# ── Log10 transform on skewed targets ─────────────────────────────────────────
resultados_valid_log = resultados_valid.copy()
for col in ["CO_mole_fraction", "total_particle_number_density_1_cm3",
            "particle_mass_flow_rate_bulk_kg_sec"]:
    resultados_valid_log[col] = np.log10(resultados_valid[col])

# ── Scale ─────────────────────────────────────────────────────────────────────
inputs_raw = composition_valid.iloc[:, 1:]
target_raw = resultados_valid_log.iloc[:, 1:]

scaler_data = StandardScaler()
inputs = scaler_data.fit_transform(inputs_raw)

scaler_target = StandardScaler()
target = scaler_target.fit_transform(target_raw)

joblib.dump(scaler_data,   OUT_DIR / "scaler_inputs2026.pkl")
joblib.dump(scaler_target, OUT_DIR / "scaler_target2026.pkl")

# ── Train / test split ────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    inputs, target, test_size=0.1, random_state=42
)

# ── Optuna model builder ──────────────────────────────────────────────────────
def create_model(trial):
    model = Sequential()
    n_layers = trial.suggest_int("n_layers", 2, 5)
    l1_reg = trial.suggest_float("l1_l2_l1", 1e-6, 1e-3, log=True)
    l2_reg = trial.suggest_float("l1_l2_l2", 1e-6, 1e-3, log=True)
    activation = trial.suggest_categorical("activation", ["relu", "leaky_relu", "elu"])

    for i in range(n_layers):
        num_units = trial.suggest_int(f"n_units_l{i}", 16, 128, step=8)
        dropout_rate = trial.suggest_float(f"dropout_l{i}", 0.1, 0.3)
        model.add(Dense(num_units, activation=activation,
                        kernel_regularizer=l1_l2(l1=l1_reg, l2=l2_reg)))
        model.add(BatchNormalization())
        model.add(Dropout(dropout_rate))

    model.add(Dense(9, kernel_regularizer=l1_l2(l1=1e-5, l2=1e-5)))

    optimizer_name = trial.suggest_categorical("optimizer", ["adam", "rmsprop", "sgd"])
    lr = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
    if optimizer_name == "adam":
        optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    elif optimizer_name == "rmsprop":
        optimizer = tf.keras.optimizers.RMSprop(learning_rate=lr)
    else:
        momentum = trial.suggest_float("momentum", 0.0, 0.9)
        optimizer = tf.keras.optimizers.SGD(learning_rate=lr, momentum=momentum)

    model.compile(optimizer=optimizer, loss="mean_squared_error",
                  metrics=["mean_squared_error"])
    return model


def get_callbacks():
    return [
        EarlyStopping(monitor="val_loss", patience=140, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.1, patience=15, min_lr=1e-7),
    ]


def objective(trial):
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    mse_scores = []
    for train_idx, val_idx in kfold.split(X_train):
        X_tr, X_val = X_train[train_idx], X_train[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]
        model = create_model(trial)
        model.fit(X_tr, y_tr, validation_data=(X_val, y_val),
                  epochs=10000, batch_size=24, callbacks=get_callbacks(), verbose=0)
        mse_scores.append(mean_squared_error(y_val, model.predict(X_val)))
    return np.mean(mse_scores)


# ── Hyperparameter search ─────────────────────────────────────────────────────
study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler())
study.optimize(objective, n_trials=100)

print("Best trial:")
print(f"  MSE: {study.best_trial.value:.6f}")
for key, value in study.best_trial.params.items():
    print(f"  {key}: {value}")

# ── Final training ────────────────────────────────────────────────────────────
model = create_model(optuna.trial.FixedTrial(study.best_trial.params))
history = model.fit(
    X_train, y_train,
    validation_split=0.1,
    epochs=10000,
    batch_size=24,
    callbacks=get_callbacks(),
    verbose=0,
)

model.save(OUT_DIR / "model_2026.h5")

# ── Training curve ────────────────────────────────────────────────────────────
plt.figure(figsize=(10, 5))
plt.plot(history.history["loss"], label="Training loss")
plt.plot(history.history["val_loss"], label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.title("Training and validation loss")
plt.legend()
plt.tight_layout()
plt.show()

# ── Train / test predictions ──────────────────────────────────────────────────
y_pred = scaler_target.inverse_transform(model.predict(X_test))
y_t    = scaler_target.inverse_transform(model.predict(X_train))
y_train_orig = scaler_target.inverse_transform(y_train)
y_test_orig  = scaler_target.inverse_transform(y_test)

mse_original = mean_squared_error(y_test_orig, y_pred)
print(f"MSE (original scale): {mse_original:.6f}")

sns.set(rc={"figure.figsize": (5, 5)}, font_scale=1.5, style="whitegrid", font="serif")
plt.scatter(y_train_orig, y_t,    c="#006e61", alpha=0.7, label="Train")
plt.scatter(y_test_orig,  y_pred, c="orange",  alpha=0.7, label="Test")
plt.plot([-5, 150], [-5, 150], c="black")
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.xlim([-2, 120])
plt.ylim([-2, 120])
plt.legend()
plt.title("Surrogate model — predicted vs. actual")
plt.tight_layout()
plt.show()
