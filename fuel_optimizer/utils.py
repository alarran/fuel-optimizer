import tensorflow as tf
from joblib import load
from pathlib import Path
import pandas as pd
import numpy as np

import warnings
import os
import absl.logging
warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppresses TF logs
absl.logging.set_verbosity(absl.logging.ERROR)  # Suppresses absl warnings

_REPO_ROOT = Path(__file__).parent.parent
_MODELS_DIR = _REPO_ROOT / 'data'

# ── Models & scalers ──────────────────────────────────────────────────────────

model = tf.keras.models.load_model(_MODELS_DIR / 'models-2026-NoOxy' / 'model_2026.h5')
scaler_data = load(_MODELS_DIR / 'models-2026-NoOxy' / 'scaler_inputs2026.pkl')
scaler_target = load(_MODELS_DIR / 'models-2026-NoOxy' / 'scaler_target2026.pkl')
std_database = pd.read_excel(_MODELS_DIR / 'models-2026-NoOxy' / 'std_database2026.xlsx')

model_2025_nolog = tf.keras.models.load_model(_MODELS_DIR / 'models-2025-Oxy' / 'model_New_Data_51_inputs_nolog_minmax.h5')
scaler_data_2025_nolog = load(_MODELS_DIR / 'models-2025-Oxy' / 'scaler_data_51_inputs_nolog_minmax.pkl')
scaler_target_2025_nolog = load(_MODELS_DIR / 'models-2025-Oxy' / 'scaler_target_51_inputs_nolog_minmax.pkl')
std_database_2025_nolog = pd.read_excel(_MODELS_DIR / 'models-2025-Oxy' / 'std_database.xlsx')

# Loaded once at module level — shared by all merit functions
_jetA = pd.read_csv(_MODELS_DIR / 'models-2025-Oxy' / 'JetA_Results.csv')

# ── Helpers ───────────────────────────────────────────────────────────────────

def _std(std_db, col):
    """Return the std value for a given column name from the std database."""
    return std_db[std_db.iloc[:, 0] == col].iloc[0, 1]

# ── Merit functions: 2026-NoOxy (log) ─────────────────────────────────────────

def merit_function_3_log(input_data):
    print('This function for MF3 uses logs for PN and PM')
    inputs = scaler_data.transform(input_data)
    original_predictions = scaler_target.inverse_transform(model.predict(inputs, verbose=0))

    y1 = original_predictions[:, 8]  # log10 particle_number
    y2 = original_predictions[:, 5]  # particle mass
    epsilon = 1e-10
    y3 = original_predictions[:, 1] + original_predictions[:, 2] + epsilon  # NO + NO2

    y1_jetA = _jetA.iloc[:, 11].values
    y2_jetA = _jetA.iloc[:, 8].values
    y3_jetA = _jetA.iloc[:, 2].values + _jetA.iloc[:, 3].values + epsilon

    w1, w2, w3 = 0.11956, 0.16377, 0.71667

    y1 = np.where(y1 < 3, 3, y1)

    Z1 = (10 ** y1 - y1_jetA) / _std(std_database, 'total_particle_number_density_1_cm3')
    Z2 = (10 ** y2 - y2_jetA) / _std(std_database, 'particle_mass_flow_rate_bulk_kg_sec')
    Z3 = (y3 - y3_jetA)       / _std(std_database, 'NOx_mole_fraction')

    return w1 * Z1 + w2 * Z2 + w3 * Z3


def merit_function_2_log(input_data):
    print('This function for MF2 uses logs for CO')
    inputs = scaler_data.transform(input_data)
    original_predictions = scaler_target.inverse_transform(model.predict(inputs, verbose=0))

    y1 = original_predictions[:, 3]  # log10 CO
    epsilon = 1e-10
    y2 = original_predictions[:, 1] + original_predictions[:, 2] + epsilon  # NO + NO2

    y1_jetA = _jetA.iloc[:, 6].values
    y2_jetA = _jetA.iloc[:, 2].values + _jetA.iloc[:, 3].values + epsilon
    w1, w2 = 0.5, 0.5

    Z1 = (10 ** y1 - y1_jetA) / _std(std_database, 'CO_mole_fraction')
    Z2 = (y2 - y2_jetA)       / _std(std_database, 'NOx_mole_fraction')

    return w1 * Z1 + w2 * Z2

# ── Merit functions: 2025-Oxy (nolog) ─────────────────────────────────────────

def merit_function_1_nolog(input_data):
    inputs = scaler_data_2025_nolog.transform(input_data)
    original_predictions = scaler_target_2025_nolog.inverse_transform(model_2025_nolog.predict(inputs, verbose=0))

    y1 = original_predictions[:, 8]  # particle_number
    y2 = original_predictions[:, 0]  # H2O mole fraction
    y3 = original_predictions[:, 7]  # temp

    extra_columns = 3  # Run, SO2, SO3
    y1_jetA = _jetA.iloc[:, 8 + extra_columns].values
    y2_jetA = _jetA.iloc[:, 1].values
    y3_jetA = _jetA.iloc[:, 7 + extra_columns].values
    w1, w2, w3 = 0.59, 0.26, 0.15

    Z1 = (y1 - y1_jetA)  / _std(std_database_2025_nolog, 'total_particle_number_density_1_cm3')
    Z2 = (y2 - y2_jetA)  / _std(std_database_2025_nolog, 'H2O_mole_fraction')
    Z3 = (y3_jetA - y3)  / _std(std_database_2025_nolog, 'temperature_K')

    return w1 * Z1 + w2 * Z2 + w3 * Z3


def merit_function_2_nolog(input_data):
    inputs = scaler_data_2025_nolog.transform(input_data)
    original_predictions = scaler_target_2025_nolog.inverse_transform(model_2025_nolog.predict(inputs, verbose=0))

    y1 = original_predictions[:, 3]  # CO
    epsilon = 1e-10
    y2 = original_predictions[:, 1] + original_predictions[:, 2] + epsilon  # NO + NO2

    y1_jetA = _jetA.iloc[:, 6].values
    y2_jetA = _jetA.iloc[:, 2].values + _jetA.iloc[:, 3].values + epsilon
    w1, w2 = 0.5, 0.5

    Z1 = (y1 - y1_jetA) / _std(std_database_2025_nolog, 'CO_mole_fraction')
    Z2 = (y2 - y2_jetA) / _std(std_database_2025_nolog, 'NOx_mole_fraction')

    return w1 * Z1 + w2 * Z2


def merit_function_3_nolog(input_data):
    inputs = scaler_data_2025_nolog.transform(input_data)
    original_predictions = scaler_target_2025_nolog.inverse_transform(model_2025_nolog.predict(inputs, verbose=0))

    y1 = original_predictions[:, 8]  # particle_number
    y2 = original_predictions[:, 5]  # particle mass
    epsilon = 1e-10
    y3 = original_predictions[:, 1] + original_predictions[:, 2] + epsilon  # NO + NO2

    y1_jetA = _jetA.iloc[:, 11].values
    y2_jetA = _jetA.iloc[:, 8].values
    y3_jetA = _jetA.iloc[:, 2].values + _jetA.iloc[:, 3].values + epsilon

    w1, w2, w3 = 0.11956, 0.16377, 0.71667

    Z1 = (y1 - y1_jetA) / _std(std_database_2025_nolog, 'total_particle_number_density_1_cm3')
    Z2 = (y2 - y2_jetA) / _std(std_database_2025_nolog, 'particle_mass_flow_rate_bulk_kg_sec')
    Z3 = (y3 - y3_jetA) / _std(std_database_2025_nolog, 'NOx_mole_fraction')

    return w1 * Z1 + w2 * Z2 + w3 * Z3

def merit_functions_database(composition_path, use_log=True):
    composition = pd.read_csv(composition_path)
    composition = composition.drop(
        composition.iloc[:, 1:].columns[composition.iloc[:, 1:].sum() == 0], axis=1
    )
    inputs = composition.iloc[:, 1:]
    if use_log:
        return inputs, merit_function_3_log(inputs), merit_function_2_log(inputs)
    else:
        return inputs, merit_function_3_nolog(inputs), merit_function_2_nolog(inputs)


def merit_functions_database_limited_5(composition_path, use_log=True):
    composition = pd.read_csv(composition_path)
    composition = composition.drop(
        composition.iloc[:, 1:].columns[composition.iloc[:, 1:].sum() == 0], axis=1
    )
    inputs = composition.iloc[:, 1:]

    indices = []
    for i in range(len(inputs)):
        if len(inputs.iloc[i,:][inputs.iloc[i,:]!=0]) == 5:
            indices.append(i)
    inputs = inputs.loc[indices]

    if use_log:
        return inputs, merit_function_3_log(inputs), merit_function_2_log(inputs)
    else:
        return inputs, merit_function_3_nolog(inputs), merit_function_2_nolog(inputs)
    
# ── Data loading ──────────────────────────────────────────────────────────────

def load_and_predict(model_path, resultados_path, properties_path, composition_path,
                     use_log=True, scaler_in=None, scaler_tgt=None):
    """
    Load a model and generate predictions against a SAF database.

    Parameters
    ----------
    model_path : Path
        Path to the .h5 Keras model.
    resultados_path, properties_path, composition_path : Path
        Paths to the results, properties, and composition CSV files.
    use_log : bool
        If True (default), applies log10 to CO, particle number, and particle
        mass columns before scaling — use for 2026-NoOxy models.
        If False, raw values are used — use for 2025-Oxy models.
    scaler_in, scaler_tgt : fitted scaler or None
        Pre-fitted scalers. Default to the 2026-NoOxy scalers when use_log=True,
        or the 2025-Oxy scalers when use_log=False.
    """
    if scaler_in is None:
        scaler_in = scaler_data if use_log else scaler_data_2025_nolog
    if scaler_tgt is None:
        scaler_tgt = scaler_target if use_log else scaler_target_2025_nolog

    model_lp = tf.keras.models.load_model(model_path)

    resultados = pd.read_csv(resultados_path)
    properties = pd.read_csv(properties_path)
    composition = pd.read_csv(composition_path)

    resultados = resultados.drop(['SO2_mole_fraction', 'SO3_mole_fraction'], axis=1)
    composition = composition.drop(
        composition.iloc[:, 1:].columns[composition.iloc[:, 1:].sum() == 0], axis=1
    )

    if use_log:
        log_cols = ['CO_mole_fraction', 'total_particle_number_density_1_cm3', 'particle_mass_flow_rate_bulk_kg_sec']
        resultados = resultados.copy()
        resultados[log_cols] = np.log10(resultados[log_cols])

    inputs = composition.iloc[:, 1:]
    target = resultados.iloc[:, 1:]

    inputs_scaled = scaler_in.transform(inputs)
    target_scaled = scaler_tgt.transform(target)

    predictions = scaler_tgt.inverse_transform(model_lp.predict(inputs_scaled, verbose=0))
    target_actual = scaler_tgt.inverse_transform(target_scaled)

    return predictions, model_lp, inputs_scaled, target_actual, target.columns, inputs.columns, properties

