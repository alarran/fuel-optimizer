# -*- coding: utf-8 -*-
"""
Base (no-log) merit function for the 2026 no-oxygenates scenario.

NOTE: This variant does NOT apply log10 to particle number/mass before
computing Z-scores.  Verify that the loaded model was trained on linear
(not log-transformed) targets before using this function.
"""
from pathlib import Path

import pandas as pd
import tensorflow as tf
from joblib import load

_DATA_DIR = Path(__file__).parents[2] / "data" / "models-2026-NoOxy"

model = tf.keras.models.load_model(_DATA_DIR / "model_2026.h5")
scaler_data = load(_DATA_DIR / "scaler_inputs2026.pkl")
scaler_target = load(_DATA_DIR / "scaler_target2026.pkl")
std_database = pd.read_excel(_DATA_DIR / "std_database2026.xlsx")
_jetA = pd.read_csv(_DATA_DIR / "JetA_Results.csv")


def merit_function_3_base(input_data):
    """Compute the weighted emission merit score (linear scale, no log transform).

    Returns M and individual weighted Z-scores (Z1, Z2, Z3) for diagnostics.
    """
    inputs = scaler_data.transform(input_data)
    predictions = model.predict(inputs, verbose=0)
    original_predictions = scaler_target.inverse_transform(predictions)

    y1 = original_predictions[:, 8]   # particle number (linear)
    y2 = original_predictions[:, 5]   # particle mass
    epsilon = 1e-10
    y3 = original_predictions[:, 1] + original_predictions[:, 2] + epsilon  # NO + NO2

    y1_jetA = _jetA.iloc[:, 11].values
    y2_jetA = _jetA.iloc[:, 8].values
    y3_jetA = _jetA.iloc[:, 2].values + _jetA.iloc[:, 3].values + epsilon

    w1, w2, w3 = 0.11956, 0.16377, 0.71667

    Z1 = (y1 - y1_jetA) / std_database[std_database.iloc[:, 0] == "total_particle_number_density_1_cm3"].iloc[0, 1]
    Z2 = (y2 - y2_jetA) / std_database[std_database.iloc[:, 0] == "particle_mass_flow_rate_bulk_kg_sec"].iloc[0, 1]
    Z3 = (y3 - y3_jetA) / std_database[std_database.iloc[:, 0] == "NOx_mole_fraction"].iloc[0, 1]

    M = w1 * Z1 + w2 * Z2 + w3 * Z3
    return M, w1, Z1, w2, Z2, w3, Z3
