# -*- coding: utf-8 -*-
"""
Merit function for the 2026 no-oxygenates GA scenario.

Loads a pre-trained TensorFlow model and evaluates fuel blends against a
Jet A baseline across three emission metrics: particle number (PN), particle
mass (PM), and NOx.  Called by GA_2026_no_seal.py and GA_2026_seal.py.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from joblib import load

_DATA_DIR = Path(__file__).parents[2] / "data" / "models-2026-NoOxy"

model = tf.keras.models.load_model(_DATA_DIR / "model_2026.h5")
scaler_data = load(_DATA_DIR / "scaler_inputs2026.pkl")
scaler_target = load(_DATA_DIR / "scaler_target2026.pkl")
std_database = pd.read_excel(_DATA_DIR / "std_database2026.xlsx")
_jetA = pd.read_csv(_DATA_DIR / "JetA_Results.csv")


def merit_function_3(input_data):
    """Compute the weighted emission merit score relative to Jet A.

    Returns a scalar (or array) M where negative values indicate improvement
    over Jet A.  Weights: PN=0.120, PM=0.164, NOx=0.717.
    """
    inputs = scaler_data.transform(input_data)
    predictions = model.predict(inputs, verbose=0)
    original_predictions = scaler_target.inverse_transform(predictions)

    y1 = original_predictions[:, 8]   # log10 particle number
    y2 = original_predictions[:, 5]   # particle mass
    epsilon = 1e-10
    y3 = original_predictions[:, 1] + original_predictions[:, 2] + epsilon  # NO + NO2

    y1_jetA = _jetA.iloc[:, 11].values
    y2_jetA = _jetA.iloc[:, 8].values
    y3_jetA = _jetA.iloc[:, 2].values + _jetA.iloc[:, 3].values + epsilon

    w1, w2, w3 = 0.11956, 0.16377, 0.71667

    # Clamp log10(PN) floor to avoid unphysical negatives after exponentiation
    y1 = np.where(y1 < 3, 3, y1)

    Z1 = (10 ** y1 - y1_jetA) / std_database[std_database.iloc[:, 0] == "total_particle_number_density_1_cm3"].iloc[0, 1]
    Z2 = (10 ** y2 - y2_jetA) / std_database[std_database.iloc[:, 0] == "particle_mass_flow_rate_bulk_kg_sec"].iloc[0, 1]
    Z3 = (y3 - y3_jetA) / std_database[std_database.iloc[:, 0] == "NOx_mole_fraction"].iloc[0, 1]

    return w1 * Z1 + w2 * Z2 + w3 * Z3
