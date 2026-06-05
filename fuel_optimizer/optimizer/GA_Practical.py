# -*- coding: utf-8 -*-
"""
GA optimizer for fuel blending — 2026 no-oxygenates scenario, with seal swelling
and olefin content constraints.

Identical to GA_2026_no_seal.py except PROPERTY_CONSTRAINTS includes
``Seal_swell`` (≥ 11) and ``Olefins`` (0.02–0.05), and uses the
olefins/swell variant of the property calculator.

Usage (from project root):
    python fuel_optimizer/optimizer/GA_Practical.py

Results are written to:
    data/GA-2026-NoOxy/MF3/Swell+Olefinas/results_fixed_value_<n>.json
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# Allow imports from fuel_optimizer/ (parent of this directory)
sys.path.insert(0, str(Path(__file__).parents[1]))

from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.core.mutation import Mutation
from pymoo.core.problem import Problem
from pymoo.optimize import minimize

from FuelBlendPrope_olefins_swell import calculate_fuel_blending_properties
from functions_log_2026 import merit_function_3

warnings.filterwarnings("ignore")
np.random.seed(42)

# ── Paths ────────────────────────────────────────────────────────────────────
_ROOT = Path(__file__).parents[2]
_DB_DIR = _ROOT / "data" / "database" / "no_oxygenates"
_OUT_DIR = _ROOT / "data" / "GA-2026-NoOxy" / "MF3" / "Swell+Olefinas"

# ── Load species database ────────────────────────────────────────────────────
species_database = pd.read_excel(
    _DB_DIR / "Fuel Component Database - No Oxy - seal swelling - 20251217.xlsx",
    sheet_name="Species Properties",
    header=0,
)
composition = pd.read_csv(_DB_DIR / "SAF Database Valid Blend Composition - No Oxy 20251212.csv")

column_sums = composition.iloc[:, 1:].sum()
composition = composition.drop(list(column_sums[column_sums == 0].index), axis=1)

species_database["CHEMKIN"] = species_database["CHEMKIN"].str.replace("-", "_", regex=False)
species_database = species_database[species_database["CHEMKIN"].isin(pd.Series(composition.columns[1:]))]
species_database = species_database.reset_index(drop=True)

del composition

# Order of inputs expected by the surrogate model
input_names = pd.Series([
    "NC9H20",  "NC10H22", "NC11H24", "NC12H26", "NC13H28", "NC14H30",
    "NC15H32", "NC16H34", "NC18H38", "NC20H42", "C8H18_2", "IC9H20",
    "XC12H26", "HMN",     "NBCH",    "DECALIN",  "C6H5CH3", "C6H5C2H5",
    "P_XYL",   "O_XYL",   "CH3C6H4C2H5", "T124MBZ", "TETRA", "NAPH",
    "A2CH3",   "C14H14",  "C16H32_4", "C18H36_4", "C20H40_4", "C9H20_2",
    "C10H22_2","C11H24_2","I24C7D13", "C9H18_1", "NBCH_1ENE", "DCLD1",
    "C10H20_1_2", "AC12H24", "AC15H30", "BC16H32",
])

species_database_names = species_database["CHEMKIN"].reset_index(drop=True)

SPECIES_PROPERTIES = species_database.iloc[:, 1:]
NUM_SPECIES = SPECIES_PROPERTIES.shape[0]

PROPERTY_CONSTRAINTS = {
    "10% Distillation Temperature [C]": (-273, 205),
    "Final Boiling Point [C]":          (-273, 300),
    "Flash Point [C]":                  (38,   100_000),
    "Density @ 15C [kg/m^3]":           (775,  840),
    "Freezing Point [C]":               (-273, -40),
    "Viscosity @ -20C [mm.s]":          (-100, 8),
    "Net Heat of Combustion [MJ/kg]":   (42.8, 100_000),
    "Seal_swell":                       (11,   100_000),
    "Olefins":                          (0.02, 0.05),
}


# ── pymoo problem definition ─────────────────────────────────────────────────

class MixtureOptimizationProblem(Problem):
    def __init__(self, logger, fixed_first_value):
        super().__init__(
            n_var=9,
            n_obj=1,
            n_constr=len(PROPERTY_CONSTRAINTS) + 1,
            xl=[0.0] * 4 + [0.02] * 5,
            xu=[1.0] * 4 + [1.0] * 5,
        )
        self.logger = logger
        self.fixed_first_value = fixed_first_value

    def decode_solution(self, X):
        """Decode a candidate solution into selected species indices and blend proportions."""
        new_max = len(input_names)
        species_indices = np.concatenate((
            [self.fixed_first_value],
            np.round(X[:4] * new_max).astype(int),
        ))
        species_indices = np.unique(species_indices)
        species_indices = species_indices[(species_indices >= 0) & (species_indices < NUM_SPECIES)]

        if self.fixed_first_value in species_indices:
            species_indices = np.concatenate((
                [self.fixed_first_value],
                species_indices[species_indices != self.fixed_first_value],
            ))
        else:
            species_indices = np.concatenate(([self.fixed_first_value], species_indices))

        proportions = np.clip(X[4:], 0.02, None)

        while True:
            proportions /= np.sum(proportions)
            under_min = proportions < (0.02 - 1e-8)
            if not np.any(under_min):
                break
            proportions[under_min] = 0.02
            excess = 1 - np.sum(proportions)
            proportions[~under_min] += excess / np.sum(~under_min)

        return species_indices, np.round(proportions, 3)

    def _evaluate(self, X, out, *args, **kwargs):
        n_samples = X.shape[0]
        F = np.zeros(n_samples)
        G = np.zeros((n_samples, len(PROPERTY_CONSTRAINTS) + 1))

        for i in range(n_samples):
            try:
                selected_species, proportions = self.decode_solution(X[i])
                if len(proportions) != len(selected_species):
                    F[i] = G[i, :] = 1e6
                    continue

                candidate_key = (tuple(selected_species), tuple(proportions.round(3)))
                if candidate_key in self.logger.evaluated_candidates:
                    F[i] = G[i, :] = 1e6
                    continue

                if any(s not in species_database_names.index for s in selected_species):
                    raise ValueError(f"{selected_species} contains invalid species indices.")

                properties = calculate_fuel_blending_properties(
                    proportions, selected_species, species_database_names, species_database
                )

                input_data = pd.DataFrame({"CHEMKIN": input_names, "prop": 0.0})
                for idx in range(5):
                    input_data.loc[input_data["CHEMKIN"] == species_database["CHEMKIN"].loc[selected_species[idx]], "prop"] = proportions[idx]
                input_data_T = input_data.set_index("CHEMKIN").T.reset_index(drop=True)

                F[i] = merit_function_3(input_data_T)

                for j, (prop, (lo, hi)) in enumerate(PROPERTY_CONSTRAINTS.items()):
                    v = properties[prop]
                    G[i, j] = max(lo - v, 0) + max(v - hi, 0)
                G[i, -1] = abs(np.sum(proportions) - 1)

            except Exception as e:
                print(f"Error evaluating candidate {i}: {e}")
                F[i] = G[i, :] = 1e6

        out["F"] = F
        out["G"] = G


class CandidateLogger:
    def __init__(self, problem):
        self.problem = problem
        self.data = []
        self.evaluated_candidates = set()
        self.min_valid_candidates = 1

    def log(self, res):
        X = res.pop.get("X")
        F = res.pop.get("F")
        G = res.pop.get("G")

        for i in range(len(X)):
            candidate_key = tuple(X[i].round(6))
            if candidate_key in self.evaluated_candidates:
                continue
            self.evaluated_candidates.add(candidate_key)

            if np.all(G[i] <= 0):
                selected_species, proportions = self.problem.decode_solution(X[i])
                if len(selected_species) == 0:
                    continue
                properties = calculate_fuel_blending_properties(
                    proportions, selected_species, species_database_names, species_database
                )
                candidate = {
                    "generation":         res.algorithm.n_gen,
                    "selected_species":   selected_species.tolist(),
                    "proportions":        proportions.tolist(),
                    "properties":         properties,
                    "objective":          float(F[i]),
                    "X_array":            X[i].tolist(),
                    "fixed_species_name": species_database_names[self.problem.fixed_first_value],
                }
                if candidate not in self.data:
                    self.data.append(candidate)

    def ensure_minimum_valid_candidates(self, algorithm, problem):
        while len(self.data) < self.min_valid_candidates:
            print(f"Generating additional candidates to reach {self.min_valid_candidates} valid ones...")
            res = minimize(problem, algorithm, termination=("n_gen", 50), verbose=True)
            self.log(res)

    def save_to_file(self, path):
        with open(path, "w") as f:
            json.dump(self.data, f, indent=4)


class EnhancedMutation(Mutation):
    def __init__(self, mutation_prob, bounds):
        super().__init__()
        self.mutation_prob = mutation_prob
        self.bounds = bounds

    def _do(self, problem, X, **kwargs):
        X_mutated = X.copy()
        for i in range(X_mutated.shape[0]):
            if np.random.rand() < self.mutation_prob:
                for j in range(5):
                    if np.random.rand() < self.mutation_prob:
                        X_mutated[i, j] = np.random.uniform(self.bounds[j][0], self.bounds[j][1])
        return X_mutated


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    for fixed_first_value in range(21, len(species_database_names)):
        print(f"Running GA for fixed first value: {fixed_first_value}")

        candidate_logger = CandidateLogger(None)
        problem = MixtureOptimizationProblem(candidate_logger, fixed_first_value)
        candidate_logger.problem = problem

        algorithm = GA(
            pop_size=100,
            crossover_prob=0.9,
            mutation=EnhancedMutation(
                mutation_prob=0.9,
                bounds=[(0.0, 1.0)] * 4 + [(0.02, 1.0)] * 5,
            ),
            eliminate_duplicates=True,
        )

        res = minimize(problem, algorithm, termination=("n_gen", 300), verbose=True)
        candidate_logger.log(res)
        candidate_logger.ensure_minimum_valid_candidates(algorithm, problem)

        out_path = _OUT_DIR / f"results_fixed_value_{fixed_first_value}.json"
        candidate_logger.save_to_file(out_path)
        print(f"  Saved {len(candidate_logger.data)} candidates → {out_path}")
