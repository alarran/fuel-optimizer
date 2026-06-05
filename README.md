# The Fuel Optimizer: A data-driven numerical framework for formulation of  aviation turbine fuel

A Synthetic Aviation Turbine Fuel (SATF) blend optimizer that uses pre-trained neural networks and a Genetic Algorithm (GA) to find fuel formulations that minimize aircraft engine emissions while satisfying fuel property constraints. The optimizer emphasizes **exploration over exploitation** — producing diverse high-quality solutions to map the SATF design space rather than converging on a single optimum.

---

## Repository Structure

```
fuel-optimizer/
├── data/
│   ├── database/
│   │   ├── no_oxygenates/             # SAF blend database without oxygenates (2025-12)
│   │   ├── oxygenates/                # SAF blend database with oxygenates (2025-01)
│   │   └── validation/                # Optimum blend 1D reactor performance data
│   ├── models-2025-Oxy/               # Pre-trained NN model for 2025 oxygenates scenario
│   ├── models-2026-NoOxy/             # Pre-trained NN model for 2026 no-oxygenates scenario
│   ├── GA-2025-Oxy/                   # GA results for 2025 oxygenates scenario
│   │   ├── MF1/NoConstraints/         # JSON runs only (no aggregated CSVs)
│   │   ├── MF2/NoConstraints/
│   │   └── MF3/NoConstraints/
│   └── GA-2026-NoOxy/                 # GA results for 2026 no-oxygenates scenario
│       ├── MF2/
│       │   ├── NoConstraints/
│       │   └── Swell+Olefinas/
│       └── MF3/
│           ├── NoConstraints/
│           └── Swell+Olefinas/
├── fuel_optimizer/                    # Python utility modules
│   ├── utils.py
│   ├── plot_utils.py
│   ├── plots.py
│   ├── summary_statistics.py
│   ├── FuelBlendPrope_olefins_swell.py
│   └── polyfix.py
├── figures_paper/                     # Publication-ready figures (SVG, PDF)
├── results/
│   ├── plots/                         # Generated visualizations
│   │   ├── GA-2025-Oxy/
│   │   │   ├── MF2/NoConstraints/
│   │   │   └── MF3/NoConstraints/
│   │   └── GA-2026-NoOxy/
│   │       ├── MF2/NoConstraints/
│   │       ├── MF2/Swell+Olefinas/
│   │       ├── MF3/NoConstraints/
│   │       └── MF3/Swell+Olefinas/
│   └── optimal blends.xlsx            # Summary of top blends across scenarios
├── Analysis_Optimizer.ipynb           # Main GA results analysis
├── Analysis_Optimizer_new.ipynb       # Updated/experimental GA analysis
├── AnalysisModel.ipynb                # Neural network validation
├── AnalysisDatabase.ipynb             # SAF database exploration
└── Validation_plots.ipynb             # Model validation figures
```

---

## Data

### `data/database/`

Each scenario folder contains three linked CSV files plus component metadata:

| File | Contents |
|------|----------|
| `SAF Database Valid Blend Composition...csv` | Component blend fractions |
| `SAF Database Valid Blend Properties...csv` | Physical properties (density, flash point, viscosity, distillation) |
| `SAF Database Valid Blend Results...csv` | Combustion emissions (PN, PM, NO, NO2, CO) |
| `Fuel Component Database...xlsx` | Component properties and molecular classification |
| `species_database.xlsx` | CHEMKIN name mapping per species (present in both folders) |

The `no_oxygenates/` folder additionally includes a seal-swelling variant of the component database (`...seal swelling...xlsx`). The `oxygenates/` folder includes `generate_database.ipynb`, which documents how the blend database was generated.

`data/database/validation/` contains `20260128_Optimum_blends_1D_reactor_perofrmance.xlsx` with 1D reactor performance data for the top GA-identified blends.

### `data/models-2025-Oxy/` and `data/models-2026-NoOxy/`

Each folder contains a fully trained neural network and its associated scalers:

| File | Description |
|------|-------------|
| `model_*.h5` | Trained Keras model |
| `scaler_data_*.pkl` / `scaler_inputs*.pkl` | Input feature scaler (joblib) |
| `scaler_target_*.pkl` | Output target scaler (joblib) |
| `std_database*.xlsx` | Standard deviations for merit function normalization |
| `JetA_Results.csv` | Jet A baseline emissions for relative comparison (present in both folders) |

### `data/GA-2025-Oxy/` and `data/GA-2026-NoOxy/`

GA optimization results organized by **Merit Function** and **Constraint Mode**.

**Merit Functions:**

| ID | Objective |
|----|-----------|
| MF1 | Single-objective (2025-Oxy only) |
| MF2 | Minimizes CO and NOx relative to Jet A |
| MF3 | Minimizes particle number (PN), particle mass (PM), and NOx relative to Jet A |

**Constraint Modes** (subdirectories within each MF):

| Directory | Description |
|-----------|-------------|
| `NoConstraints/` | Unconstrained optimization |
| `Swell+Olefinas/` | Optimization with seal swelling and olefin content constraints (2026-NoOxy only) |

Each directory contains:
- `results_fixed_value_<n>.json` — Individual GA run output (one per fixed-species scenario)
- `MF_*.csv` — Aggregated results across all runs (absent in MF1/NoConstraints)
- `MF_*_limited_5.csv` — Top-5 filtered subset of results (absent in MF1/NoConstraints)

---

## Python Utilities — `fuel_optimizer/`

| Module | Key Functions |
|--------|--------------|
| `utils.py` | Load species/component data from XLSX; load GA JSON results; build pandas DataFrames; load model and predict |
| `plot_utils.py` | Low-level matplotlib helpers shared across plotting modules |
| `plots.py` | Merit function plots, model prediction overlays, performance dashboards |
| `summary_statistics.py` | Descriptive statistics for GA runs and database comparisons |
| `FuelBlendPrope_olefins_swell.py` | Fuel blend property calculations including olefin content and seal swelling index |
| `polyfix.py` | Polynomial correction utilities |

---

## Notebooks

| Notebook | Purpose |
|----------|---------|
| `Analysis_Optimizer.ipynb` | Load GA results, analyze optimization performance, visualize optimal fuel compositions and merit function trade-offs |
| `Analysis_Optimizer_new.ipynb` | Updated/experimental version of the GA analysis notebook |
| `AnalysisModel.ipynb` | Validate the neural network models — R², RMSE, MAE, predicted vs. actual emissions, feature importance |
| `AnalysisDatabase.ipynb` | Explore the SAF blend database — statistical characterization of the fuel composition space |
| `Validation_plots.ipynb` | Generate publication-ready model validation figures |

---

## Results

### `results/plots/`

Generated figures are organized under `results/plots/GA-2025-Oxy/` and `results/plots/GA-2026-NoOxy/`, mirroring the GA data structure (e.g., `MF3/Swell+Olefinas/`). Key plot types per subdirectory:

- `MF_analysis.png` — Merit function value distributions across runs
- `species_boxplot.png` / `species_proportions_analysis.png` — Blend composition statistics
- `proportion_vs_objective.png` / `proportion_vs_min_objective.png` — Component fraction vs. objective trade-offs
- `objective_by_class.png` — Objective breakdown by fuel component class
- `properties_vs_objective.png` — Physical property vs. objective correlations
- `top_blends_species.png` — Component breakdown for top-performing blends
- `correlation_heatmap.png` — Cross-variable correlation matrix

Top-level files in `results/plots/`:

- `predicted_vs_actual.png` / `predicted_vs_actual_emissions.png` — Model validation outputs
- `LTO_emissions_scatter.png` / `LTO_emissions_scatter.svg` — LTO cycle emissions scatter plots

### `results/optimal blends.xlsx`

Summary spreadsheet of top blends identified across all scenarios and merit functions.

### `figures_paper/`

Publication-ready figures (SVG and PDF) for the associated manuscript, including scenario diagrams, surrogate model performance plots, and composition/objective trade-off figures.
