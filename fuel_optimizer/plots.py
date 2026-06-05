import pandas as pd
import numpy as np
import tensorflow as tf
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import ScalarFormatter
from matplotlib.patches import Patch
import seaborn as sns

sns.set_theme(font_scale=1.5,style="whitegrid",font='serif') 
mpl.rcParams['mathtext.fontset'] = 'cm'  # Computer Modern (LaTeX default)
mpl.rcParams['font.family'] = 'serif'    # LaTeX-like font

from pathlib import Path
_REPO_ROOT = Path(__file__).parent.parent
_PLOTS_DIR = _REPO_ROOT / 'results' / 'plots'

def plot_model_performance(y_true, y_pred, feature_names):
    """
    Create comprehensive plots for model performance analysis
    """
    n_features = y_true.shape[1]
    
    # 1. Predicted vs Actual for each output 
    n_cols = min(3, n_features)
    n_rows = int(np.ceil(n_features / n_cols))

    fig1, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows), dpi=300)
    if n_features == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for i, (ax, feature) in enumerate(zip(axes[:n_features], feature_names)):
        min_val = min(y_true[:, i].min(), y_pred[:, i].min())
        max_val = max(y_true[:, i].max(), y_pred[:, i].max())

        # Error boundaries: ±5% (solid) and ±10% (dashed)
        x_band = np.linspace(min_val, max_val, 200)
        # ±5% error (solid black)
        ax.plot(x_band,x_band * 0.95,color='black',linewidth=2,linestyle='-',label='±5% error')
        ax.plot(x_band,x_band * 1.05,color='black',linewidth=2,linestyle='-')
        # ±10% error (dashed black)
        ax.plot(x_band,x_band * 0.90,color='black',linewidth=2,linestyle='--',label='±10% error')
        ax.plot(x_band,x_band * 1.10,color='black',linewidth=2,linestyle='--')

        ax.scatter(y_true[:, i], y_pred[:, i],alpha=0.5, s=50,color='#5FA8FC', edgecolor='#5FA8FC', linewidth=1)
        ax.plot([min_val, max_val], [min_val, max_val],color='red', lw=3, linestyle='--')
  
        r2 = r2_score(y_true[:, i], y_pred[:, i])
        rmse = np.sqrt(mean_squared_error(y_true[:, i], y_pred[:, i]))
        mae = mean_absolute_error(y_true[:, i], y_pred[:, i])

        if i < n_cols and i < 3:
            formatter = ScalarFormatter(useMathText=True)
            formatter.set_powerlimits((-2, 2))
            ax.xaxis.set_major_formatter(formatter)
            ax.yaxis.set_major_formatter(formatter)
            ax.xaxis.get_offset_text().set_fontsize(10)
            ax.yaxis.get_offset_text().set_fontsize(10)

        ax.tick_params(axis='both', labelsize=12)
        ax.set_xlabel('Real Values', fontsize=12)
        ax.set_ylabel('Predicted Values', fontsize=12)
        ax.set_title(f'{feature}\nR² = {r2:.3f}, RMSE = {rmse:.2e}',fontsize=12)
        ax.set_xlim([min_val, max_val])
        ax.set_ylim([min_val, max_val])

        ax.spines['bottom'].set_color('black')
        ax.spines['top'].set_color('black')
        ax.spines['left'].set_color('black')
        ax.spines['right'].set_color('black')
        ax.tick_params(axis='both', which='major', direction='out',bottom=True, top=False, left=True, right=False,length=7, width=1, colors='black')
        ax.grid(True, alpha=0.7, linestyle=':')
        leg = ax.legend(frameon=True, fontsize=10)
        leg.get_frame().set_edgecolor('black')

    for j in range(n_features, len(axes)):
        axes[j].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(_PLOTS_DIR / 'predicted_vs_actual.png', dpi=300, bbox_inches='tight')
    plt.show()
    

_EMISSIONS_COLS = {
    'particle_mass_flow_rate_bulk_kg_sec': 'PM',
    'total_particle_number_density_1_cm3': 'PN',
    'NO_mole_fraction': 'NO',
    'CO_mole_fraction': 'CO',
}

def plot_model_performance_emissions(y_true, y_pred, feature_names):
    """
    Predicted vs actual plots for PM, PN, NO, and CO only.
    """
    feature_names = list(feature_names)
    indices, labels = [], []
    for col, label in _EMISSIONS_COLS.items():
        if col in feature_names:
            indices.append(feature_names.index(col))
            labels.append(label)

    fig, axes = plt.subplots(2, 2, figsize=(12, 12), dpi=300)
    axes = axes.flatten()

    for ax, idx, label in zip(axes, indices, labels):
        yt = y_true[:, idx]
        yp = y_pred[:, idx]
        min_val = min(yt.min(), yp.min())
        max_val = max(yt.max(), yp.max())

        x_band = np.linspace(min_val, max_val, 200)
        ax.plot(x_band, x_band * 0.95, color='black', linewidth=2, linestyle='-', label='±5% error')
        ax.plot(x_band, x_band * 1.05, color='black', linewidth=2, linestyle='-')
        ax.plot(x_band, x_band * 0.90, color='black', linewidth=2, linestyle='--', label='±10% error')
        ax.plot(x_band, x_band * 1.10, color='black', linewidth=2, linestyle='--')

        ax.scatter(yt, yp, alpha=0.5, s=50, color='#5FA8FC', edgecolor='#5FA8FC', linewidth=1)
        ax.plot([min_val, max_val], [min_val, max_val], color='red', lw=3, linestyle='--')

        r2   = r2_score(yt, yp)
        rmse = np.sqrt(mean_squared_error(yt, yp))

        formatter = ScalarFormatter(useMathText=True)
        formatter.set_powerlimits((-2, 2))
        ax.xaxis.set_major_formatter(formatter)
        ax.yaxis.set_major_formatter(formatter)
        ax.xaxis.get_offset_text().set_fontsize(18)
        ax.yaxis.get_offset_text().set_fontsize(18)

        ax.tick_params(axis='both', labelsize=18)
        ax.set_xlabel('Real Values', fontsize=20)
        ax.set_ylabel('Predicted Values', fontsize=20)
        ax.set_title(f'{label}\nR² = {r2:.3f}, RMSE = {rmse:.2e}', fontsize=22)
        ax.set_xlim([min_val, max_val])
        ax.set_ylim([min_val, max_val])

        for spine in ax.spines.values():
            spine.set_color('black')
        ax.tick_params(axis='both', which='major', direction='out', bottom=True, top=False,
                       left=True, right=False, length=7, width=1, colors='black')
        ax.grid(True, alpha=0.7, linestyle=':')
        leg = ax.legend(frameon=True, fontsize=16)
        leg.get_frame().set_edgecolor('black')

    plt.tight_layout()
    plt.savefig(_PLOTS_DIR / 'predicted_vs_actual_emissions.svg', dpi=300, bbox_inches='tight')
    plt.show()


def summary_model_performance(y_true, y_pred, feature_names):
    """
    Print summary for model performance analysis
    """
    print("\n" + "="*70)
    print("MODEL PERFORMANCE METRICS")
    print("="*70)
    for i, feature in enumerate(feature_names):
        r2 = r2_score(y_true[:, i], y_pred[:, i])
        rmse = np.sqrt(mean_squared_error(y_true[:, i], y_pred[:, i]))
        mae = mean_absolute_error(y_true[:, i], y_pred[:, i])
        mape = np.mean(np.abs((y_true[:, i] - y_pred[:, i]) / y_true[:, i]+1e-3)) * 100
        
        print(f"\n{feature}:")
        print(f"  R² Score:  {r2:.6f}")
        print(f"  RMSE:      {rmse:.6f}")
        print(f"  MAE:       {mae:.6f}")
        print(f"  MAPE:      {mape:.2f}%")
    print("="*70 + "\n")


def feature_importance_analysis(model, X, y_true, input_names, output_names):
    """Analyze which input features most affect predictions"""
    baseline_pred = model.predict(X, verbose=0)
    baseline_error = np.mean([mean_squared_error(y_true[:, i], baseline_pred[:, i]) 
                              for i in range(y_true.shape[1])])
    
    importances = {}
    for i, feature in enumerate(input_names):
        X_permuted = X.copy()
        np.random.shuffle(X_permuted[:, i])
        
        permuted_pred = model.predict(X_permuted, verbose=0)
        permuted_error = np.mean([mean_squared_error(y_true[:, i], permuted_pred[:, i]) 
                                  for i in range(y_true.shape[1])])
        
        importances[feature] = (permuted_error - baseline_error) / baseline_error * 100
    
    # Sort and plot
    sorted_features = sorted(importances.items(), key=lambda x: abs(x[1]), reverse=True)
    features, importance_values = zip(*sorted_features[:20])  # Top 20
    
    fig, ax = plt.subplots(figsize=(6, 6))
    colors = ['red' if x < 0 else 'green' for x in importance_values]
    bars = ax.barh(range(len(features)), importance_values, color=colors, alpha=0.7, edgecolor='black')
    
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels(features, fontsize=10)
    ax.set_xlabel('Importance (% change in MSE)', fontweight='bold')
    ax.set_title('Top 20 Input Feature Importance\n(Permutation-based)', fontweight='bold')
    ax.axvline(x=0, color='black', linestyle='-', lw=1)

    ax.spines['bottom'].set_color('black')
    ax.spines['top'].set_color('black')
    ax.spines['left'].set_color('black')
    ax.spines['right'].set_color('black')
    ax.tick_params(axis='both', which='major', direction='out',bottom=True, top=False, left=True, right=False,length=7, width=1, colors='black')
    ax.grid(True, alpha=0.7, linestyle=':')
    
    plt.tight_layout()
    plt.savefig(_PLOTS_DIR / 'feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return importances

# ============================================================================
# 1. MERIT FUNCTION ANALYSIS
# ============================================================================
def plot_objective_analysis(df, cons, mf, ga_folder):
    """Comprehensive objective value analysis"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), dpi=300)
    
    # 1. Distribution of objectives
    ax1 = axes[0, 0]

    if '2026' in ga_folder:
            # ax1.set_xlim([-3.2,2])
            # bins1 = np.arange(df['MF'].min(),df['MF'].max() + 0.2,0.2)
            ax1.set_xlim([-0.5,0.5])
            ax1.set_ylim([0,500])
            bins1 = np.arange(df['MF'].min(),df['MF'].max() + 0.05,0.05)
    elif '2025' in ga_folder: 
        bins1 = np.arange(df['objective'].min(),df['objective'].max() + 0.05,0.05)
        # ax1.set_xlim([-1.5,0.5])
        ax1.set_xlim([-3.5,1.2])
        ax1.set_ylim([0,2200])

    ax1.hist(df['objective'].dropna(),bins=bins1,alpha=1,edgecolor='black', color='#93CCED')
    ax1.axvline(df['objective'].mean(), color='#D72B5F', linestyle='-', lw=2, 
                label=f'Mean: {df["objective"].mean():.3f}')
    ax1.axvline(df['objective'].min(), color='#D72B5F', linestyle=':', lw=2,
                label=f'Min: {df["objective"].min():.3f}')
    
    ax1.set_xlabel('Merit Function [-]', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax1.set_title('Genetic Algorithm', fontsize=14, fontweight='bold')

    ax1.spines['bottom'].set_color('black')
    ax1.spines['top'].set_color('black')
    ax1.spines['left'].set_color('black')
    ax1.spines['right'].set_color('black')
    ax1.tick_params(axis='both',which='major',direction='out', bottom=True,top=False,left=True,right=False,length=7,width=1,colors='black')
    ax1.grid(True, alpha=0.7, linestyle=':')


    leg = ax1.legend(frameon=True)
    leg.get_frame().set_edgecolor('black')
    
    # 2. Distribution of MF (if available)
    ax2 = axes[0, 1]
    if 'MF' in df.columns and df['MF'].notna().any():
        if '2026' in ga_folder:
            # ax2.set_xlim([-3.2,2])
            # bins2 = np.arange(df['MF'].min(),df['MF'].max() + 0.2,0.2)
            ax2.set_xlim([-0.5,0.5])
            ax2.set_ylim([0,500])
            bins2 = np.arange(df['MF'].min(),df['MF'].max() + 0.05,0.05)
        elif '2025' in ga_folder: 
            bins2 = np.arange(df['MF'].min(),df['MF'].max() + 0.05,0.05)
            # ax2.set_xlim([-1.5,0.5])
            ax2.set_xlim([-3.5,1.2])
            ax2.set_ylim([0,500])
    
        ax2.hist(df['MF'].dropna(),bins=bins2,alpha=1,edgecolor='black',color='#A2D470')
        ax2.axvline(df['MF'].mean(), color='#D72B5F', linestyle='-', lw=2, 
                    label=f'Mean: {df["MF"].mean():.3f}')
        ax2.axvline(df['MF'].min(), color='#D72B5F', linestyle=':', lw=2,
                    label=f'Min: {df["MF"].min():.3f}')
        
        ax2.set_xlabel('Merit Function [-]', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Frequency', fontsize=12, fontweight='bold')
        ax2.set_title('Database', fontsize=14, fontweight='bold')

        ax2.spines['bottom'].set_color('black')
        ax2.spines['top'].set_color('black')
        ax2.spines['left'].set_color('black')
        ax2.spines['right'].set_color('black')
        ax2.tick_params(axis='both',which='major',direction='out', bottom=True,top=False,left=True,right=False,length=7,width=1,colors='black')
        ax2.grid(True, alpha=0.7, linestyle=':')

    leg = ax2.legend(frameon=True)
    leg.get_frame().set_edgecolor('black')

    # 3. Normalized overlapping distributions
    ax3 = axes[1, 0]
    if 'MF' in df.columns and df['MF'].notna().any():
        ax3.hist(df['objective'].dropna(), bins=bins1, alpha=1, edgecolor='black', 
                color='#93CCED', label='Objective', density=True)
        ax3.hist(df['MF'].dropna(), bins=bins2, alpha=1, edgecolor='black', 
                color='#A2D470', label='MF', density=True)

        ax3.set_xlabel('Merit Function [-]', fontsize=12, fontweight='bold')
        ax3.set_ylabel('Density', fontsize=12, fontweight='bold')
        ax3.set_title('Normalized Distribution Comparison', fontsize=14, fontweight='bold')
        leg = ax3.legend(['GA','DB'],frameon=True)
        leg.get_frame().set_edgecolor('black')

        ax3.spines['bottom'].set_color('black')
        ax3.spines['top'].set_color('black')
        ax3.spines['left'].set_color('black')
        ax3.spines['right'].set_color('black')
        ax3.tick_params(axis='both',which='major',direction='out', bottom=True,top=False,left=True,right=False,length=7,width=1,colors='black')
        ax3.grid(True, alpha=0.7, linestyle=':')
        
        ax3.grid(True, alpha=0.3, axis='y')
        ax3.set_xlim([-0.5,0.5])

    # 4. Box plot comparison
    ax4 = axes[1, 1]
    if 'MF' in df.columns and df['MF'].notna().any():
        data_to_plot = [df['objective'].dropna(), df['MF'].dropna()]
        labels = ['GA', 'DB']
        
        bp = ax4.boxplot(data_to_plot, tick_labels=labels, patch_artist=True, 
                        notch=True, showmeans=False,medianprops=dict(color='#D72B5F', linewidth=1))
        
        colors = ['#93CCED', '#A2D470']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax4.set_ylabel('Value', fontsize=12, fontweight='bold')

        ax4.spines['bottom'].set_color('black')
        ax4.spines['top'].set_color('black')
        ax4.spines['left'].set_color('black')
        ax4.spines['right'].set_color('black')
        ax4.tick_params(axis='both',which='major',direction='out', bottom=True,top=False,left=True,right=False,length=7,width=1,colors='black')
        ax4.grid(True, alpha=0.7, linestyle=':')
        
        obj_stats = f"μ={df['objective'].mean():.3f}, σ={df['objective'].std():.3f}"
        mf_stats = f"μ={df['MF'].mean():.3f}, σ={df['MF'].std():.3f}"
        ax4.text(0.07, 0.9, f'Genetic Algorithm: {obj_stats}\nDatabase: {mf_stats}', 
                transform=ax4.transAxes, fontsize=14,
                verticalalignment='top', bbox=dict(boxstyle='round', 
                facecolor='white', alpha=0.7, edgecolor='black'))
    
    plt.tight_layout()
    plt.savefig(_PLOTS_DIR / ga_folder / mf / cons / 'MF_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_ga_vs_db_boxplot(df, cons, mf, ga_folder):
    """Standalone boxplot comparing GA objective vs database MF."""
    if 'MF' not in df.columns or not df['MF'].notna().any():
        print("No MF column available for comparison.")
        return

    fig, ax = plt.subplots(figsize=(5, 6), dpi=300)

    data_to_plot = [df['objective'].dropna(), df['MF'].dropna()]
    labels = ['GA', 'DB']

    bp = ax.boxplot(data_to_plot, tick_labels=labels, patch_artist=True,
                    notch=True, showmeans=False,
                    medianprops=dict(color='#D72B5F', linewidth=1))

    colors = ['#93CCED', '#A2D470']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    obj_stats = f"μ={df['objective'].mean():.3f}, σ={df['objective'].std():.3f}"
    mf_stats  = f"μ={df['MF'].mean():.3f}, σ={df['MF'].std():.3f}"
    ax.text(0.07, 0.97, f'Genetic Algorithm: {obj_stats}\nDatabase: {mf_stats}',
            transform=ax.transAxes, fontsize=11,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.7, edgecolor='black'))

    ax.set_ylabel('Merit Function [-]', fontsize=13, fontweight='bold')
    ax.spines['bottom'].set_color('black')
    ax.spines['top'].set_color('black')
    ax.spines['left'].set_color('black')
    ax.spines['right'].set_color('black')
    ax.tick_params(axis='both', which='major', direction='out', bottom=True, top=False,
                   left=True, right=False, length=7, width=1, colors='black')
    ax.grid(True, alpha=0.7, linestyle=':')

    plt.tight_layout()
    plt.savefig(_PLOTS_DIR / ga_folder / mf / cons / 'ga_vs_db_boxplot.png', dpi=300, bbox_inches='tight')
    plt.show()

# ============================================================================
# 2. PROPERTIES ANALYSIS
# ============================================================================
def plot_properties_analysis(df, cons, mf, ga_folder):
    """Analyze how properties relate to objective"""
    # Get property columns
    property_cols = [col for col in df.columns if '[' in col and ']' in col]
    
    n_props = len(property_cols)
    n_cols = min(4, n_props)
    n_rows = int(np.ceil(n_props / n_cols))
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 5*n_rows), dpi=300)
    if n_props == 1:
        axes = np.array([axes])
    axes = axes.flatten() if n_props > 1 else axes
    
    for i, prop in enumerate(property_cols):
        ax = axes[i]
        scatter = ax.scatter(df[prop], df['objective'], alpha=0.6, s=30, 
                           edgecolors='black', linewidth=0.5, color='steelblue')
        z = np.polyfit(df[prop].dropna(), df['objective'][df[prop].notna()], 1)
        p = np.poly1d(z)
        x_trend = np.linspace(df[prop].min(), df[prop].max(), 100)
        ax.plot(x_trend, p(x_trend), "r--", lw=3, alpha=0.8, label='Trend')

        corr = df[prop].corr(df['objective'])
        
        ax.set_xlabel(prop, fontsize=10, fontweight='bold')
        ax.set_ylabel('Merit Functiong [-]', fontsize=10, fontweight='bold')
        ax.set_title(f'{prop}\nCorrelation: {corr:.3f}', fontsize=11, fontweight='bold')
        leg = ax.legend(frameon=True)
        leg.get_frame().set_edgecolor('black')


        ax.spines['bottom'].set_color('black')
        ax.spines['top'].set_color('black')
        ax.spines['left'].set_color('black')
        ax.spines['right'].set_color('black')
        ax.tick_params(axis='both',which='major',direction='out', bottom=True,top=False,left=True,right=False,length=7,width=1,colors='black')
        ax.grid(True, alpha=0.7, linestyle=':')
    
    for j in range(n_props, len(axes)):
        axes[j].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(_PLOTS_DIR / ga_folder / mf / cons / 'properties_vs_objective.png', dpi=300, bbox_inches='tight')
    plt.show()

# ============================================================================
# 3. SPECIES AND PROPORTIONS ANALYSIS
# ============================================================================
def plot_species_proportions(data, species_dict, cons, mf,ga_folder):
    """Analyze species selection and their proportions with actual names"""
    
    species_proportions = {}
    species_objectives = {}
    
    for item in data:
        for species_idx, proportion in zip(item['selected_species'], item['proportions']):
            species_name = species_dict.get(species_idx, f'Unknown_{species_idx}')
            
            if species_name not in species_proportions:
                species_proportions[species_name] = []
                species_objectives[species_name] = []
            species_proportions[species_name].append(proportion)
            species_objectives[species_name].append(item['objective'])
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=300)
    
    # 1. Species frequency
    ax1 = axes[0, 0]
    species_counts = {k: len(v) for k, v in species_proportions.items()}
    sorted_species = sorted(species_counts.items(), key=lambda x: x[1], reverse=True)
    
    species_names = [s[0] for s in sorted_species[:20]]  # Top 20
    counts = [s[1] for s in sorted_species[:20]]
    
    bars = ax1.barh(range(len(species_names)), counts, color='#93CCED', 
                    edgecolor='black', alpha=0.7)
    ax1.set_yticks(range(len(species_names)))
    ax1.set_yticklabels(species_names, fontsize=10)
    ax1.set_xlabel('Frequency (times selected)', fontsize=12, fontweight='bold')
    ax1.set_title('Top 20 by Frequency', fontsize=14, fontweight='bold')

    ax1.spines['bottom'].set_color('black')
    ax1.spines['top'].set_color('black')
    ax1.spines['left'].set_color('black')
    ax1.spines['right'].set_color('black')
    ax1.tick_params(axis='both',which='major',direction='out', bottom=True,top=False,left=True,right=False,length=7,width=1,colors='black')
    ax1.grid(True, alpha=0.7, linestyle=':')

    for _, bar in enumerate(bars):
        width = bar.get_width()
        ax1.text(width+20, bar.get_y() + bar.get_height()/2, f'{int(width)}',
                ha='left', va='center', fontsize=9, fontweight='bold')
    
    # 2. Average proportion by species
    ax2 = axes[0, 1]
    species_avg_prop = {k: np.mean(v) for k, v in species_proportions.items()}
    sorted_props = sorted(species_avg_prop.items(), key=lambda x: x[1], reverse=True)
    
    prop_species = [s[0] for s in sorted_props[:20]]
    avg_props = [s[1] for s in sorted_props[:20]]
    
    bars2 = ax2.barh(range(len(prop_species)), avg_props, color='#93CCED', 
                     edgecolor='black', alpha=0.7)
    ax2.set_yticks(range(len(prop_species)))
    ax2.set_yticklabels(prop_species, fontsize=10)
    ax2.set_xlabel('Average Proportion', fontsize=12, fontweight='bold')
    ax2.set_title('Top 20 by Average Proportion', fontsize=14, fontweight='bold')
    
    ax2.spines['bottom'].set_color('black')
    ax2.spines['top'].set_color('black')
    ax2.spines['left'].set_color('black')
    ax2.spines['right'].set_color('black')
    ax2.tick_params(axis='both',which='major',direction='out', bottom=True,top=False,left=True,right=False,length=7,width=1,colors='black')
    ax2.grid(True, alpha=0.7, linestyle=':')
    
    for _, bar in enumerate(bars2):
        width = bar.get_width()
        ax2.text(width+0.005, bar.get_y() + bar.get_height()/2, f'{width:.3f}',
                ha='left', va='center', fontsize=9, fontweight='bold')
    
    # 3. Species proportions boxplot (top species)
    ax3 = axes[1, 0]
    top_species = [s[0] for s in sorted_species[:10]]
    box_data = [species_proportions[s] for s in top_species]
    
    bp = ax3.boxplot(box_data, tick_labels=top_species, patch_artist=True, medianprops=dict(color='#D72B5F', linewidth=3))
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
        patch.set_alpha(0.7)
    
    ax3.set_xlabel('Species', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Proportion', fontsize=12, fontweight='bold')
    ax3.set_title('Top 10 by Proportion', fontsize=14, fontweight='bold')
    
    ax3.spines['bottom'].set_color('black')
    ax3.spines['top'].set_color('black')
    ax3.spines['left'].set_color('black')
    ax3.spines['right'].set_color('black')
    ax3.tick_params(axis='both',which='major',direction='out', bottom=True,top=False,left=True,right=False,length=7,width=1,colors='black')
    ax3.grid(True, alpha=0.7, linestyle=':')

    plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # 4. Average objective by species
    ax4 = axes[1, 1]
    species_avg_obj = {k: np.mean(v) for k, v in species_objectives.items()}
    sorted_obj = sorted(species_avg_obj.items(), key=lambda x: x[1])
    
    obj_species = [s[0] for s in sorted_obj[:10]]
    avg_objs = [s[1] for s in sorted_obj[:10]]
    
    colors = ['#93CCED' if x < np.median(avg_objs) else '#93CCED' for x in avg_objs]
    bars3 = ax4.barh(range(len(obj_species)), avg_objs, color=colors, 
                     edgecolor='black', alpha=0.7)
    ax4.set_yticks(range(len(obj_species)))
    ax4.set_yticklabels(obj_species, fontsize=12)
    ax4.set_xlabel('Average Merit Function', fontsize=12, fontweight='bold')
    ax4.set_title('Top 10 by Merit Function', fontsize=14, fontweight='bold')
    ax4.set_xlim([-3.2,-2])
    
    ax4.spines['bottom'].set_color('black')
    ax4.spines['top'].set_color('black')
    ax4.spines['left'].set_color('black')
    ax4.spines['right'].set_color('black')
    ax4.tick_params(axis='both',which='major',direction='out', bottom=True,top=False,left=True,right=False,length=7,width=1,colors='black')
    ax4.grid(True, alpha=0.7, linestyle=':')
    
    for _, bar in enumerate(bars3):
        width = bar.get_width()
        ax4.text(width-0.01, bar.get_y() + bar.get_height()/2, f'{width:.3f}',
                ha='left' if width > 0 else 'right', va='center', 
                fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(_PLOTS_DIR / ga_folder / mf / cons / 'species_proportions_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

# ============================================================================
# 4. CORRELATION HEATMAP (Properties + Objective)
# ============================================================================
def plot_correlation_heatmap(df, cons, mf,ga_folder):
    """Create correlation heatmap of all numerical properties and objective"""
    property_cols = [col for col in df.columns if '[' in col and ']' in col]
    cols_to_correlate = property_cols + ['objective']
    
    corr_matrix = df[cols_to_correlate].corr()
    short_names = {col: col.split('[')[0].strip() for col in cols_to_correlate}
    corr_matrix.rename(columns=short_names, index=short_names, inplace=True)
    
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                vmin=-1, vmax=1, ax=ax, annot_kws={'fontsize': 9})
    
    ax.set_title('Correlation Matrix: Properties and Merit Function', 
                 fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(_PLOTS_DIR / ga_folder / mf / cons / 'correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()

# ============================================================================
# 5. TOP BLENDS SPECIES ANALYSIS
# ============================================================================
def plot_top_blends_species(df, cons, mf, ga_folder, top_n_blends=50, top_n_species=5, unique=False):
    """Frequency and average proportion of species in the top N best blends.

    If unique=True, deduplicates blends by species combination before selecting top N.
    """
    if unique:
        seen = set()
        rows = []
        for _, row in df.sort_values('objective').iterrows():
            combo = frozenset(
                row[f'species_{i}_name'] for i in range(5)
                if pd.notna(row.get(f'species_{i}_name'))
            )
            if combo not in seen and len(combo) == 5:
                seen.add(combo)
                rows.append(row)
                if len(rows) >= top_n_blends:
                    break
        best_blends = pd.DataFrame(rows)
    else:
        best_blends = df.nsmallest(top_n_blends, 'objective')

    species_data = []
    for _, row in best_blends.iterrows():
        for i in range(5):
            species_col = f'species_{i}_name'
            class_col = f'species_{i}_class'
            prop_col = f'proportion_{i}'
            if species_col in row and pd.notna(row[species_col]):
                species_data.append({
                    'species': row[species_col],
                    'class': row[class_col],
                    'proportion': row[prop_col]
                })

    species_df = pd.DataFrame(species_data)
    species_stats = species_df.groupby(['species', 'class']).agg(
        mean_prop=('proportion', 'mean'),
        std_prop=('proportion', 'std'),
        count=('proportion', 'count')
    ).reset_index()

    top_species = species_stats.nlargest(top_n_species, 'count')

    if '2026' in ga_folder:
        classes = ['Aromatic', 'Cyclo-alkane', 'N-alkane', 'Olefin', 'Iso-alkane']
        palette = ['#264653', '#2a9d8f', '#e9c46a', '#f4a261', '#e76f51']
    elif '2025' in ga_folder:
        classes = ['Aromatic', 'Cyclo-alkane', 'N-alkane', 'Olefin', 'Iso-alkane',
                   'Ether', 'Ester', 'Aldehyde / Ketone', 'Alcohol']
        palette = ['#264653', '#2a9d8f', '#e9c46a', '#f4a261', '#e76f51',
                   '#457b9d', '#1d3557', '#a8dadc', '#6d6875']
    class_colors = dict(zip(classes, palette))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
    y_pos = np.arange(len(top_species))
    colors_list = [class_colors.get(cls, '#aaaaaa') for cls in top_species['class']]

    ax1.barh(y_pos, top_species['count'], color=colors_list, alpha=0.8,
             edgecolor='black', linewidth=0.7)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([f"{row['species']} ({row['class']})" for _, row in top_species.iterrows()])
    ax1.set_xlabel('Frequency', fontweight='bold')
    ax1.invert_yaxis()
    ax1.spines['bottom'].set_color('black')
    ax1.spines['top'].set_color('black')
    ax1.spines['left'].set_color('black')
    ax1.spines['right'].set_color('black')
    ax1.tick_params(axis='both', which='major', direction='out', bottom=True, top=False,
                    left=True, right=False, length=7, width=1, colors='black')
    ax1.grid(True, alpha=0.7, linestyle=':')

    ax2.barh(y_pos, top_species['mean_prop'] * 100,
             xerr=top_species['std_prop'] * 100,
             color=colors_list, alpha=0.8, edgecolor='black', linewidth=0.7,
             error_kw={'linewidth': 1.5, 'ecolor': 'gray', 'alpha': 0.6})
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"{row['species']} ({row['class']})" for _, row in top_species.iterrows()])
    ax2.set_xlabel('Average Proportion (%)', fontweight='bold')
    ax2.set_xlim([0, 80])
    ax2.invert_yaxis()
    ax2.spines['bottom'].set_color('black')
    ax2.spines['top'].set_color('black')
    ax2.spines['left'].set_color('black')
    ax2.spines['right'].set_color('black')
    ax2.tick_params(axis='both', which='major', direction='out', bottom=True, top=False,
                    left=True, right=False, length=7, width=1, colors='black')
    ax2.grid(True, alpha=0.7, linestyle=':')

    for i, (_, row) in enumerate(top_species.iterrows()):
        x_pos = row['mean_prop'] * 100 + row['std_prop'] * 100
        ax2.text(x_pos + 1, i, f" {row['mean_prop']*100:.1f}%", va='center', fontweight='bold')

    fig.suptitle(f'Top {top_n_blends} Best Performing Blends', fontweight='bold', y=0.95)
    plt.tight_layout()
    plt.savefig(_PLOTS_DIR / ga_folder / mf / cons / 'top_blends_species.png', dpi=300, bbox_inches='tight')
    plt.show()

# ============================================================================
# 6. OBJECTIVE DISTRIBUTION BY SPECIES CLASS
# ============================================================================
def plot_objective_by_class(df, cons, mf, ga_folder, class_dict=None, bins=50):
    """Stacked histograms of objective distribution for each species class."""
    if '2026' in ga_folder:
        classes = ['Aromatic', 'Cyclo-alkane', 'N-alkane', 'Olefin', 'Iso-alkane']
        palette = ['#264653', '#2a9d8f', '#e9c46a', '#f4a261', '#e76f51']
    elif '2025' in ga_folder:
        classes = ['Aromatic', 'Cyclo-alkane', 'N-alkane', 'Olefin', 'Iso-alkane',
                   'Ether', 'Ester', 'Aldehyde / Ketone', 'Alcohol', 'Furan']
        palette = ['#264653', '#2a9d8f', '#e9c46a', '#f4a261', '#e76f51',
                   '#457b9d', '#1d3557', '#a8dadc', '#6d6875',"#C0BAC9"]
    class_colors = dict(zip(classes, palette))

    # Expand df: one row per species per blend
    rows = []
    for _, row in df.iterrows():
        for i in range(5):
            cls = row.get(f'species_{i}_class')
            if pd.notna(cls):
                rows.append({'species_class': cls, 'objective': row['objective']})
    expanded = pd.DataFrame(rows)

    plot_data = expanded[expanded['species_class'] != 'Unknown'].copy()
    class_order = plot_data.groupby('species_class')['objective'].median().sort_values(ascending=False).index.tolist()

    db_class_counts = {}
    if class_dict is not None:
        for cls in class_order:
            db_class_counts[cls] = sum(1 for c in class_dict.values() if c == cls)

    n_classes = len(class_order)
    _, axes = plt.subplots(n_classes, 1, figsize=(7, 2 * n_classes), sharex=True, sharey=True,
                             gridspec_kw={'hspace': 0.}, dpi=300)
    if n_classes == 1:
        axes = [axes]

    all_objectives = plot_data['objective']
    x_min, x_max = all_objectives.min(), all_objectives.max()
    x_range = x_max - x_min
    x_lim = [x_min - 0.05 * x_range, x_max + 0.05 * x_range]

    for idx, cls in enumerate(class_order):
        ax = axes[idx]
        class_data = plot_data[plot_data['species_class'] == cls]['objective']

        ax.hist(class_data, bins=bins, alpha=0.7,
                color=class_colors.get(cls, '#999999'), edgecolor='black', linewidth=0.7)

        mean_val = class_data.mean()
        min_val = class_data.min()
        ax.axvline(mean_val, color='black', linestyle='-', linewidth=2, alpha=0.8, label=f'Mean: {mean_val:.2f}')
        ax.axvline(min_val, color='black', linestyle='--', linewidth=2, alpha=0.8, label=f'Min: {min_val:.2f}')

        ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        if db_class_counts:
            total = db_class_counts.get(cls, None)
            n_label = f'n/k={round(len(class_data) / total)}' if total else f'n={len(class_data)}'
        else:
            n_label = f'n={len(class_data)}'
        ax.text(0.07, 0.9, f'{cls} ({n_label})', transform=ax.transAxes,
                fontsize=12, fontweight='bold', ha='left', va='top',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='black', linewidth=1))
        ax.legend(fontsize=11, loc='upper right', frameon=True, facecolor='white',
                  edgecolor='black', framealpha=1.0, labelcolor='black')
        ax.spines['bottom'].set_color('black')
        ax.spines['top'].set_color('black')
        ax.spines['left'].set_color('black')
        ax.spines['right'].set_color('black')
        ax.tick_params(axis='both', which='major', direction='out', bottom=True, top=False,
                       left=True, right=False, length=7, width=1, colors='black')
        ax.grid(True, alpha=0.7, linestyle=':')
        ax.set_xlim(x_lim)

    axes[-1].set_xlabel('Merit Function [-]', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(_PLOTS_DIR / ga_folder / mf / cons / 'objective_by_class.png', dpi=300, bbox_inches='tight')
    plt.show()

# ============================================================================
# 6b. OBJECTIVE + PROPORTION BY CLASS (combined)
# ============================================================================
def plot_objective_and_proportion_by_class(df, cons, mf, ga_folder, class_dict=None, bins=50):
    """For each class: left column = objective histogram, right column = proportion histogram."""
    if '2026' in ga_folder:
        classes = ['Aromatic', 'Cyclo-alkane', 'N-alkane', 'Olefin', 'Iso-alkane']
        palette = ['#264653', '#2a9d8f', '#e9c46a', '#f4a261', '#e76f51']
    elif '2025' in ga_folder:
        classes = ['Aromatic', 'Cyclo-alkane', 'N-alkane', 'Olefin', 'Iso-alkane',
                   'Ether', 'Ester', 'Aldehyde / Ketone', 'Alcohol', 'Furan']
        palette = ['#264653', '#2a9d8f', '#e9c46a', '#f4a261', '#e76f51',
                   '#457b9d', '#1d3557', '#a8dadc', '#6d6875', '#C0BAC9']
    class_colors = dict(zip(classes, palette))

    # Expand: one row per species per blend, carrying proportion
    rows = []
    for _, row in df.iterrows():
        for i in range(5):
            cls  = row.get(f'species_{i}_class')
            prop = row.get(f'proportion_{i}')
            if pd.notna(cls) and cls != 'Unknown' and pd.notna(prop):
                rows.append({'species_class': cls, 'objective': row['objective'], 'proportion': prop})
    plot_data = pd.DataFrame(rows)

    class_order = plot_data.groupby('species_class')['objective'].median().sort_values(ascending=False).index.tolist()

    db_class_counts = {}
    if class_dict is not None:
        for cls in class_order:
            db_class_counts[cls] = sum(1 for c in class_dict.values() if c == cls)

    n_classes = len(class_order)
    fig, axes = plt.subplots(n_classes, 2, figsize=(12, 2 * n_classes),
                              gridspec_kw={'hspace': 0., 'wspace': 0.3}, dpi=300)
    if n_classes == 1:
        axes = [axes]

    all_objectives = plot_data['objective']
    x_min, x_max = all_objectives.min(), all_objectives.max()
    x_range = x_max - x_min
    obj_lim = [x_min - 0.05 * x_range, x_max + 0.05 * x_range]

    for idx, cls in enumerate(class_order):
        ax_obj  = axes[idx][0]
        ax_prop = axes[idx][1]
        color   = class_colors.get(cls, '#999999')
        cls_data = plot_data[plot_data['species_class'] == cls]

        # --- objective histogram ---
        obj_vals = cls_data['objective']
        ax_obj.hist(obj_vals, bins=bins, alpha=0.7, color=color, edgecolor='black', linewidth=0.7)
        mean_val = obj_vals.mean()
        min_val  = obj_vals.min()
        ax_obj.axvline(mean_val, color='black', linestyle='-',  linewidth=2, alpha=0.8, label=f'Mean: {mean_val:.2f}')
        ax_obj.axvline(min_val,  color='black', linestyle='--', linewidth=2, alpha=0.8, label=f'Min: {min_val:.2f}')
        ax_obj.set_ylabel('Frequency', fontsize=10, fontweight='bold')
        ax_obj.set_xlim(obj_lim)
        if db_class_counts:
            total = db_class_counts.get(cls, None)
            n_label = f'n/k={round(len(obj_vals) / total)}' if total else f'n={len(obj_vals)}'
        else:
            n_label = f'n={len(obj_vals)}'
        ax_obj.text(0.07, 0.9, f'{cls} ({n_label})', transform=ax_obj.transAxes,
                    fontsize=11, fontweight='bold', ha='left', va='top',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='black', linewidth=1))
        ax_obj.legend(fontsize=9, loc='upper right', frameon=True, facecolor='white',
                      edgecolor='black', framealpha=1.0)
        for spine in ax_obj.spines.values():
            spine.set_color('black')
        ax_obj.tick_params(axis='both', which='major', direction='out', bottom=True, top=False,
                           left=True, right=False, length=7, width=1, colors='black')
        ax_obj.grid(True, alpha=0.7, linestyle=':')

        # --- proportion histogram ---
        prop_vals = cls_data['proportion'] * 100
        ax_prop.hist(prop_vals, bins=bins, alpha=0.7, color=color, edgecolor='black', linewidth=0.7)
        ax_prop.set_ylabel('Frequency', fontsize=10, fontweight='bold')
        for spine in ax_prop.spines.values():
            spine.set_color('black')
        ax_prop.tick_params(axis='both', which='major', direction='out', bottom=True, top=False,
                            left=True, right=False, length=7, width=1, colors='black')
        ax_prop.grid(True, alpha=0.7, linestyle=':')

    axes[-1][0].set_xlabel('Merit Function [-]',  fontsize=11, fontweight='bold')
    axes[-1][1].set_xlabel('Proportion [%]',       fontsize=11, fontweight='bold')
    axes[0][0].set_title('Objective distribution', fontsize=12, fontweight='bold')
    axes[0][1].set_title('Proportion distribution', fontsize=12, fontweight='bold')

    plt.savefig(_PLOTS_DIR / ga_folder / mf / cons / 'objective_and_proportion_by_class.png', dpi=300, bbox_inches='tight')
    plt.savefig(_PLOTS_DIR / ga_folder / mf / cons / 'objective_and_proportion_by_class.svg', bbox_inches='tight')
    plt.show()

# ============================================================================
# 6c. 2D KDE CONTOUR: PROPORTION VS OBJECTIVE BY CLASS
# ============================================================================
def plot_kde_proportion_objective_by_class(df, cons, mf, ga_folder, class_dict=None, bins=15):
    """Per-class 2D histogram of proportion vs. objective colored by frequency, stacked by class."""
    if '2026' in ga_folder:
        classes = ['Aromatic', 'Cyclo-alkane', 'N-alkane', 'Olefin', 'Iso-alkane']
        palette = ['#264653', '#2a9d8f', '#e9c46a', '#f4a261', '#e76f51']
    elif '2025' in ga_folder:
        classes = ['Aromatic', 'Cyclo-alkane', 'N-alkane', 'Olefin', 'Iso-alkane',
                   'Ether', 'Ester', 'Aldehyde / Ketone', 'Alcohol', 'Furan']
        palette = ['#264653', '#2a9d8f', '#e9c46a', '#f4a261', '#e76f51',
                   '#457b9d', '#1d3557', '#a8dadc', '#6d6875', '#C0BAC9']
    class_colors = dict(zip(classes, palette))

    rows = []
    for _, row in df.iterrows():
        for i in range(5):
            cls  = row.get(f'species_{i}_class')
            prop = row.get(f'proportion_{i}')
            if pd.notna(cls) and cls != 'Unknown' and pd.notna(prop):
                rows.append({'species_class': cls, 'proportion': prop * 100, 'objective': row['objective']})
    plot_data = pd.DataFrame(rows)

    class_order = plot_data.groupby('species_class')['objective'].median().sort_values(ascending=False).index.tolist()

    # Count species occurrences per class identically to plot_objective_by_class
    ga_class_n = {}
    for _, row in df.iterrows():
        for i in range(5):
            cls = row.get(f'species_{i}_class')
            if pd.notna(cls) and cls != 'Unknown':
                ga_class_n[cls] = ga_class_n.get(cls, 0) + 1

    db_class_counts = {}
    if class_dict is not None:
        for cls in class_order:
            db_class_counts[cls] = sum(1 for c in class_dict.values() if c == cls)

    all_prop = plot_data['proportion']
    all_obj  = plot_data['objective']
    prop_lim = [all_prop.min(), all_prop.max()]
    obj_lim  = [all_obj.min(),  all_obj.max()]

    # Pre-compute all histograms to find global max for shared colormap range
    hist_counts = {}
    for cls in class_order:
        cls_data = plot_data[plot_data['species_class'] == cls]
        h, _, _ = np.histogram2d(
            cls_data['proportion'], cls_data['objective'],
            bins=bins, range=[prop_lim, obj_lim]
        )
        hist_counts[cls] = h
    global_max = max(h.max() for h in hist_counts.values())

    n_classes = len(class_order)
    n_cols = 2
    n_rows = int(np.ceil(n_classes / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(10, 3 * n_rows),
                              sharex=True, sharey=True,
                              gridspec_kw={'hspace': 0.1, 'wspace': 0.05}, dpi=300)
    axes_flat = axes.flatten()

    # Hide all unused subplots
    for ax in axes_flat[n_classes:]:
        ax.set_visible(False)

    for idx, cls in enumerate(class_order):
        ax = axes_flat[idx]
        cls_data = plot_data[plot_data['species_class'] == cls]
        color = class_colors.get(cls, '#999999')

        cmap = mpl.colors.LinearSegmentedColormap.from_list(cls, ['#ffffff', color])
        norm = mpl.colors.Normalize(vmin=0, vmax=global_max)

        *_, img = ax.hist2d(
            cls_data['proportion'], cls_data['objective'],
            bins=bins, range=[prop_lim, obj_lim],
            cmap=cmap, norm=norm
        )
        cb = plt.colorbar(img, ax=ax)
        cb.ax.tick_params(labelsize=12)

        ax.set_ylabel('MF [-]', fontsize=11, fontweight='bold')
        n = ga_class_n.get(cls, len(cls_data))
        total = db_class_counts.get(cls, None)
        n_label = f'n/k={round(n / total)}' if total else f'n/k={n}'
        ax.text(0.98, 0.95, f'{cls} ({n_label})', transform=ax.transAxes,
                fontsize=11, fontweight='bold', ha='right', va='top',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='black', linewidth=1))
        for spine in ax.spines.values():
            spine.set_color('black')
        ax.tick_params(axis='both', which='major', direction='out', bottom=True, top=False,
                       left=True, right=False, length=7, width=1, colors='black')
        ax.grid(True, alpha=0.3, linestyle=':')

    for ax in axes[-1]:
        if ax.get_visible():
            ax.set_xlabel('Proportion [%]', fontsize=12, fontweight='bold')
    plt.savefig(_PLOTS_DIR / ga_folder / mf / cons / 'kde_proportion_objective_by_class.png', dpi=300, bbox_inches='tight')
    plt.savefig(_PLOTS_DIR / ga_folder / mf / cons / 'kde_proportion_objective_by_class.svg', bbox_inches='tight')
    plt.show()

# ============================================================================
# 7. PROPORTION AT BEST MF VS MIN OBJECTIVE
# ============================================================================
def plot_proportion_vs_min_objective(df, cons, mf, ga_folder, top_n=50, top_n_species=10):
    """Two-panel figure: (left) summed class proportion vs. MF for top N unique blends;
    (right) frequency vs. average proportion for the top N species in those blends."""
    if '2026' in ga_folder:
        classes = ['Aromatic', 'Cyclo-alkane', 'N-alkane', 'Olefin', 'Iso-alkane']
        palette = ['#264653', '#2a9d8f', '#e9c46a', '#f4a261', '#e76f51']
    elif '2025' in ga_folder:
        classes = ['Aromatic', 'Cyclo-alkane', 'N-alkane', 'Olefin', 'Iso-alkane',
                   'Ether', 'Ester', 'Aldehyde / Ketone', 'Alcohol']
        palette = ['#264653', '#2a9d8f', '#e9c46a', '#f4a261', '#e76f51',
                   '#457b9d', '#1d3557', '#a8dadc', '#6d6875']
    class_colors = dict(zip(classes, palette))

    # Deduplicate by species combination, sorted by objective, take top_n unique blends
    seen = set()
    unique_rows = []
    for _, row in df.sort_values('objective').iterrows():
        combo = frozenset(
            row[f'species_{i}_name'] for i in range(5)
            if pd.notna(row.get(f'species_{i}_name'))
        )
        if combo not in seen and len(combo) == 5:
            seen.add(combo)
            unique_rows.append(row)
            if len(unique_rows) >= top_n:
                break
    top_blends = pd.DataFrame(unique_rows)

    # Left subplot data: one row per (blend, class) with summed proportion
    class_rows = []
    for _, row in top_blends.iterrows():
        class_sums = {}
        for i in range(5):
            cls = row.get(f'species_{i}_class')
            prop = row.get(f'proportion_{i}')
            if pd.notna(cls) and cls != 'Unknown' and pd.notna(prop):
                class_sums[cls] = class_sums.get(cls, 0) + prop
        for cls, total_prop in class_sums.items():
            class_rows.append({'species_class': cls, 'proportion': total_prop, 'objective': row['objective']})
    plot_data = pd.DataFrame(class_rows)

    min_mf = top_blends['objective'].min()

    # Right subplot data: frequency and average proportion per species
    species_rows = []
    for _, row in top_blends.iterrows():
        for i in range(5):
            name = row.get(f'species_{i}_name')
            cls  = row.get(f'species_{i}_class')
            prop = row.get(f'proportion_{i}')
            if pd.notna(name) and pd.notna(cls) and cls != 'Unknown' and pd.notna(prop):
                species_rows.append({'species': name, 'class': cls, 'proportion': prop})
    species_df = pd.DataFrame(species_rows)
    species_stats = species_df.groupby(['species', 'class']).agg(
        mean_prop=('proportion', 'mean'),
        count=('proportion', 'count')
    ).reset_index()
    top_species = species_stats.nlargest(top_n_species, 'count')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), dpi=300,
                                    gridspec_kw={'width_ratios': [1.6, 1]})

    # --- Left: scatter proportion vs MF ---
    for cls in classes:
        class_data = plot_data[plot_data['species_class'] == cls]
        ax1.scatter(class_data['proportion'] * 100, class_data['objective'],
                    label=cls, alpha=0.7, s=80,
                    edgecolors=class_colors[cls], linewidth=0.5,
                    color=class_colors[cls])
    ax1.axhline(min_mf, color='black', linestyle='--', linewidth=1.5, label=f'Min MF: {min_mf:.4f}')
    ax1.set_title(f'Top {top_n} unique blends', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Proportion [%]', fontsize=12, fontweight='bold')
    ax1.set_ylabel('MF [-]', fontsize=12, fontweight='bold')
    ax1.spines['bottom'].set_color('black')
    ax1.spines['top'].set_color('black')
    ax1.spines['left'].set_color('black')
    ax1.spines['right'].set_color('black')
    ax1.tick_params(axis='both', which='major', direction='out', bottom=True, top=False,
                    left=True, right=False, length=7, width=1, colors='black')
    ax1.grid(True, alpha=0.7, linestyle='--')
    leg1 = ax1.legend(frameon=True, fontsize=7)
    leg1.get_frame().set_edgecolor('black')

    # --- Right: frequency vs average proportion scatter ---
    # Sort by x then stagger labels above/below alternately to reduce overlap
    top_species_sorted = top_species.sort_values('mean_prop').reset_index(drop=True)
    for j, (_, srow) in enumerate(top_species_sorted.iterrows()):
        ax2.scatter(srow['mean_prop'] * 100, srow['count'],
                    color=class_colors.get(srow['class'], '#999999'),
                    edgecolors='black', linewidth=0.5, s=80, alpha=0.85, zorder=3)
        va = 'bottom' if j % 2 == 0 else 'top'
        dy = 6 if j % 2 == 0 else -6
        ax2.annotate(srow['species'], (srow['mean_prop'] * 100, srow['count']),
                     fontsize=9, ha='left', va=va,
                     xytext=(4, dy), textcoords='offset points')
    ax2.set_title(f'Top {top_n_species} species in top {top_n} blends', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Average Proportion [%]', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax2.spines['bottom'].set_color('black')
    ax2.spines['top'].set_color('black')
    ax2.spines['left'].set_color('black')
    ax2.spines['right'].set_color('black')
    ax2.tick_params(axis='both', which='major', direction='out', bottom=True, top=False,
                    left=True, right=False, length=7, width=1, colors='black')
    ax2.grid(True, alpha=0.7, linestyle='--')

    # legend for classes on right panel
    handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=class_colors[c],
                           markeredgecolor='black', markersize=7, label=c) for c in classes if c in top_species['class'].values]
    leg2 = ax2.legend(handles=handles, frameon=True, fontsize=7)
    leg2.get_frame().set_edgecolor('black')

    plt.tight_layout()
    plt.savefig(_PLOTS_DIR / ga_folder / mf / cons / 'proportion_vs_min_objective.png', dpi=300, bbox_inches='tight')
    plt.savefig(_PLOTS_DIR / ga_folder / mf / cons / 'proportion_vs_min_objective.svg', bbox_inches='tight')
    plt.show()

# ============================================================================
# 8. PROPORTION VS OBJECTIVE BY CLASS
# ============================================================================
def plot_proportion_vs_objective(df, cons, mf, ga_folder):
    """Scatter of species proportion vs. objective, colored by class."""
    if '2026' in ga_folder:
        classes = ['Aromatic', 'Cyclo-alkane', 'N-alkane', 'Olefin', 'Iso-alkane']
        palette = ['#264653', '#2a9d8f', '#e9c46a', '#f4a261', '#e76f51']
    elif '2025' in ga_folder:
        classes = ['Aromatic', 'Cyclo-alkane', 'N-alkane', 'Olefin', 'Iso-alkane',
                   'Ether', 'Ester', 'Aldehyde / Ketone', 'Alcohol']
        palette = ['#264653', '#2a9d8f', '#e9c46a', '#f4a261', '#e76f51',
                   '#457b9d', '#1d3557', '#a8dadc', '#6d6875']
    class_colors = dict(zip(classes, palette))

    # Aggregate: one row per (blend, class) with summed proportion
    rows = []
    for _, row in df.iterrows():
        class_sums = {}
        for i in range(5):
            cls = row.get(f'species_{i}_class')
            prop = row.get(f'proportion_{i}')
            if pd.notna(cls) and cls != 'Unknown' and pd.notna(prop):
                class_sums[cls] = class_sums.get(cls, 0) + prop
        for cls, total_prop in class_sums.items():
            rows.append({'species_class': cls, 'proportion': total_prop, 'objective': row['objective']})
    plot_data = pd.DataFrame(rows)

    print("=== plot_proportion_vs_objective: sample blends (start / middle / end) ===")
    sample_indices = [0, len(df) // 2, len(df) - 1]
    for blend_idx in sample_indices:
        row = df.iloc[blend_idx]
        print(f"\n  Blend {blend_idx}  |  objective={row['objective']:.4f}")
        class_sums = {}
        for i in range(5):
            cls = row.get(f'species_{i}_class')
            name = row.get(f'species_{i}_name')
            prop = row.get(f'proportion_{i}')
            if pd.notna(cls) and cls != 'Unknown' and pd.notna(prop):
                print(f"    {name:20s}  [{cls:15s}]  prop={prop:.4f}")
                class_sums[cls] = class_sums.get(cls, 0) + prop
        print(f"  -> aggregated:")
        for cls, total in class_sums.items():
            print(f"    [{cls:15s}]  summed={total:.4f}")
        print(f"  -> total props sum = {sum(class_sums.values()):.4f}")

    _, ax = plt.subplots(figsize=(7, 4), dpi=300)

    for cls in classes:
        class_data = plot_data[plot_data['species_class'] == cls]
        ax.scatter(class_data['proportion'], class_data['objective'],
                   alpha=1, s=40, edgecolors=class_colors[cls], linewidth=0.4,
                   color=class_colors[cls], label=f'{cls} (n={len(class_data)})')

    ax.set_xlabel('Proportion [%]', fontsize=14, fontweight='bold')
    ax.set_ylabel('Merit Function [-]', fontsize=14, fontweight='bold')
    ax.spines['bottom'].set_color('black')
    ax.spines['top'].set_color('black')
    ax.spines['left'].set_color('black')
    ax.spines['right'].set_color('black')
    ax.tick_params(axis='both', which='major', direction='out', bottom=True, top=False,
                   left=True, right=False, length=7, width=1, colors='black')
    ax.grid(True, alpha=1, linestyle='--', color='black')

    plt.tight_layout()
    plt.savefig(_PLOTS_DIR / ga_folder / mf / cons / 'proportion_vs_objective.png', dpi=300, bbox_inches='tight')
    plt.show()

# ============================================================================
# 9. SPECIES BOXPLOT BY CLASS
# ============================================================================
def plot_species_boxplot(df, cons, mf, ga_folder, min_occurrences=3):
    """Boxplot of objective per species, grouped and colored by class."""
    if '2026' in ga_folder:
        classes = ['Aromatic', 'Cyclo-alkane', 'N-alkane', 'Olefin', 'Iso-alkane']
        palette = ['#264653', '#2a9d8f', '#e9c46a', '#f4a261', '#e76f51']
    elif '2025' in ga_folder:
        classes = ['Aromatic', 'Cyclo-alkane', 'N-alkane', 'Olefin', 'Iso-alkane',
                   'Ether', 'Ester', 'Aldehyde / Ketone', 'Alcohol', 'Furan']
        palette = ['#264653', '#2a9d8f', '#e9c46a', '#f4a261', '#e76f51',
                   '#457b9d', '#1d3557', '#a8dadc', '#6d6875',"#C0BAC9"]
    class_colors = dict(zip(classes, palette))

    # Build per-species stats from df
    species_data = []
    for _, row in df.iterrows():
        for i in range(5):
            species_col = f'species_{i}_name'
            class_col = f'species_{i}_class'
            prop_col = f'proportion_{i}'
            if species_col in row and pd.notna(row[species_col]):
                species_data.append({
                    'species': row[species_col],
                    'class': row[class_col],
                    'proportion': row[prop_col],
                    'objective': row['objective']
                })
    species_df = pd.DataFrame(species_data)

    species_stats = species_df.groupby(['species', 'class']).agg(
        mean_prop=('proportion', 'mean'),
        count=('species', 'count')
    ).reset_index()
    species_stats_filtered = species_stats[species_stats['count'] >= min_occurrences].copy()

    top_species_per_class = species_stats_filtered.groupby('class').apply(
        lambda x: x.nsmallest(10, 'mean_prop')
    ).reset_index(drop=True)

    selected_species = set(top_species_per_class['species'].tolist())

    plot_data = []
    for _, row in df.iterrows():
        for i in range(5):
            species_col = f'species_{i}_name'
            class_col = f'species_{i}_class'
            if species_col in row and pd.notna(row[species_col]):
                species_name = row[species_col]
                if species_name in selected_species:
                    plot_data.append({
                        'species': species_name,
                        'class': row[class_col],
                        'objective': row['objective']
                    })
    plot_df = pd.DataFrame(plot_data)

    class_order = ['Olefin', 'N-alkane', 'Cyclo-alkane', 'Iso-alkane', 'Aromatic']
    class_order = [c for c in class_order if c in plot_df['class'].unique()]
    class_order.extend(sorted(c for c in plot_df['class'].unique() if c not in class_order))
    class_to_order = {cls: idx for idx, cls in enumerate(class_order)}
    plot_df['class_order'] = plot_df['class'].map(class_to_order)

    species_mean = plot_df.groupby(['class', 'species']).agg(
        objective=('objective', 'mean'),
        class_order=('class_order', 'first')
    ).reset_index()
    species_mean = species_mean.sort_values(['class_order', 'objective'])
    species_order = species_mean['species'].tolist()

    species_counts = plot_df['species'].value_counts().to_dict()
    species_to_class = plot_df.groupby('species')['class'].first().to_dict()
    palette_ordered = [class_colors[species_to_class[s]] for s in species_order]

    _, ax = plt.subplots(figsize=(12, max(7, len(species_order) * 0.4)), dpi=300)

    sns.boxplot(data=plot_df, y='species', x='objective',
                order=species_order, palette=palette_ordered, ax=ax)
    sns.stripplot(data=plot_df, y='species', x='objective',
                  order=species_order, color='black', alpha=0.5, size=3, ax=ax)

    for idx, species in enumerate(species_order):
        count = species_counts[species]
        ax.text(ax.get_xlim()[1], idx, f'  n={count}',
                va='center', ha='left', fontsize=12, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='white', alpha=0.9))

    current_class = None
    for idx, species in enumerate(species_order):
        species_class = species_to_class[species]
        if current_class is not None and species_class != current_class:
            ax.axhline(y=idx - 0.5, color='black', linestyle='-', linewidth=1.5, alpha=1)
        current_class = species_class

    ax.set_xlabel('Merit Function [-]', fontsize=13, fontweight='bold')
    ax.set_ylabel('', fontsize=12)
    ax.grid(alpha=0.7, linestyle=':', color='black')
    ax.spines['bottom'].set_color('black')
    ax.spines['top'].set_color('black')
    ax.spines['left'].set_color('black')
    ax.spines['right'].set_color('black')
    ax.tick_params(axis='both', which='major', direction='out', bottom=True, top=False,
                   left=True, right=False, length=7, width=1, colors='black')

    x_range = ax.get_xlim()
    ax.set_xlim(x_range[0], x_range[1] + (x_range[1] - x_range[0]) * 0.15)

    legend_elements = [Patch(facecolor=class_colors[cls], label=cls) for cls in classes]
    ax.legend(handles=legend_elements, title='Family', bbox_to_anchor=(1.01, 1), loc='upper left')

    plt.tight_layout()
    plt.savefig(_PLOTS_DIR / ga_folder / mf / cons / 'species_boxplot.png', dpi=300, bbox_inches='tight')
    plt.show()

# ============================================================================
# 10. PROPORTION VS CLASS SCATTER COLORED BY FREQUENCY
# ============================================================================
def plot_proportion_scatter_by_class(df, cons, mf, ga_folder):
    """Scatter plot of proportion (x) vs merit function (y) per chemical family subplot, colored by frequency."""
    if '2026' in ga_folder:
        classes = ['Aromatic', 'Cyclo-alkane', 'N-alkane', 'Olefin', 'Iso-alkane']
    elif '2025' in ga_folder:
        classes = ['Aromatic', 'Cyclo-alkane', 'N-alkane', 'Olefin', 'Iso-alkane',
                   'Ether', 'Ester', 'Aldehyde / Ketone', 'Alcohol']

    # Expand df: one row per species per blend
    rows = []
    for _, row in df.iterrows():
        for i in range(5):
            cls = row.get(f'species_{i}_class')
            name = row.get(f'species_{i}_name')
            prop = row.get(f'proportion_{i}')
            if pd.notna(cls) and cls != 'Unknown' and pd.notna(prop):
                rows.append({'species_name': name, 'species_class': cls,
                             'proportion': prop, 'objective': row['objective']})
    expanded = pd.DataFrame(rows)

    # Count occurrences per species and map back
    species_counts = expanded['species_name'].value_counts().to_dict()
    expanded['frequency'] = expanded['species_name'].map(species_counts)
    freq_min = expanded['frequency'].min()
    freq_max = expanded['frequency'].max()
    expanded['frequency'] = (expanded['frequency'] - freq_min) / (freq_max - freq_min)

    n_classes = len(classes)
    fig, axes = plt.subplots(1, n_classes, figsize=(4 * n_classes, 4), sharey=True, sharex=True, dpi=300)

    for ax, cls in zip(axes, classes):
        data = expanded[expanded['species_class'] == cls]
        sc = ax.scatter(
            data['proportion'] * 100,
            data['objective'],
            c=data['frequency'],
            cmap='OrRd',
            vmin=0,
            vmax=1,
            alpha=0.6,
            s=25,
            edgecolors='grey',
            linewidths=0.1,
        )
        ax.set_title(cls, fontsize=12, fontweight='bold', color='black')
        ax.set_xlabel('Proportion [%]', fontsize=11, fontweight='bold')
        ax.spines['bottom'].set_color('black')
        ax.spines['top'].set_color('black')
        ax.spines['left'].set_color('black')
        ax.spines['right'].set_color('black')
        ax.tick_params(axis='both', which='major', direction='out', bottom=True, top=False,
                       left=True, right=False, length=7, width=1, colors='black')
        ax.grid(True, alpha=0.7, linestyle=':')

    axes[0].set_ylabel('Merit Function [-]', fontsize=12, fontweight='bold')

    cbar = fig.colorbar(sc, ax=axes, shrink=0.8, pad=0.02)
    cbar.set_label('Frequency of appearance', fontsize=11, fontweight='bold')

    plt.savefig(_PLOTS_DIR / ga_folder / mf / cons / 'proportion_scatter_by_class.png', dpi=300, bbox_inches='tight')
    plt.show()