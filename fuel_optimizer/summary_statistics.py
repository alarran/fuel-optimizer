import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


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




# ============================================================================
# 5. SUMMARY STATISTICS
# ============================================================================
def print_summary_statistics(df, data, species_dict):
    """Print comprehensive summary statistics with species names"""
    print("\n" + "="*80)
    print(" "*25 + "SUMMARY STATISTICS")
    print("="*80)
    
    print(f"\nTotal Records: {len(df)}")
    
    print(f"\nGENETIC ALGORITHM STATISTICS:")
    print(f"  Mean:     {df['objective'].mean():.4f}")
    print(f"  Median:   {df['objective'].median():.4f}")
    print(f"  Std Dev:  {df['objective'].std():.4f}")
    print(f"  Min:      {df['objective'].min():.4f}")
    print(f"  Max:      {df['objective'].max():.4f}")
    print(f"  Range:    {df['objective'].max() - df['objective'].min():.4f}")
    
    # MF statistics if available
    if 'MF' in df.columns and df['MF'].notna().any():
        print(f"\nDATABASE STATISTICS:")
        print(f"  Mean:     {df['MF'].mean():.4f}")
        print(f"  Median:   {df['MF'].median():.4f}")
        print(f"  Std Dev:  {df['MF'].std():.4f}")
        print(f"  Min:      {df['MF'].min():.4f}")
        print(f"  Max:      {df['MF'].max():.4f}")
        print(f"  Correlation with Genetic Algorithm: {df['MF'].corr(df['objective']):.4f}")
    
    # Best result
    best_idx = df['objective'].idxmin()
    best_record = df.loc[best_idx]
    
    print(f"\nBEST RESULT (Lowest MF):")
    print(f"  Genetic Algorithm:  {best_record['objective']:.4f}")
    if 'MF' in df.columns and pd.notna(best_record.get('MF')):
        print(f"  Database:         {best_record['MF']:.4f}")
    print(f"  Properties:")
    property_cols = [col for col in df.columns if '[' in col and ']' in col]
    for prop in property_cols:
        print(f"    {prop}: {best_record[prop]:.4f}")
    
    # Get the species for the best result
    print(f"  Species Composition:")
    species_cols = [col for col in df.columns if col.startswith('species_') and not col.endswith('_name') and not col.endswith('_class')]
    for sp_col in species_cols:
        if pd.notna(best_record.get(sp_col)):
            sp_idx = int(best_record[sp_col])
            sp_name = species_dict.get(sp_idx, f'Unknown_{sp_idx}')
            prop_col = sp_col.replace('species_', 'proportion_')
            proportion = best_record.get(prop_col, 0)
            print(f"    {sp_name}: {proportion:.3f}")
    
    # Species statistics
    all_species = []
    for item in data:
        all_species.extend(item['selected_species'])
    
    unique_species = len(set(all_species))
    most_common_idx = max(set(all_species), key=all_species.count)
    most_common_name = species_dict.get(most_common_idx, f'Unknown_{most_common_idx}')
    
    print(f"\nSPECIES STATISTICS:")
    print(f"  Total unique species used: {unique_species}")
    print(f"  Average species per sample: {df['n_species'].mean():.2f}")
    print(f"  Most common species: {most_common_name} (index {most_common_idx})")
    
    print("="*80 + "\n")
