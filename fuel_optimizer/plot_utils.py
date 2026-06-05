import pandas as pd
import json
from pathlib import Path


# ============================================================================
# LOAD SPECIES NAMES FROM XLSX
# ============================================================================
def load_species_names(xlsx_path):
    """Load species names and classes from XLSX file"""
    df_species = pd.read_excel(xlsx_path)
    
    if 'CHEMKIN' not in df_species.columns:
        raise ValueError("XLSX file must contain a 'CHEMKIN' column")
    if 'Class' not in df_species.columns:
        raise ValueError("XLSX file must contain a 'Class' column")
    
    # Create dictionaries mapping index to species name and class
    species_dict = {i: name for i, name in enumerate(df_species['CHEMKIN'])}
    class_dict = {i: cls for i, cls in enumerate(df_species['Class'])}
    
    print(f"Loaded {len(species_dict)} species names from XLSX file")
    return species_dict, class_dict


# ============================================================================
# LOAD ALL JSON FILES FROM FOLDER
# ============================================================================
def load_json_files(folder_path, mf_values=None):
    """Load all JSON files from a folder and combine them with MF values"""
    all_data = []
    json_files = sorted(list(Path(folder_path).glob('*.json')))
    
    print(f"Found {len(json_files)} JSON files")
    
    for idx, file_path in enumerate(json_files):
        with open(file_path, 'r') as f:
            data = json.load(f)
            # If it's a list of records, extend; if single record, append
            if isinstance(data, list):
                # If MF values provided, assign them sequentially
                if mf_values is not None:
                    for i, item in enumerate(data):
                        mf_idx = idx * len(data) + i if idx * len(data) + i < len(mf_values) else None
                        item['MF'] = mf_values[mf_idx] if mf_idx is not None else None
                all_data.extend(data)
            else:
                # Single record per file
                if mf_values is not None and idx < len(mf_values):
                    data['MF'] = mf_values[idx]
                all_data.append(data)
    
    print(f"Loaded {len(all_data)} total records")
    if mf_values is not None:
        print(f"Loaded MF from the database.")
    return all_data

# ============================================================================
# CONVERT TO DATAFRAME
# ============================================================================
def create_dataframe(data, species_dict, class_dict):
    """Convert JSON data to structured DataFrame with species names and classes"""
    records = []
    
    for item in data:
        record = {
            'objective': item['objective'],
            'fixed_species_name': item.get('fixed_species_name', 'Unknown'),
            'n_species': len(item['selected_species']),
            'MF': item.get('MF', None)  # Add MF if it exists
        }
        
        # Add properties
        for prop_name, prop_value in item['properties'].items():
            record[prop_name] = prop_value
        
        # Add species, proportions, and classes
        for i, (species_idx, proportion) in enumerate(zip(item['selected_species'], 
                                                            item['proportions'])):
            species_name = species_dict.get(species_idx, f'Unknown_{species_idx}')
            species_class = class_dict.get(species_idx, 'Unknown')
            
            record[f'species_{i}'] = species_idx
            record[f'species_{i}_name'] = species_name
            record[f'species_{i}_class'] = species_class
            record[f'proportion_{i}'] = proportion
        
        records.append(record)
    
    df = pd.DataFrame(records)
    return df, data
