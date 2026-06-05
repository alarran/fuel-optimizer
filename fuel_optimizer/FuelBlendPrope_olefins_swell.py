
# -*- coding: utf-8 -*-
"""
## ADAPTED CODE FROM MATLAB ##
% This function takes a single fuel blend composition and the species
% database, and calculates the blended fuel properties.

% The input Composition can either be a single-rowed table where each
% variable/column is the mole fraction of each component species, or as a
% 1x1 structure where every field contains the mole fraction of each
% component species.

% The column/variable names or the field names must be the CHEMKIN species
% name listed in the species database.

% The output is a structure, with the properties as the field names. Mass
% fraction and volume fraction can also be extracted, where they are
% structures with each species as a field name.


% Author: Ana
% Last Updated: January 2026

"""

import numpy as np
import pandas as pd
from fuel_optimizer.polyfix import polyfix_ana

def calculate_fuel_blending_properties(proportions, selected_spec, species_database_names, species_database):

    composition_species_names  = list(species_database_names.loc[selected_spec])
    composition_species_names_edit = composition_species_names.copy()
    
    num_species = len(composition_species_names)
    # This functions searches the position of the species in the database properties file
    database_species_index = [
        species_database[species_database['CHEMKIN'] == name].index[0]
        for name in composition_species_names_edit
    ]
    
    selected_species = list(species_database_names[selected_spec])
    # not_selected_species = [species for species in species_database_names if species not in selected_species]
    
    composition = pd.Series(proportions, index=selected_species)
    # notcomp = pd.DataFrame([0]* len(not_selected_species), index=not_selected_species)
    # composition = pd.concat([comp.squeeze(), notcomp.squeeze()], axis=0)
    
    # del proportions, selected_species
    
    # composition_species_names  = list(composition.index)
    # composition_species_names_edit = composition_species_names.copy()
    
    # num_species = len(composition_species_names)
    # # This functions searches the position of the species in the database properties file
    # database_species_index = [
    #     species_database[species_database['CHEMKIN'] == name].index[0]
    #     for name in composition_species_names_edit
    # ]
    
    properties = {}
    olefins_list = ['CYCHEXENE','C6H12_1','C7H14_1','C7H14_2','IC8D4','C8H141_5_3_4','C16H32_4','C7H14_1_2','C18H36_4',
     'C20H40_4','I24C7D13','C9H18_1','NBCH_1ENE','DCLD1','C10H20_1_2','AC12H24','AC15H30','BC16H32']
    ### Check olefin constraint
    properties_name = 'olefins'
    total_olefin_proportion = 0
    olefin_species_found = []  
    
    for species_name in composition_species_names:
        if species_name in olefins_list:
            olefin_species_found.append(species_name)
            total_olefin_proportion += composition[species_name]
            
    properties[properties_name] = total_olefin_proportion

    
    #%% Molecular Weight
    properties_name = 'MW'
    if not species_database.loc[database_species_index, properties_name].isna().any():
        properties[properties_name] = sum(
            composition[composition_species_names[i]] * species_database.loc[database_species_index[i], properties_name]
            for i in range(num_species)
        )
    else:
        properties[properties_name] = np.nan
    
    #%% Mass Fraction Calculations
    mass_fraction = {}
    if not species_database.loc[database_species_index, 'MW'].isna().any():
        for i in range(num_species):
            species_name = composition_species_names[i]
            mass_fraction[species_name] = (
                composition[species_name] * species_database.loc[database_species_index[i], 'MW'] / properties['MW']
            )
    else:
        mass_fraction = np.nan

    #%% Net Heat of Combustion
    properties_name = 'Net_Heat_of_Combustion'
    if not species_database.loc[database_species_index, properties_name].isna().any():
        properties[properties_name] = sum(
            mass_fraction[composition_species_names[i]] * species_database.loc[database_species_index[i], properties_name]
            for i in range(num_species)
        )
    else:
        properties[properties_name] = np.nan

    #%% Density
    properties_name = 'Density_15C'
    if not species_database.loc[database_species_index, properties_name].isna().any():
        density_reciprocal = sum(
            mass_fraction[composition_species_names[i]] / species_database.loc[database_species_index[i], properties_name]
            for i in range(num_species)
        )
        properties[properties_name] = 1 / density_reciprocal
    else:
        properties[properties_name] = np.nan

    #%% Volume Fraction Calculation
    volume_fraction = {}
    if not species_database.loc[database_species_index, 'Density_15C'].isna().any():
        for i in range(num_species):
            species_name = composition_species_names[i]
            volume_fraction[species_name] = (
                mass_fraction[species_name] * properties['Density_15C'] / species_database.loc[database_species_index[i], 'Density_15C']
            )
    else:
        volume_fraction = np.nan

    #%% Viscosity
    properties_name = 'Viscosity_-20C'
    if not species_database.loc[database_species_index, properties_name].isna().any():
        weighted_viscosity = sum(
            mass_fraction[composition_species_names[i]] *
            np.log10(species_database.loc[database_species_index[i], 'Density_15C']) *
            species_database.loc[database_species_index[i], properties_name]
            for i in range(num_species)
        )
        properties[properties_name] = weighted_viscosity / np.log10(properties['Density_15C'])
    else:
        properties[properties_name] = np.nan

    #%% Flash Point
    properties_name = "Flash_Point"
    I_flash = 0
    if not species_database.loc[database_species_index, properties_name].isna().any():
        for n_species in range(len(database_species_index)):
            I_flash += (
                volume_fraction[composition_species_names[n_species]]
                * 10 ** (-6.1188 + (4345.2 / (((9 / 5) * species_database.loc[database_species_index[n_species], properties_name]) + 32 + 383)))
            )
        properties[properties_name] = (5 / 9) * ((4345.2 / (np.log10(I_flash) + 6.1188)) - 383 - 32)
    else:
        properties[properties_name] = np.nan

    #%% Flash Point Thiele
    properties_name = "Flash_Point_Thiele"
    I_flash2 = 0
    if not species_database.loc[database_species_index, "Flash_Point"].isna().any():
        for n_species in range(len(database_species_index)):
            I_flash2 += (
                volume_fraction[composition_species_names[n_species]]
                * 10 ** (-(((9 / 5) * species_database.loc[database_species_index[n_species], "Flash_Point"]) + 32) / 100)
            )
        properties[properties_name] = (5 / 9) * ((-100 * np.log10(I_flash2) - 32))
    else:
        properties[properties_name] = np.nan

    #%% Freezing Point
    # properties_name = "Freeze_Point"
    # I_freezing = 0
    # if not species_database.loc[database_species_index, properties_name].isna().any():
    #     for n_species in range(len(database_species_index)):
    #         I_freezing += (
    #             volume_fraction[composition_species_names[n_species]]
    #             * (3.23 * 10 ** -6)
    #             * 1.067 ** (species_database.loc[database_species_index[n_species], properties_name] + 273.15)
    #         )
    #     properties[properties_name] = (193.798 + 15.379 * np.log(I_freezing)) - 273.15
    # else:
    #     properties[properties_name] = np.nan

    ### NEW FORMULATION
    properties_name = "Freeze_Point"
    T_freezing = 0
    if not species_database.loc[database_species_index, properties_name].isna().any():
        for n_species in range(len(database_species_index)):
            T_freezing += (
                volume_fraction[composition_species_names[n_species]]*species_database.loc[database_species_index[n_species], properties_name]
            )
        properties[properties_name] = T_freezing
    else:
        properties[properties_name] = np.nan    
    
    #%% Final Boiling Point
    properties_name = 'Final_Boiling_Point'
    
    # Initialize variables
    boil_test = []
    boil_t = [{}]
    t_boil_mol = 0
    t_boil_vol = 0
    t_boil_mass = 0

    # Check if there are no NaN values in the specified property
    if not np.any(np.isnan([species_database[properties_name][idx] for idx in database_species_index])):
        boiling_point_species = []

        for n_species in range(len(database_species_index)):
            boiling_point = species_database[properties_name][database_species_index[n_species]]
            boiling_point_species.append(boiling_point)
            t_boil_mol += composition[composition_species_names[n_species]] * boiling_point
            t_boil_vol += volume_fraction[composition_species_names[n_species]] * boiling_point
            t_boil_mass += mass_fraction[composition_species_names[n_species]] * boiling_point

            boil_test.append({
                "fuel": species_database['CHEMKIN'][database_species_index[n_species]],
                "mol_frac": composition[composition_species_names[n_species]],
                "vol_frac": volume_fraction[composition_species_names[n_species]],
                "mass_frac": mass_fraction[composition_species_names[n_species]],
                "tb": boiling_point
            })

        # Convert to DataFrame for processing
        boiling_test_table = pd.DataFrame(boil_test)

        # Sort by boiling point
        ascending_boil = boiling_test_table.sort_values(by='tb').reset_index(drop=True)
        ascending_boil = ascending_boil[(ascending_boil != 0).all(axis=1)].reset_index(drop=True)
        
        # Initialize boil_t
        boil_t[0]['vol'] = []
        boil_t[0]['tb'] = []
        
        num_rows = ascending_boil.shape[0]
        index = []
        
        for n in range(num_rows):
            if n == 0:
                index.append(int(np.floor(ascending_boil['vol_frac'][n] * 10000)))
            else:
                index.append(index[n - 1] + int(np.floor(ascending_boil['vol_frac'][n] * 10000)))
        
        # Populate boil_t
        for n, idx in enumerate(index):
            if n == 0:
                for nn in range(0, idx + 1):
                    boil_t[0]['vol'].append(nn)
                    boil_t[0]['tb'].append(ascending_boil['tb'][n])
            else:
                for nn in range(index[n - 1] + 1, idx + 1):
                    boil_t[0]['vol'].append(nn)
                    boil_t[0]['tb'].append(ascending_boil['tb'][n])
        
        # Calculate volume fraction
        boil_t[0]['vol_frac'] = np.array(boil_t[0]['vol']) / 100
        
        # Fit polynomial with fixed endpoints using polyfix
        t_fit = [{}]
        t_fit[0]['p'] = polyfix_ana(
            boil_t[0]['vol_frac'],
            boil_t[0]['tb'],
            3,
            [0, 100],
            [boil_t[0]['tb'][0], boil_t[0]['tb'][-1]]
        )
        
        # Evaluate properties
        # properties[properties_name] = np.polyval(t_fit[0]['p'], 100)
        properties[properties_name] = np.polyval(t_fit[0]['p'], 95) # Boiling point limitation to 95%
        properties['t_dist10'] = np.polyval(t_fit[0]['p'], 10)
    else:
        properties[properties_name] = np.nan
        properties['t_dist10'] = np.nan

    #%% Carbon, Hydrogen, and Oxygen Content
    for element in ["Carbon", "Hydrogen", "Oxygen"]:
        properties[element] = sum(
            composition[n_species] * species_database.loc[database_species_index[n_species], element]
            for n_species in range(len(database_species_index))
        )

    #%% Hydrogen/Carbon and Oxygen/Carbon Ratios
    properties["HC"] = properties["Hydrogen"] / properties["Carbon"]
    properties["OC"] = properties["Oxygen"] / properties["Carbon"]

    #%% Stoichiometric Air/Fuel Ratio
    MW_air = (1 / 4.76) * 32 + (3.76 / 4.76) * 28
    properties["AF"] = (
        ((2 * properties["Carbon"] + properties["Hydrogen"] / 2 + properties["Oxygen"]) / 2) * 4.76 * MW_air
    ) / properties["MW"] 

    #%% Double Bond Equivalency
    properties["DBE"] = (properties["Carbon"] + 1) - (properties["Hydrogen"] / 2)

    #%% Hydrocarbon Class Percentages
    hydrocarbon_classes = list(species_database.Class.dropna().unique())
    
    for class_type in hydrocarbon_classes:
        properties[class_type] = 0

    for n_species in range(len(database_species_index)):
        species_class = species_database.loc[database_species_index[n_species], "Class"]
        if species_class in hydrocarbon_classes:
            properties[species_class] += composition[n_species]

    #%% Vapor Pressure at 311K
    properties_name = "Vapor_P_311K"
    if not species_database.loc[database_species_index, properties_name].isna().any():
        properties[properties_name] = sum(
            composition[n_species] * species_database.loc[database_species_index[n_species], properties_name]
            for n_species in range(len(database_species_index))
        )
    else:
        properties[properties_name] = np.nan

    #%% Sea Swelling Rate
    properties_name = "Seal_Swelling_Rate"
    
    # Check if column exists - if not, that's the problem
    if "Seal_Swelling_Rate" not in species_database.columns:
        # Find similar column names
        similar_cols = [col for col in species_database.columns if 'seal' in col.lower() or 'swell' in col.lower()]
        if similar_cols:
            raise ValueError(f"Column 'Seal_Swelling_Rate' not found. Did you mean: {similar_cols}?")
        else:
            raise ValueError(f"Column 'Seal_Swelling_Rate' not found in database. Available columns: {species_database.columns.tolist()}")
    
    # Try to get the values
    try:
        swelling_values = species_database.loc[database_species_index, "Seal_Swelling_Rate"]
        
        if swelling_values.isna().any():
            # Find which species have NaN values
            nan_indices = [i for i, val in enumerate(swelling_values) if pd.isna(val)]
            nan_species = [composition_species_names[i] for i in nan_indices]
            raise ValueError(f"Seal_Swelling_Rate has NaN values for species: {nan_species}")
        
        sea_swelling_result = sum(
            swelling_values.iloc[i] * composition[composition_species_names[i]]
            for i in range(len(database_species_index))
        )
        properties[properties_name] = sea_swelling_result
        
    except Exception as e:
        raise ValueError(f"Error calculating Seal_Swelling_Rate: {str(e)}")
    #%% Result
    # return properties, mass_fraction, volume_fraction
    return {"10% Distillation Temperature [C]": properties['t_dist10'], 
            "Final Boiling Point [C]": properties['Final_Boiling_Point'],
            "Flash Point [C]": properties['Flash_Point'],
            "Density @ 15C [kg/m^3]": properties['Density_15C'],
            "Freezing Point [C]": properties['Freeze_Point'],
            "Viscosity @ -20C [mm.s]": properties['Viscosity_-20C'],
            "Net Heat of Combustion [MJ/kg]": properties['Net_Heat_of_Combustion'],
            "Seal_swell": properties["Seal_Swelling_Rate"],
            "Olefins": properties['olefins']}

# 'composition_species': composition_species_names
# 'olefins_list': olefins_list,
# 'olefins_found': olefin_species_found,
# 'total_olefin_prop': total_olefin_proportion