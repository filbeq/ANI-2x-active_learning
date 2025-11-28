#!/home/f.becuzzi/software/miniconda3/envs/torchani/bin/python3

# 8-test_current_round.py
# --> get energy and forces scatter plot 
#      of test point sampled from current model


import os
import yaml
import h5py

import torch
from src.al_utils   import EvaluateWithEnsemble, ComputeMetrics, check_dir_exists, check_file_exists, get_last_round
from src.plot_utils import energy_scatter, plot_forces_CO, plot_forces_H
from src.refine_utils import h2kcalmol
from src.exec_logger import log_script_start, log_script_end

import numpy as np


# Load yaml config:
with open("config.yaml", "r") as f:
     cfg=yaml.safe_load(f)

debug = cfg.get("settings", {}).get("debug", False)


# Find the last round folder
round_idx= get_last_round(".")
ROUND_FOLDER = f'round_{round_idx}'


# Log script start
log_script_start(script_name=os.path.basename(__file__), round_folder=ROUND_FOLDER)

print(f'Latest round: {round_idx}')


# Required paths
params_path = os.path.join(ROUND_FOLDER, 'qbc_results/params')
test_data   = os.path.join(ROUND_FOLDER, 'calcs/lutein_test.h5')
plot_folder = os.path.join(ROUND_FOLDER, 'qbc_results')


# Sanity checks
check_dir_exists(ROUND_FOLDER, "round folder")
check_dir_exists(params_path, "ensemble parameter folder")
check_file_exists(test_data, "test dataset")
check_dir_exists(plot_folder, "plot folder")


# Set the device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')    


# Load test data
print(f'Loading test point of current round from {test_data} ...')
with h5py.File(test_data, 'r') as f:
    if 'lutein_train' in f:
        mol_test = f['lutein_train']
        print("Warning: using group 'lutein_train' inside lutein_test.h5 (known naming issue).")
    elif 'lutein_test' in f:
        mol_test = f['lutein_test']
    else:
        raise KeyError("No valid dataset group found in lutein_test.h5")
    
    coords_test         = mol_test['coordinates'][:]
    atomic_numbers_test = mol_test['atomic_numbers'][:]
    energies_test       = mol_test["energies"][:]        # hartree
    forces_test         = mol_test["forces"][:]          # hartree/A
    species_test        = mol_test["species"][:] 


# Prediction on test set
print(f'Performing prediction on test set of current round with model params from {params_path} ...')
# energy in hartree, forces in hartree/A
mean_e_test, std_e_test, mean_f_test, std_f_test, ind_e_test, ind_f_test = EvaluateWithEnsemble(
                                        np_coordinates=coords_test,             
                                        np_atomic_numbers=atomic_numbers_test, 
                                        model_params_path=params_path,    
                                        device=device,                          
                                        return_individual=True,                 
                                        required_models=[0],
                                        batched=True                     
                                        )

if debug:                                                                       
    print('[DEBUG] Test:')                                                
    print(f'Max -- Min target energy: {np.max(energies_test)} -- {np.min(energies_test)} {energies_test.shape}')
    print(f'Max -- Min pred.  energy: {np.max(mean_e_test)} -- {np.min(mean_e_test)} {mean_e_test.shape}')
    print(f'Forces: {mean_f_test.shape}')
    if np.all(mean_e_test == ind_e_test):
        print('Mean and ind energies are equal')
    if np.all(mean_f_test == ind_f_test):
        print('Mean and ind forces are equal\n')


# Compute metrics
print('Calculating new metrics...')
# rmse_e_test in kcal/mol, rmse_f_test in kcal/(mol*A)
rmse_e_test, rmse_f_test = ComputeMetrics(                                  
        energies_test*h2kcalmol,                                                          
        forces_test*h2kcalmol,                                                               
        mean_e_test*h2kcalmol,                                                     
        mean_f_test*h2kcalmol                                                      
        )

print('RMSE:')
print(f'Energy: {rmse_e_test:.4f} kcal/mol')
print(f'Forces: {rmse_f_test:.4f} kcal/(mol A)\n')


# Generate plots
print(f'Saving temp test scatter plot in {plot_folder}...')

print('--> Energy ...')
energy_scatter(
        target_test=energies_test*h2kcalmol,
        pred_test=mean_e_test*h2kcalmol,
        save_path=os.path.join(plot_folder, 'temp_test_energy_scatter')
        )

print('--> Forces CO ...')
plot_forces_CO(
        forces_test*h2kcalmol,
        mean_f_test*h2kcalmol,
        rmse_f_test,
        os.path.join(plot_folder, 'forces_CO_temptest')
        )

print('--> Forces H ...')
plot_forces_H(
        forces_test*h2kcalmol,
        mean_f_test*h2kcalmol,
        rmse_f_test,
        os.path.join(plot_folder, 'forces_H_temptest')
        )

print('DONE.')


# Log script end
log_script_end(
    script_name=os.path.basename(__file__),
    round_folder=ROUND_FOLDER
)