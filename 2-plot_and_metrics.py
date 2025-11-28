#!/home/f.becuzzi/software/miniconda3/envs/torchani/bin/python3

#2-plot_and_metrics.py
#  --> calculate new metrics
#  --> plot new learning curves
#  --> plot energy scatter plot


import os
import yaml
import numpy as np
import matplotlib.pyplot as plt
from src.al_utils import ComputeMetrics, EvaluateWithEnsemble, get_last_round
from src.plot_utils import energy_scatter, learning_curve, plot_training_metrics, plot_forces_CO, plot_forces_H
from src.refine_utils import h2kcalmol 
from src.al_utils import check_dir_exists, check_file_exists
from src.exec_logger import log_script_start, log_script_end
import torch
import h5py
import random


# Load yaml config:
with open("config.yaml", "r") as f:
    cfg=yaml.safe_load(f)

stock_data   = cfg["source_data"]["stock"]
t_data       = cfg["source_data"]["test"]
prev_name    = cfg["source_data"]["prev_name"]
N_train      = cfg["sample_points"]["N_train"]
seed_list    = cfg["training_seeds"]
debug        = cfg.get("settings", {}).get("debug", False)

# Find the last round folder
round_idx= get_last_round(".")
ROUND_FOLDER = f'round_{round_idx}'


# Log script start
log_script_start(
    script_name=os.path.basename(__file__),
    round_folder=ROUND_FOLDER
)

print(f'Latest round: {round_idx}')


# Loading train and test data: energies in hartree, forces in hartree/A
if round_idx == 0:
    train_data=stock_data
else:
    prev_round_calcs = f"round_{round_idx-1}/calcs"
    check_dir_exists(prev_round_calcs, "Folder")
    train_data=os.path.join(prev_round_calcs, prev_name)

test_data = t_data


# File existance checks
check_file_exists(train_data, "training dataset")
check_file_exists(test_data, "test dataset")
check_dir_exists(ROUND_FOLDER, "latest round folder")

model_params_path = os.path.join(ROUND_FOLDER, "qbc_results", "params")
plot_folder = os.path.join(ROUND_FOLDER, "qbc_results")

check_dir_exists(model_params_path, "ensemble parameter folder")
check_dir_exists(plot_folder, "qbc_results folder")


# plotting metrics of last training
print('\nPlotting metrics of last training...')

plot_metrics_path=os.path.join(plot_folder,'metrics','plots')
os.makedirs(plot_metrics_path, exist_ok=True)

plot_training_metrics(
    params_path=os.path.join(plot_folder,'metrics'),
    save_path=plot_metrics_path
    )


# Set the device 
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# Load data from h5 file
# The seed is the one used for the train-validation split of the
# first model of the ensamble
seed = seed_list[0]

with h5py.File(train_data, 'r') as f:
    mol_tr_val = f['lutein_train']
    coords_tr_val         = mol_tr_val['coordinates'][:]       
    atomic_numbers_tr_val = mol_tr_val['atomic_numbers'][:] 
    energies_tr_val       = mol_tr_val["energies"][:]             
    forces_tr_val         = mol_tr_val["forces"][:]
    species_tr_val        = mol_tr_val["species"][:] 

with h5py.File(test_data, 'r') as f:
    mol_test = f['lutein_test']
    coords_test         = mol_test['coordinates'][:]       
    atomic_numbers_test = mol_test['atomic_numbers'][:] 
    energies_test       = mol_test["energies"][:]             
    forces_test         = mol_test["forces"][:]
    species_test        = mol_test["species"][:]


# Set the seed 
print(f'Splitting train_val with seed={seed}...')
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

# Build the list to identify the corresponding round
stock_train_data='/home/f.becuzzi/ML_Lutein/train_ground_state/MD_new/torchani/dataset/lutein_train_wB97x_float32.h5'
with h5py.File(stock_train_data, 'r') as f:
    stock_trval = f['lutein_train']
    coords_stock = stock_trval['coordinates'][:] 

base = coords_stock.shape[0]
chunk = N_train

labels = []
labels.extend([0]*base)
for r in range(round_idx):
    labels.extend([r+1]*chunk)
labels = np.array(labels)

N = len(coords_tr_val)
perm = torch.randperm(N).numpy()
split_idx = int(0.8 * N)
train_idx = perm[:split_idx]
val_idx = perm[split_idx:]

coords_train         = coords_tr_val[train_idx]
energies_train       = energies_tr_val[train_idx]
forces_train         = forces_tr_val[train_idx]

species_train        = species_tr_val
atomic_numbers_train = atomic_numbers_tr_val

labels_train         = labels[train_idx]


# prediction on train
print('Prediction on train set...')
mean_e_train, std_e_train, mean_f_train, std_f_train, ind_e_train, ind_f_train = EvaluateWithEnsemble(
                                        np_coordinates=coords_train,
                                        np_atomic_numbers=atomic_numbers_train,
                                        model_params_path=model_params_path,
                                        device=device,
                                        return_individual=True,
                                        required_models=[0],
                                        batched=True
                                        )

if debug:
    print('[DEBUG] Train:')
    print(f'Max -- Min target energy: {np.max(energies_train)} -- {np.min(energies_train)} {energies_train.shape}')
    print(f'Max -- Min pred.  energy: {np.max(mean_e_train)} -- {np.min(mean_e_train)} {mean_e_train.shape}')
    print(f'Forces: {mean_f_train.shape}')
    if np.all(mean_e_train == ind_e_train):                                       
        print('Mean and ind energies are equal')                                 
    if np.all(mean_f_train == ind_f_train):                                       
        print('Mean and ind forces are equal\n')


# Prediction on (fixed) test
print('Prediction on test set...')
mean_e_test, std_e_test, mean_f_test, std_f_test, ind_e_test, ind_f_test = EvaluateWithEnsemble(
                                        np_coordinates=coords_test,
                                        np_atomic_numbers=atomic_numbers_test,
                                        model_params_path=model_params_path,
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

print('Calculating new metrics...')
n_rmse_e_train, n_rmse_f_train = ComputeMetrics(
        energies_train*h2kcalmol,
        forces_train*h2kcalmol,
        mean_e_train*h2kcalmol,
        mean_f_train*h2kcalmol
        )

n_rmse_e_test, n_rmse_f_test = ComputeMetrics(
        energies_test*h2kcalmol,
        forces_test*h2kcalmol,
        mean_e_test*h2kcalmol,
        mean_f_test*h2kcalmol
        )

print("RMSE for current model:")
print(f"Train - Energy: {n_rmse_e_train:.4f} kcal/mol | Forces: {n_rmse_f_train:.4f} kcal/(mol Å)")
print(f"Test  - Energy: {n_rmse_e_test:.4f} kcal/mol | Forces: {n_rmse_f_test:.4f} kcal/(mol Å)\n")


# Plotting scatter plots and new metrics
print(f'Saving scatterplot in {plot_folder} ...')

print('--> Energy ...')
if round_idx == 0:
    neg_bla_idx_path='/home/f.becuzzi/ML_Lutein/train_ground_state/MD_new/torchani/dataset/negative_bla_idx.npy'
else:
    neg_bla_idx_path=f'round_{round_idx-1}/calcs/negative_bla_idx.npy'

check_file_exists(neg_bla_idx_path, 'file')

neg_bla_idx_train=np.load(neg_bla_idx_path)
neg_bla_idx_train_local = np.where(np.isin(train_idx, neg_bla_idx_train))[0]

energy_scatter(
        target_train=energies_train*h2kcalmol,
        pred_train=mean_e_train*h2kcalmol,
        labels_train=labels_train,
        neg_bla_idx_train=neg_bla_idx_train_local,
        target_test=energies_test*h2kcalmol,
        pred_test=mean_e_test*h2kcalmol,
        save_path=os.path.join(plot_folder, 'train_energy_scatter')
        )

energy_scatter(
        target_train=energies_train*h2kcalmol,
        pred_train=mean_e_train*h2kcalmol,
        labels_train=labels_train,
        neg_bla_idx_train=neg_bla_idx_train_local,
        only_neg_bla=True,
        target_test=energies_test*h2kcalmol,
        pred_test=mean_e_test*h2kcalmol,
        save_path=os.path.join(plot_folder, 'train_energy_scatter-negbla')
        )

print('--> Forces CO ...')
plot_forces_CO(
        forces_test*h2kcalmol,
        mean_f_test*h2kcalmol,
        n_rmse_f_test,
        os.path.join(plot_folder, 'test_forces_CO')
        )

print('--> Forces H ...')
plot_forces_H(
        forces_test*h2kcalmol,
        mean_f_test*h2kcalmol,
        n_rmse_f_test,
        os.path.join(plot_folder, 'test_forces_H')
        )


# Merging metrics
old_qbc_path = f"round_{round_idx-1}/qbc_results"
if round_idx != 0:
    print(f'Loading old rmse arrays from {old_qbc_path} ...')
    
    check_dir_exists(old_qbc_path, "previous qbc_results folder")
    
    required_npy = ["rmse_e_train.npy", "rmse_e_test.npy", "rmse_f_train.npy", "rmse_f_test.npy"]
    for f_name in required_npy:
        check_file_exists(os.path.join(old_qbc_path, f_name), f_name)

    old_rmse_e_train = np.load(os.path.join(old_qbc_path,'rmse_e_train.npy'))
    old_rmse_e_test  = np.load(os.path.join(old_qbc_path,'rmse_e_test.npy'))
    old_rmse_f_train = np.load(os.path.join(old_qbc_path,'rmse_f_train.npy'))
    old_rmse_f_test  = np.load(os.path.join(old_qbc_path,'rmse_f_test.npy'))

    exp_rmse_e_train = np.append(old_rmse_e_train, n_rmse_e_train)
    exp_rmse_e_test  = np.append(old_rmse_e_test,  n_rmse_e_test) 
    exp_rmse_f_train = np.append(old_rmse_f_train, n_rmse_f_train)
    exp_rmse_f_test  = np.append(old_rmse_f_test,  n_rmse_f_test)
else:
    print('First round, creating rmse arrays...')
    exp_rmse_e_train = np.array([n_rmse_e_train])  
    exp_rmse_e_test  = np.array([n_rmse_e_test])
    exp_rmse_f_train = np.array([n_rmse_f_train])
    exp_rmse_f_test  = np.array([n_rmse_f_test])


# Saving expanded metrics
print('Saving expanded rmse arrays...')
np.save(os.path.join(plot_folder, 'rmse_e_train.npy'), exp_rmse_e_train)
np.save(os.path.join(plot_folder, 'rmse_e_test.npy'),  exp_rmse_e_test)
np.save(os.path.join(plot_folder, 'rmse_f_train.npy'), exp_rmse_f_train)
np.save(os.path.join(plot_folder, 'rmse_f_test.npy'),  exp_rmse_f_test)


# Plotting learning curves
print('Plotting learning curve...')
learning_curve(exp_rmse_e_train, exp_rmse_e_test, 'energy', os.path.join(plot_folder, 'learning_curve_energy'))
learning_curve(exp_rmse_f_train, exp_rmse_f_test, 'forces', os.path.join(plot_folder, 'learning_curve_forces'))

print('DONE.')


# Log script end
log_script_end(script_name=os.path.basename(__file__), round_folder=ROUND_FOLDER)