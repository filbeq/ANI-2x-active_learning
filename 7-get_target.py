#!/home/f.becuzzi/software/miniconda3/envs/py3/bin/python3  

# 7.get_target.py 
#   --> extract energies and forces from .log and .mel
#   --> pack them in a .h5 file


import os
import re
import h5py
import numpy as np
from tqdm import tqdm

from src.refine_utils import h2kcalmol, bohr2ang
from src.al_utils import check_dir_exists, check_file_exists
from src.exec_logger import log_script_start, log_script_end

import sys
sys.path.append('/home/f.becuzzi/molecolab_tools/meltools/src/')
sys.path.append('/home/f.becuzzi/molecolab_tools/qmip1/src/')

import mel_utils as mu
from gauopen import QCMatEl as qcm
from gauopen import QCOpMat as qco




def extract_energy(logfile_path):

    """Extract SCF energies (in kcal/mol) from Gaussian .log files"""

    energies = []
    log_files = sorted([f for f in os.listdir(logfile_path) if f.endswith(".log")])
    for filename in tqdm(log_files, desc="Energy"):
        full_path = os.path.join(logfile_path, filename)
        with open(full_path, 'r') as f:
            for line in f:
                if 'SCF Done:  E(RwB97X) =' in line:
                    parts = line.split()
                    idx = parts.index('=') + 1
                    energy = float(parts[idx])*h2kcalmol
                    energies.append(energy)
    
    energies = np.asarray(energies)

    return energies

def extract_forces(melfile_path):

    """Extract forces (in kcal/mol/Å) from .mel files"""

    root_path = os.path.join(os.getcwd(), melfile_path)
    
    forces = []
    mel_files = sorted([f for f in os.listdir(root_path) if f.endswith(".mel")])
    for f in tqdm(mel_files, desc='Forces'):
        Mel_extr = mu.MelDataExtractor.from_file(os.path.join(root_path, f))
        forces.append(Mel_extr.Forces.reshape((98, 3))*h2kcalmol / bohr2ang)

    return np.asarray(forces)

def merge_to_h5(coords, energies, forces, stock_dataset, out_path, merge=True):
    
    """Merge new data (in kcal/mol) into existing .h5 dataset (in Hartree)"""

    check_file_exists(stock_dataset, 'stock dataset')

    with h5py.File(stock_dataset, 'r') as f_in:
        mol_name = list(f_in.keys())[0]
        mol_in   = f_in[mol_name]

        atomic_numbers = mol_in['atomic_numbers'][:]
        species = mol_in['species'][:]

        if merge:
            coords_old = mol_in['coordinates'][:]
            energies_old = mol_in['energies'][:]
            forces_old = mol_in['forces'][:]
        
            coords_all = np.concatenate([coords_old, coords], axis=0).astype(np.float32)
            energies_all =  np.concatenate(
                [energies_old, energies/h2kcalmol],
                axis=0
                ).astype(np.float32)
            forces_all =  np.concatenate(
                [forces_old, forces/h2kcalmol], 
                axis=0
                ).astype(np.float32)
        else:
            coords_all = coords.astype(np.float32)
            energies_all = (energies/h2kcalmol)
            forces_all = (forces/h2kcalmol).astype(np.float32)

    with h5py.File(out_path, 'w') as f_out:
        mol_out = f_out.create_group(mol_name)
        mol_out.create_dataset('coordinates', data=coords_all)
        mol_out.create_dataset('energies', data=energies_all)
        mol_out.create_dataset('forces', data=forces_all)
        mol_out.create_dataset('atomic_numbers', data=atomic_numbers)
        mol_out.create_dataset('species', data=species)

    mode = 'merged' if merge else 'created'
    print(f'H5 file {mode} saved in: {out_path} (coordinates shape: {coords_all.shape})')

############################################################



if (__name__ == '__main__'):
    

    debug = True


    # Find the last round folder
    rounds = [int(re.findall(r'\d+', d)[0]) for d in os.listdir('.') if os.path.isdir(d) and re.match(r'^round_\d+$', d)]
    round_idx = max(rounds) if rounds else 0
    ROUND_FOLDER = f'round_{round_idx}'
    
  
    # Log script start
    log_script_start(script_name=os.path.basename(__file__), round_folder=ROUND_FOLDER)
    
    print(f'Latest round: {round_idx}')


    # Get useful paths 
    calc_dir = os.path.join(ROUND_FOLDER, 'calcs')
    train_calc_dir = os.path.join(calc_dir, 'train')
    test_calc_dir  = os.path.join(calc_dir, 'test')
    sampled_dir = os.path.join(ROUND_FOLDER, 'sampled_points')

    for d in [ROUND_FOLDER, calc_dir, train_calc_dir, test_calc_dir, sampled_dir]: 
        check_dir_exists(d, 'directory')


    # Extract energies and forces:  
    print(f'Extracting training label from {train_calc_dir} ...')
    train_energies =  extract_energy(train_calc_dir)   # kcal/mol
    train_forces   = -extract_forces(train_calc_dir)   # kcal/(mol*A)
    
    if debug:                                                                       
        print('[DEBUG] New Train:')                                               
        print(f'Max -- Min target energy: {np.max(train_energies)} -- {np.min(train_energies)} {train_energies.shape}') 
        print(f'Forces: {train_forces.shape}\n')
    
    print(f'Extracting temp test label from {test_calc_dir} ...')
    test_energies  =  extract_energy(test_calc_dir)    # kcal/mol
    test_forces    = -extract_forces(test_calc_dir)    # kcal/(mol*A)
    
    if debug:                                                                       
        print('[DEBUG] New temp test:')                                               
        print(f'Max -- Min target energy: {np.max(test_energies)} -- {np.min(test_energies)} {test_energies.shape}') 
        print(f'Forces: {test_forces.shape}\n')
    

    # Save energies and forces as .npy files
    np.save(os.path.join(calc_dir, 'train_energies.npy'), train_energies)
    np.save(os.path.join(calc_dir, 'train_forces.npy'), train_forces)
    np.save(os.path.join(calc_dir, 'test_energies.npy'), test_energies)
    np.save(os.path.join(calc_dir, 'test_forces.npy'), test_forces)

    print('Packing data into h5 file: train will be merged with the existing one')
    
    
    # Load coordinates of new train and test set
    train_coords = os.path.join(sampled_dir, 'train_coords.npy')
    test_coords  = os.path.join(sampled_dir, 'test_temp_coords.npy') 
    for f in [train_coords, test_coords]: 
        check_file_exists(f, 'file')
    
    train_coords = np.load(train_coords)
    test_coords  = np.load(test_coords)
    
    if round_idx > 0:
        prev_round = round_idx - 1
        stock_dataset = f'round_{prev_round}/calcs/lutein_train.h5'
        print(f'Stock dataset chosen: from previous round ({stock_dataset})')
    else:
        stock_dataset = '/home/f.becuzzi/ML_Lutein/train_ground_state/MD_new/torchani/dataset/lutein_train_wB97x_float32.h5'
        print(f'Stock dataset chosen: stock ({stock_dataset})')
    

    # Declare new out paths
    out_new_train = os.path.join(calc_dir, 'lutein_train.h5')
    out_new_test  = os.path.join(calc_dir, 'lutein_test.h5')
    

    # Perform merge
    # ACHTUNG! The stock dataset has energies in hartree and forces in hartree/A
    #          So we need to convert new energies and forces back to hartree and hartree/A
    merge_to_h5(
        coords=train_coords,
        energies=train_energies,       # kcal/mol
        forces=train_forces,           # kcal/(mol*A)
        stock_dataset=stock_dataset,   # energies are in hartree, forces in hartree/A
        out_path=out_new_train,
        merge=True
        )
    
    merge_to_h5(
        coords=test_coords,
        energies=test_energies,
        forces=test_forces,
        stock_dataset=stock_dataset,
        out_path=out_new_test,
        merge=False)

    print('DONE.')
    
    
    # Log script end
    log_script_end(script_name=os.path.basename(__file__), round_folder=ROUND_FOLDER)
