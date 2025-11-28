#!/home/f.becuzzi/software/miniconda3/envs/jax-env/bin/python3

import os
import re
import numpy as np
import pytraj as pt
from src.al_utils import check_dir_exists, check_file_exists
import h5py
import random

def comp_bla(traj, single_bonds, double_bonds):
    sb_dist = pt.distance(traj, single_bonds)
    db_dist = pt.distance(traj, double_bonds)
    sb_mean = np.mean(sb_dist, axis=0)
    db_mean = np.mean(db_dist, axis=0)
    bla = sb_mean - db_mean
    return bla

s_bonds_lut = [
    "@C6 @C7",
    "@C8 @C9",
    "@C10 @C11",
    "@C12 @C13",
    "@C14 @C15",
    "@C28 @C29",
    "@C30 @C31",
    "@C32 @C33",
    "@C34 @C35",
]
 
d_bonds_lut = [
    "@C5 @C6",
    "@C7 @C8",
    "@C9 @C10",
    "@C11 @C12",
    "@C13 @C14",
    "@C27 @C28",
    "@C29 @C30",
    "@C31 @C32",
    "@C33 @C34",
    "@C15 @C35",
]

# Find the last round folder                                                    
rounds = [int(re.findall(r'\d+', d)[0]) for d in os.listdir('.') if os.path.isdir(d) and re.match(r'^round_\d+$', d)]
round_idx = max(rounds) if rounds else 0                                        
ROUND_FOLDER = f'round_{round_idx}'

print(f'Latest round: {round_idx}') 


# Get training data: energies: hartree, forces: hartree/A
if round_idx == 0:
    print(f'Round {round_idx}: loading stock training data')
    train_data_path = '/home/f.becuzzi/ML_Lutein/train_ground_state/MD_new/torchani/dataset'
    train_data_file = os.path.join(train_data_path, 'lutein_train_wB97x_float32.h5')

else:
    print(f'Round {round_idx}: loading expanded training data')
    prev_round = f'round_{round_idx-1}'
    train_data_path=os.path.join(prev_round, "calcs")
    train_data_file = os.path.join(train_data_path, "lutein_train.h5")


                                                                                
# Check dataset existence                                                       
check_file_exists(train_data_file, "training dataset") 


# get top file
src_folder       = 'src/dyn'
top_file         = os.path.join(src_folder,'LUT_new.parm7')
check_file_exists(top_file, 'file')

# Get latest train_dataset
with h5py.File(train_data_file,'r') as train_file:
    mol_name='lutein_train'
    mol = train_file[mol_name]
    coords_tr_val = mol['coordinates'][:]

seed=42
random.seed(seed)
np.random.seed(seed)

N=len(coords_tr_val)
perm = np.random.permutation(N)
split_idx = int(0.8 * N)                                                        
train_idx = perm[:split_idx]                                                    
coords_train = coords_tr_val[train_idx].astype(np.float64)


train_traj=pt.Trajectory(xyz=coords_train,top=top_file)


bond_s  = pt.distance(train_traj, mask=s_bonds_lut)
bond_d  = pt.distance(train_traj, mask=d_bonds_lut)
bla     = comp_bla(train_traj, s_bonds_lut, d_bonds_lut)

neg_idx=[]
for i in range(len(bla)):
    if bla[i] < 0:
        neg_idx.append(i)

neg_idx=np.asarray(neg_idx,dtype=int)
neg_idx_original = train_idx[neg_idx]


for i in range(len(neg_idx_original)):
        print(neg_idx_original[i])

# save
save_path=os.path.join(train_data_path,'negative_bla_idx.npy')
np.save(save_path, neg_idx_original)
print(f'Negative bla idx saved in {save_path}') 





