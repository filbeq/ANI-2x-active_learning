#!/home/f.becuzzi/software/miniconda3/envs/jax-env/bin/python3

import os
import yaml
from pathlib import Path
import numpy as np
import pytraj as pt
from src.al_utils import check_file_exists, get_last_round
import h5py


# Utility function
def comp_bla(traj, single_bonds, double_bonds):
    sb_dist = pt.distance(traj, single_bonds)
    db_dist = pt.distance(traj, double_bonds)
    sb_mean = np.mean(sb_dist, axis=0)
    db_mean = np.mean(db_dist, axis=0)
    bla = sb_mean - db_mean
    return bla


# Useful masks
s_bonds_lut = [
    "@C6 @C7","@C8 @C9","@C10 @C11",
    "@C12 @C13","@C14 @C15","@C28 @C29",
    "@C30 @C31","@C32 @C33","@C34 @C35",
]

d_bonds_lut = [
    "@C5 @C6","@C7 @C8","@C9 @C10","@C11 @C12","@C13 @C14",
    "@C27 @C28","@C29 @C30","@C31 @C32","@C33 @C34","@C15 @C35",
]


# Load yaml config:
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

stock_data = cfg["source_data"]["stock"]
molname = cfg["source_data"]["molname"]
seed_list = cfg["training_seeds"]
topfile = cfg["source_data"]["topfile"]


# Find the last round folder
round_idx = get_last_round(".")
ROUND_FOLDER = f"round_{round_idx}"

print(f"Latest round: {round_idx}")


# Get training data
if round_idx == 0:
    print(f"Round {round_idx}: loading stock training data")
    train_data_path = os.path.dirname(stock_data)
    train_data_file = stock_data
else:
    print(f"Round {round_idx}: loading expanded training data")
    prev_round = f"round_{round_idx-1}"
    train_data_path = os.path.join(prev_round, "calcs")
    train_data_file = os.path.join(train_data_path, f"{molname}_train.h5")


# Check dataset existence
check_file_exists(train_data_file, "training dataset")


# Get top file
script_dir = Path(__file__).parent.resolve()
src_folder = script_dir / "src" / "dyn"
top_file = os.path.join(src_folder, f"{topfile}.parm7")
check_file_exists(top_file, "file")

# Open latest train_dataset
with h5py.File(train_data_file, "r") as f:
    mol = f[list(train_file.keys())[0]]
    coords_tr_val = mol["coordinates"][:]

# Convert coords --> traj
tr_val_traj = pt.Trajectory(xyz=coords_tr_val, top=top_file)
bond_s = pt.distance(tr_val_traj, mask=s_bonds_lut)
bond_d = pt.distance(tr_val_traj, mask=d_bonds_lut)
bla = comp_bla(tr_val_traj, s_bonds_lut, d_bonds_lut)


# Get idxs where bla < 0
neg_idx = []
for i in range(len(bla)):
    if bla[i] < 0:
        neg_idx.append(i)
neg_idx = np.asarray(neg_idx, dtype=int)


# Save idxs
save_path = os.path.join(train_data_path, "negative_bla_idx.npy")
np.save(save_path, neg_idx)
print(f"Negative bla idx saved in {save_path}")
print("\n***********************************************\n")