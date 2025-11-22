#!/home/f.becuzzi/software/miniconda3/envs/torchani/bin/python3

#5. extract_training.py -------
#   --> [TORCHANI] use error on candidates to get new train points


import os
import re
import torch
import numpy as np
from src.al_utils import QbcSelector
from src.al_utils import check_dir_exists, check_file_exists
from src.exec_logger import log_script_start, log_script_end


N_train = 640  # Number of new training points to be selected by QbC



# Find the last round folder
rounds = [int(re.findall(r'\d+', d)[0]) for d in os.listdir('.') if os.path.isdir(d) and re.match(r'^round_\d+$', d)]
round_idx = max(rounds) if rounds else 0
ROUND_FOLDER = f'round_{round_idx}'


# Log script start
log_script_start(script_name=os.path.basename(__file__), round_folder=ROUND_FOLDER)

print(f'Latest round: {round_idx}')


# Define paths
new_points_dir = os.path.join(ROUND_FOLDER,'sampled_points')
train_cand_coords_path=os.path.join(new_points_dir,'train_candidates_coords.npy')
atnums_path=os.path.join(new_points_dir,'atnums.npy')
model_params_path=os.path.join(ROUND_FOLDER, 'qbc_results/params')


# Check directory and files
check_dir_exists(ROUND_FOLDER, "round folder")
check_dir_exists(new_points_dir, "sampled_points folder")
check_dir_exists(model_params_path, "model params folder")

check_file_exists(train_cand_coords_path, "train candidates coordinates")
check_file_exists(atnums_path, "atomic numbers file")


# Set the device 
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  


# Load data
print(f'Getting train candidates and atnums from {new_points_dir} ...')
train_candidates_coords = np.load(train_cand_coords_path)
atnums                  = np.load(atnums_path)


# Run QbC selection
print(f'Selecting train candidates with QbC using model params from {model_params_path} ...')
new_training_points = QbcSelector(
        train_candidates_coords=train_candidates_coords.astype(np.float32),
        atnums=atnums,
        model_params_path=model_params_path,
        device=device,
        n_train=N_train
        )
print(f'New training points shape: {new_training_points.shape}')


# Save new training points
output_file = os.path.join(new_points_dir, 'train_coords.npy')
if os.path.exists(output_file):
    print(f"[WARNING] {output_file} already exists and will be overwritten.")
    
np.save(output_file, new_training_points)
print(f'New training points saved in {new_points_dir}')

print('DONE.')


# Log script end
log_script_end(script_name=os.path.basename(__file__), round_folder=ROUND_FOLDER)
