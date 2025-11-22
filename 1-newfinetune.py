#!/home/f.becuzzi/software/miniconda3/envs/torchani/bin/python3


#1. newfinetune.py ----------                                                    
#    --> Create new round folder                                                  
#   --> [TORCHANI] perform the finetning using stock_data + data sampled from previous round
#                   (if round.n-1 do not exists use only stock data) 


import os
import re
import torch
from src.al_utils import QbcFinetuning, check_file_exists, check_dir_exists
from src.exec_logger import log_script_start, log_script_end, LOG_FILENAME


# Determine round idx
rounds = [int(re.findall(r'\d+', d)[0]) for d in os.listdir('.') if os.path.isdir(d) and re.match(r'^round_\d+$', d)]
round_idx = max(rounds)+1 if rounds else 0
ROUND_FOLDER = f'round_{round_idx}'


# Create new round folder
os.makedirs(ROUND_FOLDER, exist_ok=True)
print(f'{ROUND_FOLDER} created.\n')


# Log script start
if os.path.exists(os.path.join(ROUND_FOLDER, LOG_FILENAME)):
    os.remove(os.path.join(ROUND_FOLDER, LOG_FILENAME))
log_script_start(script_name=os.path.basename(__file__), round_folder=ROUND_FOLDER)


# Set the device 
device   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# Get training data: energies: hartree, forces: hartree/A
if round_idx == 0:
    print(f'Round {round_idx}: loading stock training data')
    train_data='/home/f.becuzzi/ML_Lutein/train_ground_state/MD_new/torchani/dataset/lutein_train_wB97x_float32.h5'
else:
    print(f'Round {round_idx}: loading expanded training data')
    prev_round = f'round_{round_idx-1}'
    check_dir_exists(os.path.join(prev_round, "calcs"), "previous round calcs folder")
    train_data=os.path.join(prev_round, "calcs", "lutein_train.h5")


# Check dataset existence
check_file_exists(train_data, "training dataset")


# Set parameters
train_params={
    'batch_size':    64,
    'factor':        0.5,
    'patience':      10,
    'min_lr':        1e-7,
    'max_epochs':    300,
    'patience_es':   25,
    'force_weight':  0.4,
    'initial_lr':    1e-6,
    'target_lr':     1e-5,
    'warmup_steps':  20,
    'max_norm' :     1.0
}


# Training
print('Training ensemble...')
print(train_params)
QbcFinetuning(
    trainval_data=train_data,
    train_params=train_params,
    seeds=[42, 17, 29, 73, 101, 202, 404, 777],
    device=device,
    round_folder=ROUND_FOLDER
    )
print('DONE.')


# Log script end
log_script_end(script_name=os.path.basename(__file__), round_folder=ROUND_FOLDER)
