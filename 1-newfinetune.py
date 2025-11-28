#!/home/f.becuzzi/software/miniconda3/envs/torchani/bin/python3

#1. newfinetune.py ----------                                                    
#    --> Create new round folder                                                  
#   --> [TORCHANI] perform the finetning using stock_data + data sampled from previous round
#                   (if round.n-1 do not exists use only stock data) 


import os
import torch
import yaml
from src.al_utils import QbcFinetuning, check_file_exists, check_dir_exists, get_last_round
from src.exec_logger import log_script_start, log_script_end, LOG_FILENAME


# Load yaml config:
with open("config.yaml", "r") as f:
    cfg=yaml.safe_load(f)

train_params = cfg["training"]
seed_list    = cfg["training_seeds"]
stock_data   = cfg["source_data"]["stock"]
prev_name    = cfg["source_data"]["prev_name"]
for key in ["initial_lr", "target_lr", "min_lr"]:
    train_params[key] = float(train_params[key])

# Determine round idx
last = get_last_round(".")
round_idx = last + 1
ROUND_FOLDER = f"round_{round_idx}"


# Create new round folder
os.makedirs(ROUND_FOLDER, exist_ok=True)
print(f'{ROUND_FOLDER} created.\n')


# Log script start
log_path = os.path.join(ROUND_FOLDER, LOG_FILENAME)
if os.path.exists(log_path):
    os.remove(log_path)
log_script_start(
    script_name=os.path.basename(__file__),
    round_folder=ROUND_FOLDER
)


# Set the device 
device   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# Get training data: energies: hartree, forces: hartree/A
if round_idx == 0:
    print(f'Round {round_idx}: loading stock training data')
    train_data = stock_data
else:
    print(f'Round {round_idx}: loading expanded training data')
    
    prev_round = f'round_{round_idx-1}'
    
    calc_dir = os.path.join(prev_round, "calcs")
    check_dir_exists(calc_dir, "previous round calcs folder")

    train_data=os.path.join(calc_dir, prev_name)


# Check dataset existence
check_file_exists(train_data, "training dataset")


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
log_script_end(
    script_name=os.path.basename(__file__),
    round_folder=ROUND_FOLDER
)
