#!/home/f.becuzzi/software/miniconda3/envs/torchani/bin/python3

#6. get_new_labels.py ------
#   --> create folder 'calcs'
#   --> prepare input files
#   --> wait for launch


import os
import re
import numpy as np
import shutil
from src.al_utils import check_dir_exists, check_file_exists
from src.exec_logger import log_script_start, log_script_end

ztosymb = {1: 'H', 6: 'C', 7: 'N', 8: 'O', 16: 'S'}


# Function that create the .com files
def write_com(filename, coords, symbols, route_lines):
    with open(filename, 'w') as f:
        # write route section
        f.writelines(route_lines)
        # Write coordinates
        for sym, xyz in zip(symbols, coords):
            f.write(f'{sym}   {xyz[0]:.6f}   {xyz[1]:.6f}   {xyz[2]:.6f}\n')
        f.write('\n')
        mel_path =os.path.abspath(filename).replace('.com', '.mel')
        f.write(f'{mel_path}\n')
        f.write('\n')

if __name__ == '__main__':

    # Find the last round folder
    rounds = [int(re.findall(r'\d+', d)[0]) for d in os.listdir('.') if os.path.isdir(d) and re.match(r'^round_\d+$', d)]
    round_idx = max(rounds) if rounds else 0
    ROUND_FOLDER = f'round_{round_idx}'


    # Log script start
    log_script_start(script_name=os.path.basename(__file__), round_folder=ROUND_FOLDER)

    print(f'Latest round: {round_idx}')


    # Creating folders for calculations
    calc_dir = os.path.join(ROUND_FOLDER, 'calcs')
    train_calc_dir = os.path.join(calc_dir, 'train')
    test_calc_dir  = os.path.join(calc_dir, 'test')

    for d in [ROUND_FOLDER]:
        check_dir_exists(d,'directory')

    os.makedirs(calc_dir, exist_ok=True)
    os.makedirs(train_calc_dir, exist_ok=True)
    os.makedirs(test_calc_dir, exist_ok=True)
    print(f'Calculation folders created in {calc_dir}')


    # Getting paths
    sampled_dir      = os.path.join(ROUND_FOLDER, 'sampled_points')
    train_array_path = os.path.join(sampled_dir, 'train_coords.npy')
    test_array_path  = os.path.join(sampled_dir, 'test_temp_coords.npy')
    atnums_path      = os.path.join(ROUND_FOLDER, 'sampled_points', 'atnums.npy')

    src_path         = 'src/calcs'
    route_path       = os.path.join(src_path, 'route.in')
    submit_path      = os.path.join(src_path, 'submit.sh')


    # Checking files existence
    for path in [train_array_path, test_array_path, atnums_path, route_path, submit_path]:
        check_file_exists(path, 'file')


    # Loading data
    train_coords = np.load(train_array_path)
    test_coords  = np.load(test_array_path)
    atnums       = np.load(atnums_path)
    print(f'Loaded train coords from {train_array_path} with shape {train_coords.shape}')
    print(f'Loaded test coords from {test_array_path} with shape {test_coords.shape}')
    print(f'Loaded atnums from {atnums_path} with shape {atnums.shape}')


    # Load route file
    with open(route_path, 'r') as f:
        route_lines = f.readlines()


    # Convert atnums to symbols
    try:
        symbols = [ztosymb[int(atnum)] for atnum in atnums]
    except KeyError as e:
        raise ValueError(f"Unknown atomic number in atnums: {e.args[0]}")


    # Creating .com files for training points
    print('Creating .com files for training points...')
    for i, coords in enumerate(train_coords):
        com_filename = os.path.join(train_calc_dir, f'train_point_{i:04d}.com')
        write_com(com_filename, coords, symbols, route_lines)


    # Creating .com files for test points
    print('Creating .com files for test points...')
    for i, coords in enumerate(test_coords):
        com_filename = os.path.join(test_calc_dir, f'test_point_{i:04d}.com')
        write_com(com_filename, coords, symbols, route_lines)


    # Copy submit scripts
    shutil.copy2(submit_path, train_calc_dir)
    shutil.copy2(submit_path, test_calc_dir)
    print('Input files prepared. Please launch the calculations in the calcs folder.')

    print('DONE.')


    # Log script end
    log_script_end(script_name=os.path.basename(__file__), round_folder=ROUND_FOLDER)
