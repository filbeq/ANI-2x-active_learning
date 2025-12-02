#!/home/f.becuzzi/software/miniconda3/envs/torchani/bin/python3

# 3. prepare_dyn.py ----------
#   --> create "dyn" folder
#   --> copy all required files
#   --> copy model0 in MLserver
#   --> wait for launch the dyn


import os
import sys
import yaml
import shutil
from pathlib import Path
import torch
from src.al_utils import check_dir_exists, check_file_exists, get_last_round
from src.exec_logger import log_script_start, log_script_end


# Load yaml config:
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

molname = cfg["source_data"]["molname"]
specfile = cfg["source_data"]["specfile"]


# Find the last round folder
round_idx = get_last_round(".")
ROUND_FOLDER = f"round_{round_idx}"


# Log script start
log_script_start(script_name=os.path.basename(__file__), round_folder=ROUND_FOLDER)

print(f"Latest round: {round_idx}")


# Verify essential folders
project_root = Path(__file__).parent
src_folder = project_root / "src" / "dyn"
check_dir_exists(src_folder, "source dynamics folder")

DYN_FOLDER = os.path.join(ROUND_FOLDER, "dyn")
os.makedirs(DYN_FOLDER, exist_ok=True)


# Copy base dyn files
print(f"Copying files to {DYN_FOLDER}...")
shutil.copytree(src_folder, DYN_FOLDER, dirs_exist_ok=True)


# Copying starting geometry (if not first round)
if round_idx != 0:
    prev_round = f"round_{round_idx-1}"
    mol2_src = os.path.join(prev_round, "sampled_points", f"{molname}.mol2")
    rst_src = os.path.join(prev_round, "sampled_points", f"{molname}.rst")
    check_file_exists(mol2_src, f"starting geometry {molname}.mol2")
    check_file_exists(rst_src, f"starting restart {molname}.rst")

    print("Copying start geom from existing pool...")
    shutil.copy2(mol2_src, os.path.join(DYN_FOLDER, f"{molname}.mol2"))
    shutil.copy2(rst_src, os.path.join(DYN_FOLDER, f"{molname}.rst"))


# Prepare model packaging
print("Packing params with species idx...")
model_dir = os.path.join(ROUND_FOLDER, "qbc_results", "params")
check_dir_exists(model_dir, "model parameters folder")

src_model = os.path.join(model_dir, "model0_params.pt")
pack_model = os.path.join(model_dir, "pack_AL.pt")

check_file_exists(src_model, "model0_params.pt")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

try:
    params = torch.load(src_model, map_location=device)
except Exception as e:
    sys.exit(f"[ERROR] Failed to load model parameters: {e}")

species_file = os.path.join(DYN_FOLDER, f"{specfile}.pt")
check_file_exists(species_file, "file")
species = torch.load(species_file).to(device)

package = {"params": params, "species": species}

torch.save(package, pack_model)
print(f"[OK] Local package saved: {pack_model}")


# Copy to ML server
server_model_dir = "/home/f.becuzzi/software/ML-server/ml_server/models/avail_models"
check_dir_exists(server_model_dir, "ML-server model directory")

server_model_path = os.path.join(server_model_dir, "pack_AL.pt")

try:
    torch.save(package, server_model_path)
except Exception as e:
    sys.exit(f"[ERROR] Failed to save model to ML-server: {e}")

print(f"[OK] Model saved to: {server_model_path}")


# Log script end
log_script_end(script_name=os.path.basename(__file__), round_folder=ROUND_FOLDER)
print("\n***********************************************\n")