#!/home/f.becuzzi/software/miniconda3/envs/jax-env/bin/python3

# 4. get_new_points.py -------
# --> create folder "sampled_points"
# --> [JAX-ENV]  perform the fps and extract train candidates and temp test set


import os
import sys
import yaml
import numpy as np
import pytraj as pt
from src.sample_utils import GetNewTrainTest
from src.al_utils import check_dir_exists, check_file_exists, get_last_round
from src.exec_logger import log_script_start, log_script_end


# Load yaml config:
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

N_train_candidates = cfg["sample_points"]["N_train_candidates"]
N_test = cfg["sample_points"]["N_test"]
molname = cfg["source_data"]["molname"]
topfile = cfg["source_data"]["topfile"]


# Find the last round folder
round_idx = get_last_round(".")
ROUND_FOLDER = f"round_{round_idx}"


# Log script start
log_script_start(script_name=os.path.basename(__file__), round_folder=ROUND_FOLDER)

print(f"Latest round: {round_idx}")


# Check fro traj and top files
dyn_path = os.path.join(ROUND_FOLDER, "dyn")
check_dir_exists(dyn_path, "dynamics folder")

traj_file = os.path.join(dyn_path, "prod.nc")
top_file = os.path.join(dyn_path, f"{topfile}.parm7")

check_file_exists(traj_file, "Amber trajectory (prod.nc)")
check_file_exists(top_file, f"Amber topology ({topfile}.parm7)")
print(f"[OK] Found trajectory and topology in {dyn_path}")


# Removing useless file from dyn_path
print(f"\nRemoving useless files from dyn_path ...")
removable_files = [
    "logbook",
    "mdinfo",
    "old.inpfile.xyz",
    "old.orc_job.dat",
    "old.orc_job.inp",
    "orc_job.engrad",
    "pbs_nodefile",
]
for rmb_file in removable_files:
    file_path = os.path.join(dyn_path, rmb_file)

    try:
        if os.path.isfile(file_path):
            os.remove(file_path)
            print(f"[DELETED] {file_path}")
        else:
            print(f"File {file_path} do not exists.")
    except Exception as e:
        print(f"[ERROR] Unable to remove {file_path}: {e}")


# Prepare output folder
new_points_dir = os.path.join(ROUND_FOLDER, "sampled_points")
if os.path.exists(new_points_dir):
    print(
        f"[WARNING] Folder {new_points_dir} already exists — files may be overwritten."
    )
else:
    os.makedirs(new_points_dir)
print(f"Output folder ready: {new_points_dir}")


# Run FPS to get new training candidates and test set
print("Running FPS sampling to get new points...")
try:
    atnums, train_idx, train_coords, test_idx, test_coords, pool_idx, pool_coords = (
        GetNewTrainTest(
            traj_file=traj_file,
            top_file=top_file,
            n_train=N_train_candidates,
            n_test=N_test,
        )
    )
except Exception as e:
    sys.exit(f"[ERROR] Sampling failed during GetNewTrainTest(): {e}")


# Sanity check
if pool_coords is None or len(pool_coords) == 0:
    sys.exit(
        "[ERROR] Empty pool returned from GetNewTrainTest(). Cannot select new geometry."
    )


# Create new starting point for next dynamics
print("Extracting new starting geometry from pool...")
top = pt.load_topology(top_file)
coords_new_geom = pool_coords[0]
traj = pt.Trajectory(xyz=np.array([coords_new_geom]), top=top)

geom_filename = f"{new_points_dir}/{molname}"
pt.write_traj(f"{geom_filename}.mol2", traj, overwrite=True)
pt.write_traj(f"{geom_filename}.rst", traj, overwrite=True)


# Clean up .rst.1 file if generated
rst_tmp = f"{geom_filename}.rst.1"
if os.path.exists(rst_tmp):
    try:
        with open(rst_tmp, "r") as f:
            lines = f.readlines()
        if lines:
            lines = lines[:-1]
        with open(f"{geom_filename}.rst", "w") as f:
            f.writelines(lines)
        os.remove(rst_tmp)
    except Exception as e:
        print(f"[WARNING] Could not clean temporary .rst.1 file: {e}")


# Save everything
np.save(f"{new_points_dir}/atnums.npy", atnums)
np.save(f"{new_points_dir}/train_candidates_coords.npy", train_coords)
np.save(f"{new_points_dir}/train_candidates_idx.npy", train_idx)
np.save(f"{new_points_dir}/test_temp_coords.npy", test_coords)
np.save(f"{new_points_dir}/test_temp_idx.npy", test_idx)
np.save(f"{new_points_dir}/pool_coords.npy", pool_coords)
np.save(f"{new_points_dir}/pool_idx.npy", pool_idx)
print(f"All saved in {new_points_dir}")


# Log script end
log_script_end(script_name=os.path.basename(__file__), round_folder=ROUND_FOLDER)
print("\n***********************************************\n")