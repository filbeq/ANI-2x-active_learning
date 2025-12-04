
import os
import sys
import warnings
warnings.filterwarnings("ignore", message="cuaev not installed")
warnings.filterwarnings("ignore", message="Dependency not satisfied")

import numpy  as np

from .refine_utils import *
from tqdm         import tqdm

try: 
    import h5py
    import copy
    import torchani
    import torch
    import pandas as pd
    from sklearn.metrics import root_mean_squared_error
except ImportError as e:
    warnings.warn(f'{e}')


def RefineModel(
        model,
        initial_model,
        trainval_data,
        train_params, 
        seed,
        device, 
        output_prefix=''):

    """
    Finetune a single ANI2x model using training and validation datasets,
    with support for learning rate warmup, gradient clipping, force weighting,
    and early stopping. Saves the best model and training/validation metrics.

    Args:
        model (torch.nn.Module): The PyTorch model to be finetuned.
        initial_model (torch.nn.Module): Copy of the initial model (used for reference or constraints).
        trainval_data: Dataset containing training and validation geometries, energies, and forces.
        train_params (dict): Dictionary containing training hyperparameters, including:
            - 'batch_size': int, batch size for training
            - 'factor': float, scaling factor for learning rate scheduler
            - 'patience': int, patience for learning rate scheduler
            - 'min_lr': float, minimum learning rate
            - 'max_epochs': int, maximum number of epochs
            - 'patience_es': int, patience for early stopping
            - 'force_weight': float, weight for force loss in total loss
            - 'initial_lr': float, initial learning rate
            - 'target_lr': float, target learning rate for warmup
            - 'warmup_steps': int, number of warmup steps for learning rate
            - 'max_norm': float, maximum gradient norm for clipping
        seed (int): Random seed to ensure reproducibility of data shuffling.
        device (str): Device to run the training ('cpu' or 'cuda').
        output_prefix (str, optional): Prefix path for saving model checkpoints and metrics.

    Returns:
        None.
        - The best model (lowest validation loss) is saved as '{output_prefix}best_model.pt'.
        - Training metrics per epoch are saved as '{output_prefix}train_metrics.csv'.
        - Validation metrics per epoch are saved as '{output_prefix}val_metrics.csv'.

    Notes:
        - The function applies gradient clipping using 'max_norm'.
        - Learning rate warmup is applied for the first 'warmup_steps' epochs.
        - Early stopping is triggered if validation loss does not improve for
          'patience_es' consecutive epochs.
        - The optimizer learning rate is adjusted during warmup and via a scheduler
          afterwards based on validation metrics.
        - Forces are weighted in the loss function according to 'force_weight'.
    """
    
    # Initialise train_params:
    batch_size   = train_params['batch_size']
    factor       = train_params['factor']
    patience     = train_params['patience']
    min_lr       = train_params['min_lr']

    max_epochs   = train_params['max_epochs']
    patience_es  = train_params['patience_es']
    force_weight = train_params['force_weight']

    initial_lr   = train_params['initial_lr']
    target_lr    = train_params['target_lr']
    warmup_steps = train_params['warmup_steps']
    
    max_norm     = train_params['max_norm']

    #Load data
    train_loader, val_loader = load_dataset(
                        trainval_data,
                        batch_size,
                        model.species,
                        seed=seed
                        )
    optimizer = create_optimizer(model, lr=initial_lr)

    warmup_lrs, scheduler = create_scheduler_with_warmup(
                    optimizer, 
                    warmup_steps=warmup_steps,
                    initial_lr=initial_lr,
                    target_lr=target_lr,
                    factor=factor,
                    patience=patience,
                    min_lr=min_lr
                    )

    # Initialise training loop variables
    best_loss = float('inf')
    epochs_no_improve = 0
    train_metrics, val_metrics = [],[]
    for epoch in range(1, max_epochs+1):
        
        print(f'EPOCH {epoch}/{max_epochs}')

        current_lrs = [pg['lr'] for pg in optimizer.param_groups]
        
        # Training loop
        train_metric = train_one_epoch(
                            model, initial_model, 
                            train_loader, optimizer, 
                            device, max_norm, force_weight
                            )
        
        train_metrics.append(
                {"epoch": epoch, "lr": current_lrs[0], **train_metric}
                )
        
        # Validation loop
        val_metric = validate_one_epoch(
                        model, val_loader, 
                        device, force_weight
                        )
        
        val_metrics.append({"epoch": epoch, **val_metric})

        # Check warmup and scheduler
        if epoch <= len(warmup_lrs):
            lr = warmup_lrs[epoch-1]
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
        else:
            scheduler.step(val_metric['avg_mse'])


        # Earlystop check
        if val_metric['avg_mse'] < best_loss:
            best_loss = val_metric['avg_mse']
            epochs_no_improve = 0
            torch.save(model.state_dict(), f'{output_prefix}temp_model.pt')
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience_es:
                break
    
    os.replace(
            f'{output_prefix}temp_model.pt',
            f'{output_prefix}best_model.pt'
            )
    pd.DataFrame(train_metrics).to_csv(f'{output_prefix}train_metrics.csv')
    pd.DataFrame(val_metrics  ).to_csv(f'{output_prefix}val_metrics.csv'  )


#************************************************************************
#************************************************************************


def QbcFinetuning(trainval_data, train_params, seeds, device, round_folder):
    
    """
    Perform finetuning of an ensemble of ANI2x models for Query by Committee (QbC)
    using different random seeds, and save the resulting model parameters and metrics.

    Args:
        trainval_data: Training and validation dataset used for finetuning the models.
        train_params: Dictionary or object containing hyperparameters and settings
                      for the finetuning process.
        seeds (list of int): List of random seeds to initialize each model in the ensemble,
                             ensuring diversity among models.
        device (str): Device to run the computations ('cpu' or 'cuda').

    Returns:
        None. 
        - Finetuned model parameters are saved in 'qbc_results/params/' as 
          'params_model{i}.pt'.
        - Training metrics are saved in 'qbc_results/metrics/' with filenames
          'model{i}_*'.

    Notes:
        - The function creates the ensemble only once to save memory and computation.
        - For each seed, a separate model in the ensemble is finetuned using RefineModel().
        - After finetuning, the best model (best_model.pt) is moved to the parameters folder
          and renamed according to the ensemble index.
        - Warnings are printed if the expected best_model.pt file is not found.
        - This function is intended for QbC workflows where model diversity is generated
          via different random seeds.
    """
    
    os.makedirs(os.path.join(round_folder,'qbc_results/params'),  exist_ok=True)
    os.makedirs(os.path.join(round_folder,'qbc_results/metrics'), exist_ok=True)
    

    # No train file --> no finetuning
    if trainval_data is None:
        print('[WARNING]: No initial training data given. Saving stock ANI2x params')


    # Create ensemble only one time
    ensemble = torchani.models.ANI2x().to(device)

    for i, seed in enumerate(seeds):
        print(f'Training model {i} with seed {seed}')
        
        # Choose model from ensemble
        model = ensemble[i].to(device)#.to(torch.double).to(device)
        initial_model = copy.deepcopy(model).to(device)

        prefix_metrics = os.path.join(round_folder,f'qbc_results/metrics/model{i}_')
        prefix_params  = os.path.join(round_folder,f'qbc_results/params/model{i}_')
        

        # Saving stock model params
        if trainval_data is None:
            torch.save(model.state_dict(), f'{prefix_params}params.pt')

        # Finetuning
      # RefineModel(model, initial_model, trainval_data, train_params, 
      #              seed, device, output_prefix=''):
        RefineModel(model, initial_model, trainval_data, train_params, 
                    seed, device, output_prefix=prefix_metrics)
        
        best_model_file=f'{prefix_metrics}best_model.pt'
        if os.path.exists(best_model_file):
            os.replace(
                    best_model_file,
                    f'{prefix_params}params.pt'
                    )
        else:
            print(f"Warning!: {best_model_file} not found!")


#************************************************************************
#************************************************************************


def EvaluateWithEnsemble(
        np_coordinates, 
        np_atomic_numbers, 
        model_params_path, 
        device,
        return_individual=False,
        required_models = None,
        batched=False,
        batch_size=32
):
    """
    Evaluate molecular geometries using an ensemble of fine-tuned ANI2x models
    and compute the mean and standard deviation of predicted energies and forces
    (Query by Committee).

    Parameters
    ----------
    np_coordinates : np.ndarray
        Array of shape (N, n_atoms, 3) containing the Cartesian coordinates
        of the N molecular geometries in Angstrom.
    np_atomic_numbers : np.ndarray
        Array of shape (n_atoms,) containing the atomic numbers of the molecule.
        Supported elements: H (1), C (6), N (7), O (8).
    model_params_path : str
        Path to the folder containing the fine-tuned ensemble model parameters,
        named as `model{i}_params.pt` for i in [0, ..., n_models-1].
    device : str
        Device on which to run the computations, either `'cpu'` or `'cuda'`.
    return_individual : bool, optional
        If True, return also the individual model predictions (default: False).
    required_models : list of int, optional
        List of model indices to use from the ensemble. If None, all models
        are used (default: None).
    batched : bool, optional
        If True, process the input data in batches to reduce memory usage
        (default: False).
    batch_size : int, optional
        Batch size to use if `batched` is True (default: 32).

    Returns
    -------
    mean_energy : np.ndarray
        Array of shape (N,) containing the mean predicted energies (in Hartree)
        across the ensemble.
    std_energy : np.ndarray
        Array of shape (N,) containing the standard deviation of the predicted
        energies across the ensemble.
    mean_forces : np.ndarray
        Array of shape (N, n_atoms, 3) containing the mean predicted forces
        (in Hartree/Å) across the ensemble.
    std_forces : np.ndarray
        Array of shape (N, n_atoms, 3) containing the standard deviation of the
        predicted forces across the ensemble.
    individual_energies : np.ndarray, optional
        (Returned only if `return_individual=True`)
        Array of shape (n_models, N) with each model’s predicted energies.
    individual_forces : np.ndarray, optional
        (Returned only if `return_individual=True`)
        Array of shape (n_models, N, n_atoms, 3) with each model’s predicted forces.
    """

    Z_to_idx = {1: 0, 6: 1, 7: 2, 8: 3}
    
    if required_models == None:
        model_idxs = list(range(8))
    else:
        model_idxs = required_models
    
    N = np_coordinates.shape[0]

    species = torch.tensor(
        np_atomic_numbers,
        dtype=torch.int32
    )
    
    species_indices = torch.tensor(
        [Z_to_idx[int(z)] for z in species],
        dtype=torch.long
    )
    species_indices = species_indices.unsqueeze(0).repeat(1, 1)


    all_energies, all_forces = [], []
    base_model = torchani.models.ANI2x().to(device)
    for i in model_idxs: #tqdm(model_idxs, desc="Evaluating ensamble"):
        model = base_model[i]#.to(torch.double)
        state_dict = torch.load(
            f'{model_params_path}/model{i}_params.pt',
            map_location=device
        )
        model.load_state_dict(state_dict)
        model.eval()

        energies_model=[]
        forces_model=[]
        if batched:
            for start in tqdm(range(0, N, batch_size)):
                
                end = min(start + batch_size, N)

                # print(f'Processing batch: {start} to {end} / {N}')

                coords_batch = torch.tensor(
                    np_coordinates[start:end], 
                    requires_grad=True, 
                    device=device
                )

                species_batch = species_indices.repeat(end-start, 1).to(device)

                energy = model((species_batch, coords_batch)).energies
                forces = -torch.autograd.grad(
                    energy.sum(),
                    coords_batch,
                    create_graph=False)[0]

                energies_model.append(energy.to(dtype=torch.float32))
                forces_model  .append(forces)

            energy = torch.cat(energies_model, dim=0)
            forces = torch.cat(forces_model, dim=0)
        
        else:
            
            coords = torch.tensor(
                np_coordinates,
                #dtype=torch.float64, 
                requires_grad=True, 
                device=device
            )

            species_batch = species_indices.repeat(N, 1).to(device)

            energy = model((species_batch, coords)).energies
            forces = -torch.autograd.grad(
                energy.sum(),
                coords,
                create_graph=False)[0]

            energy = energy.to(dtype=torch.float32)
        
        all_energies .append(energy)
        all_forces   .append(forces)

    energies_stack = torch.stack(all_energies)
    forces_stack   = torch.stack(all_forces)

    mean_energy  = energies_stack.mean(dim=0).cpu().detach().numpy()
    mean_forces  = forces_stack  .mean(dim=0).cpu().detach().numpy()
    
    if energies_stack.size(0) == 1:
        std_energy = np.zeros_like(mean_energy)
        std_forces = np.zeros_like(mean_forces)
    else:
        std_energy   = energies_stack.std(dim=0).cpu().detach().numpy()
        std_forces   = forces_stack  .std(dim=0).cpu().detach().numpy()


    if return_individual:
        individual_energies = energies_stack.cpu().detach().numpy()
        individual_forces   = forces_stack.cpu().detach().numpy()
        return mean_energy, std_energy, mean_forces, std_forces, individual_energies, individual_forces
    else:
        return mean_energy, std_energy, mean_forces, std_forces
    

#************************************************************************
#************************************************************************


def QbcSelector(
        train_candidates_coords,
        atnums,
        model_params_path,
        device,
        n_train=500
        ):
    
    """
    Select the most uncertain geometries from a pool of candidate structures
    using a Query-by-Committee (QBC) ensemble.

    Each candidate geometry is evaluated by an ensemble of fine-tuned ANI2x
    models. The standard deviation of the predicted energies across thuuure. The geometries with the highest
    uncertainties are selected as new training candidates.

    Parameters
    ----------
    train_candidates_coords : np.ndarray
        Cartesian coordinates of the candidate geometries, with shape (N, n_atoms, 3).
    atnums : np.ndarray
        Atomic numbers of the system, with shape (n_atoms,).
    model_params_path : str
        Path to the directory containing the ensemble model parameters.
    device : str
        Computational device to use ('cpu' or 'cuda').
    n_train : int, optional
        Number of geometries with the highest energy uncertainty to select.
        Default is 500.

    Returns
    -------
    selected_coords : np.ndarray
        Cartesian coordinates of the geometries selected for fine-tuning,
        with shape (n_train, n_atoms, 3).
    """

    # EvaluateWithEnsemble(np_coordinates, np_atomic_numbers, model_params_path, device):
    # returns: mean_energy, std_energy, mean_forces, std_forces
    mean_energy, std_energy, mean_forces, std_forces = EvaluateWithEnsemble(
            np_coordinates=train_candidates_coords,
            np_atomic_numbers=atnums,
            model_params_path=model_params_path,
            device=device,
            batched=True
            )
    
    # Get geometries with largest uncertainities 
    largest_idx = np.argsort(std_energy)[-n_train:]
    selected_coords = train_candidates_coords[largest_idx]

    return selected_coords



def ComputeMetrics(
        target_energy,
        target_forces,
        pred_energy,
        pred_forces
        ):

    rmse_energy = root_mean_squared_error(
            target_energy,
            pred_energy
            )
    
    rmse_forces = root_mean_squared_error(
            target_forces.flatten(),
            pred_forces.flatten()
            )
    
    return rmse_energy, rmse_forces



def check_file_exists(path, description):
    if not os.path.isfile(path):
        sys.exit(f"[ERROR] Missing {description}: {path}")
    print(f"[OK] Found {description}: {path}")
    


def check_dir_exists(path, description):
    if not os.path.isdir(path):
        sys.exit(f"[ERROR] Missing {description}: {path}")
    print(f"[OK] Found directory: {path}")


def get_last_round(path="."):
    rounds=[]
    for d in os.listdir(path):
        if os.path.isdir(os.path.join(path,d)) and d.startswith("round_"):
            suffix=d[len("round_"):]
            if suffix.isdigit():
                rounds.append(int(suffix))
    return max(rounds) if rounds else -1


def write_com(filename, coords, symbols, route_lines):
    with open(filename, "w") as f:
        # write route section
        f.writelines(route_lines)
        # Write coordinates
        for sym, xyz in zip(symbols, coords):
            f.write(f"{sym}   {xyz[0]:.6f}   {xyz[1]:.6f}   {xyz[2]:.6f}\n")
        f.write("\n")
        mel_path = os.path.abspath(filename).replace(".com", ".mel")
        f.write(f"{mel_path}\n")
        f.write("\n")


def extract_energy(logfile_path):
    """Extract SCF energies (in kcal/mol) from Gaussian .log files"""

    energies = []
    log_files = sorted([f for f in os.listdir(logfile_path) if f.endswith(".log")])
    for filename in tqdm(log_files, desc="Energy"):
        full_path = os.path.join(logfile_path, filename)
        with open(full_path, "r") as f:
            for line in f:
                if "SCF Done:  E(RwB97X) =" in line:
                    parts = line.split()
                    idx = parts.index("=") + 1
                    energy = float(parts[idx]) * h2kcalmol
                    energies.append(energy)

    energies = np.asarray(energies)

    return energies


def merge_h5(coords, energies, forces, stock_dataset, out_path):
    """Merge new data (in kcal/mol) into existing .h5 dataset (in Hartree)"""

    check_file_exists(stock_dataset, "stock dataset")

    with h5py.File(stock_dataset, "r") as f_in:
        group_name = list(f_in.keys())[0]
        mol_in = f_in[group_name]

        atomic_numbers = mol_in["atomic_numbers"][:]
        species = mol_in["species"][:]
        coords_old = mol_in["coordinates"][:]
        energies_old = mol_in["energies"][:]
        forces_old = mol_in["forces"][:]

    coords_all = np.concatenate([coords_old, coords], axis=0).astype(np.float32)
    energies_all = np.concatenate(
        [energies_old, energies / h2kcalmol], axis=0
    ).astype(np.float32)
    forces_all = np.concatenate(
        [forces_old, forces / h2kcalmol], axis=0
    ).astype(np.float32)

    with h5py.File(out_path, "w") as f_out:
        mol_out = f_out.create_group(group_name)
        mol_out.create_dataset("coordinates", data=coords_all)
        mol_out.create_dataset("energies", data=energies_all)
        mol_out.create_dataset("forces", data=forces_all)
        mol_out.create_dataset("atomic_numbers", data=atomic_numbers)
        mol_out.create_dataset("species", data=species)

    print(f"H5 file saved in: {out_path} (coordinates shape: {coords_all.shape})")


def create_h5(coords, energies, forces, atnums, species, group_name, out_path):
    """Create a new h5 dataset (energies in kcal/mol → Hartree)."""

    coords = coords.astype(np.float32)
    energies = (energies / h2kcalmol).astype(np.float32)
    forces = (forces / h2kcalmol).astype(np.float32)

    with h5py.File(out_path, "w") as f_out:
        mol_out = f_out.create_group(group_name)
        mol_out.create_dataset("coordinates", data=coords)
        mol_out.create_dataset("energies", data=energies)
        mol_out.create_dataset("forces", data=forces)
        mol_out.create_dataset("atomic_numbers", data=atnums)
        mol_out.create_dataset("species", data=species)

    print(f"H5 file saved in: {out_path} (coordinates shape: {coords.shape})")


def build_labels(dim_stock, dim_rnd, n_rnd):
    labels=[]
    labels.extend([0] * dim_stock)
    for r in range(n_rnd):
        labels.extend([r+1]*dim_rnd)
    labels = np.asarray(labels)
    return labels