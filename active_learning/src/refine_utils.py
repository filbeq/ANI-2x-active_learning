import warnings

try:
    import h5py
    import torch
    from   torch.optim              import AdamW
    from   torch.optim.lr_scheduler import ReduceLROnPlateau
    import torch.nn.utils as nn_utils

    import torchani
    from   torchani import data

    import pandas as pd
    mse = torch.nn.MSELoss()
    
except ImportError as e:
    warnings.warn(f"{e}")

import random
import numpy as np

from tqdm import tqdm

import os

h2kcalmol = 627.509469433585
bohr2ang  = 1.0/1.8897261328727875

def get_grad_norms(model):
    """
    Returns dictionaries containing the norms of weights, biases, and gradients
    for each layer of the C, H, N, and O networks.
    Parameter names are explicit, e.g., 'C_L1_w', 'C_L1_b', 'C_L1_g', 'C_L1_gb', etc.
    """
    species_of_interest = ['C', 'H', 'N', 'O']
    grad_norms = {}

    for atom in model.species:
        if atom not in species_of_interest:
            continue

        network = model.neural_networks[atom]
        # Linear layers in ANI-2x: 0, 2, 4, 6 (1,3,5 CeLU)
        for layer_idx in range(0, len(network), 2):
            layer_num = layer_idx // 2 + 1  # 0,2,4,6 → 1,2,3,4
            layer_name = f"{atom}_L{layer_num}"

            # --- Weights ---
            #w = network[layer_idx].weight
            #weight_norms[f"{layer_name}_w"] = w.norm().item()

            # --- Biases ---
            #b = network[layer_idx].bias
            #weight_norms[f"{layer_name}_b"] = b.norm().item() if b is not None else 0.0

            # --- Weight gradients ---
            g = network[layer_idx].weight.grad
            grad_norms[f"{layer_name}_g"] = g.norm().item() if g is not None else 0.0

            # --- Bias gradients ---
            gb = network[layer_idx].bias.grad if network[layer_idx].bias is not None else None
            grad_norms[f"{layer_name}_gb"] = gb.norm().item() if gb is not None else 0.0

    return grad_norms


def get_weight_deltas(model, initial_model):
    
    """
    Returns a dictionary containing ||P - P0|| and ||b - b0|| for each layer
    of the C, H, N, and O networks.
    Parameter names are explicit, e.g., 'C_L1_dw', 'C_L1_db', etc.

    Args:
        model: current model
        model_initial: copy of the model before training (same architecture)
    """
        
    species_of_interest = ['C','H','N','O']
    delta_norms = {}
    
    for atom in model.species:
        if atom not in species_of_interest:
            continue

        network  = model.neural_networks[atom]
        network0 = initial_model.neural_networks[atom]

        for layer_idx in range(0, len(network), 2):
            layer_num  = layer_idx // 2 + 1
            layer_name = f'{atom}_L{layer_num}'

            w = network[layer_idx].weight
            w0 = network0[layer_idx].weight
            delta_norms[f'{layer_name}_dw'] = (w - w0).norm().item()

             
            b = network[layer_idx].bias
            b0 = network0[layer_idx].bias
            if b is not None and b0 is not None:
                delta_norms[f'{layer_name}_db'] = (b - b0).norm().item()
            else:
                delta_norms[f'{layer_name}_db'] = 0.0
    
    return delta_norms
    

def load_dataset(dataset_file, batch_size, species_order, seed):

    # Set the seed for riproducibility
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Load the full train-val dataset
    full_dataset = data.load(
        dataset_file,
        additional_properties=('forces',)
    ).species_to_indices(species_order)

    # Materialize all in memory
    all_samples = list(full_dataset)

    # Create premutations
    N = len(all_samples)
    perm = torch.randperm(N)
    split_idx = int(0.8 * N)

    # Extract train and val samples
    train_samples = [all_samples[i] for i in perm[:split_idx]]
    val_samples   = [all_samples[i] for i in perm[split_idx:]]

    # Tansformable Iterable by hand
    training = data.TransformableIterable(train_samples)
    validation = data.TransformableIterable(val_samples)
    
    train_loader = training.collate(batch_size).cache()
    val_loader   = validation.collate(batch_size).cache()
   
    return train_loader, val_loader


def create_optimizer(model, lr=1e-6):
    """
    Creates an AdamW optimizer for an ANI2x model with:
     -> The first layer frozen
     -> Layer-wise weight decay applied to layers 2 and 3
     -> Biases excluded from weight decay
    """
    
    param_groups = []

    for atom in model.species:
        network = model.neural_networks[atom]

        # Freeze primo layer
        network[0].weight.requires_grad = False
        network[0].bias.requires_grad = False

        # Layer 1 (indice 2)
        param_groups.append({'params': network[2].weight, 'weight_decay': 5e-4})
        param_groups.append({'params': network[2].bias,   'weight_decay': 0.0} )

        # Layer 2 (indice 4)
        param_groups.append({'params': network[4].weight, 'weight_decay': 1e-5})
        param_groups.append({'params': network[4].bias,   'weight_decay': 0.0} )

        # Layer 3 / output (indice 6)
        param_groups.append({'params': network[6].weight, 'weight_decay': 0.0} )
        param_groups.append({'params': network[6].bias,   'weight_decay': 0.0} )

    optimizer = AdamW(param_groups, lr=lr)
    return optimizer


def create_scheduler_with_warmup(
    optimizer,
    warmup_steps,
    initial_lr,
    target_lr,
    factor=0.5,
    patience=15,
    min_lr=1e-7
):
    
    if warmup_steps > 0:
        # Linear interpolation from initial_lr to target_lr in warmup_steps
        warmup_lrs = [
            initial_lr + (target_lr - initial_lr) * step / (warmup_steps)
            for step in range(1, warmup_steps+1)
        ]
        # Set initial lr
        for pg in optimizer.param_groups:
            pg["lr"] = initial_lr
            
    else:
        # If warmup = 0 start from target_lr
        warmup_lrs = []
        for pg in optimizer.param_groups:
            pg["lr"] = target_lr

    # Scheduler after initial warmup
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=factor,
        patience=patience,
        min_lr=min_lr
    )

    return warmup_lrs, scheduler


def load_epoch_data(current_batch, device):

    species             = current_batch['species'].to(device)
    current_coordinates = current_batch['coordinates'].to(device)
    current_energies    = current_batch['energies'].to(device)       
    current_forces      = current_batch['forces'].to(device)

    return species, current_coordinates, current_energies, current_forces




def predict_and_loss_energy(model, coordinates, energies, species):
    
    output = model((species, coordinates))
    predicted_energies = output.energies.to(dtype=torch.float32)
    energy_loss = mse(predicted_energies, energies)

    return predicted_energies, energy_loss


def loss_forces(coordinates, predicted_energies, forces, create_graph=False, retain_graph=False):

    predicted_forces = -torch.autograd.grad(
        predicted_energies.sum(), 
        coordinates, 
        create_graph=create_graph,
        retain_graph=retain_graph)[0]
    
    #print('predicted_forces: ', predicted_forces.dtype)

    force_loss = mse(predicted_forces, forces)

    return force_loss


def calc_avg_loss(energy_loss, force_loss, l):

    loss = energy_loss + l*force_loss
    #loss = loss.float()
    
    return loss


def print_train_info(max_norm, warmup_steps, max_epochs, patience_es):
    if max_norm != 0:
        print(f'Gradient clipping activated with max_norm = {max_norm}')
    if warmup_steps != 0:
        print(f'Warm-up learing rate with {warmup_steps} steps')
    if patience_es != max_epochs:
        print(f'Earlystop with patience = {patience_es}')

    
def print_training_params(save_dir, **kwargs):
    line = '=' * 55

    log_path = os.path.join(save_dir, 'hyper.log')

    with open(log_path, 'w') as f:
        # header
        print(line)
        print(line, file=f)
        print('TRAINING CONFIGURATION SUMMARY')
        print('TRAINING CONFIGURATION SUMMARY', file=f)
        print(line)
        print(line, file=f)

        for key, value in kwargs.items():
            print(f'{key:<15}: {value}')
            print(f'{key:<15}: {value}', file=f)

        print(line)
        print(line, file=f)

      


def print_final_init_rapport(database_file):

    database = pd.read_csv(database_file)

    initial_energy_RMSE = np.sqrt(database['energy_mse'].iloc[0] )*h2kcalmol
    final_energy_RMSE   = np.sqrt(database['energy_mse'].iloc[-1])*h2kcalmol
    initial_force_RMSE  = np.sqrt(database['force_mse'] .iloc[0] )*h2kcalmol
    final_force_RMSE    = np.sqrt(database['force_mse'] .iloc[-1])*h2kcalmol
    
    rapport_energy = final_energy_RMSE / initial_energy_RMSE
    rapport_force  = final_force_RMSE  / initial_force_RMSE

    summary = pd.DataFrame({
        "energy_rmse": [initial_energy_RMSE, final_energy_RMSE, rapport_energy],
        "force_rmse":  [initial_force_RMSE,  final_force_RMSE,  rapport_force]
    }, index=["initial", "final", "rapport"])
    
    print(summary.round(6))


def train_one_epoch(
        model, 
        initial_model, 
        loader, 
        optimizer, 
        device, 
        max_norm, 
        force_weight,
        debug=False
        ):
    
    # model to training mode
    model.train()

    # initialize variables
    total_energy_loss = 0.0
    total_force_loss  = 0.0
    total_loss        = 0.0
    avg_total_norm    = 0.0
    n_batches         = 0

    accumulated_g_norms = {}

    # batches loop
    for i, batch in enumerate(tqdm(loader, desc='Training'), 1):

        # reset gradient
        optimizer.zero_grad()

        # load epoch data
        species, coordinates, energies, forces = load_epoch_data(batch,device)

        coordinates.requires_grad_(True)

        #print(species.dtype, coordinates.dtype, energies.dtype, forces.dtype)
        
        # losses time!
        pred_energies, energy_loss = predict_and_loss_energy(model, coordinates, energies, species)
        force_loss = loss_forces(coordinates, pred_energies, forces, create_graph=True, retain_graph=True)
        loss = calc_avg_loss(energy_loss, force_loss, l=force_weight)

        if debug:
            print('batch ----', i)
            print('coordinates: ', coordinates.shape)
            print('energies: ', energies.shape)
            print('species: ', species.shape)
            print('pred_energies: ', pred_energies.shape)
            print('energy_loss: ', energy_loss.shape)
            print('force_loss: ', force_loss.shape)
            print('loss: ', loss.shape)
        
        # calc the loss gradient
        loss.backward()

        # check clipping
        total_norm = nn_utils.clip_grad_norm_(model.parameters(), max_norm)
        avg_total_norm += total_norm
        if max_norm != 0.0 and total_norm > max_norm:
            print(f'Gradient clipping applied (batch {i}): Norm before clipping: {total_norm:.4f}')
        
        # perform backpropagation
        optimizer.step()

        # build average metrics
        total_energy_loss += energy_loss.item()
        total_force_loss  += force_loss .item()
        total_loss        += loss       .item()
        n_batches         += 1

        # store gradients norm
        g_norms = get_grad_norms(model)
        for k, v in g_norms.items():
            accumulated_g_norms[k] = accumulated_g_norms.get(k, 0.0) + v
    
    # get delta parameters
    delta_norms = get_weight_deltas(model, initial_model)


    # average gradients norm
    avg_g_norms = {k: v / n_batches for k, v in accumulated_g_norms.items()}        


    # calc metrics
    avg_energy_loss = total_energy_loss / n_batches
    avg_force_loss  = total_force_loss  / n_batches
    avg_loss        = total_loss        / n_batches
    avg_total_norm  = avg_total_norm    / n_batches
    

    # build metrics dictionary
    metrics = {
        "energy_mse": avg_energy_loss,
        "force_mse": avg_force_loss,
        "avg_mse": avg_loss,
        "avg_total_norm": float(avg_total_norm),
        **delta_norms,
        **avg_g_norms,
    }

    return metrics


def validate_one_epoch(model, loader, device, force_weight):
    
    # model to evaluation mode
    model.eval()

    # initialize variables
    total_energy_loss = 0.0
    total_force_loss  = 0.0
    total_loss        = 0.0
    n_batches         = 0

    # batches loop
    for batch in loader:

        # load epoch data
        species, coordinates, energies, forces = load_epoch_data(batch,device)
        coordinates.requires_grad_(True)
        
        # losses time!
        pred_energies, energy_loss = predict_and_loss_energy(model, coordinates, energies, species)
        force_loss = loss_forces(coordinates, pred_energies, forces, create_graph=False, retain_graph=False)
        loss = calc_avg_loss(energy_loss, force_loss, l=force_weight)
        
        # build average metrics
        total_energy_loss += energy_loss.item()
        total_force_loss  += force_loss .item()
        total_loss        += loss       .item()
        n_batches         += 1

    # calc metrics
    avg_energy_loss = total_energy_loss / n_batches
    avg_force_loss  = total_force_loss  / n_batches
    avg_loss        = total_loss        / n_batches
    
    # build metrics dictionary
    metrics = {
        "energy_mse": avg_energy_loss,
        "force_mse": avg_force_loss,
        "avg_mse": avg_loss,
    }

    return metrics
