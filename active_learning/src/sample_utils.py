import jax
import jax.numpy as jnp
import pytraj    as pt

import moldex
from moldex.descriptors import coulomb_matrix
from moldex.sample_selection import FPS

from collections import namedtuple, defaultdict
from tqdm import tqdm

import numpy as np
import os

def encode_coulomb_matrix(coords, atnums):
    coul_mat = []
    for i, geo in enumerate(tqdm(coords)):
        cm = coulomb_matrix(geo, atnums)
        cmt = cm.copy()
        cmt = cmt[jnp.triu_indices_from(cmt, k=1)]
        coul_mat.append(cmt)
    return jnp.array(coul_mat)

def perform_FPS(X, n_centers=200):

    n, m = X.shape
    fps = FPS(n_centers=n_centers)
    sampled_frames, sample = fps.sample(X, seed=16)
    pool = X[jnp.array([item for item in jnp.arange(n) 
            if item not in sampled_frames])]

    return pool, sample, sampled_frames


def GetNewTrainTest(traj_file, top_file, 
                    n_train=2000, n_test=500):
    """
    Extract training, test, and pool sets from a molecular dynamics trajectory
    using Farthest Point Sampling (FPS) on Coulomb matrix descriptors.

    Args:
        traj_file (str): Path to the trajectory file (e.g., .nc or .dcd).
        top_file (str): Path to the corresponding topology file (e.g., .parm7 or .prmtop).
        n_train (int, optional): Number of geometries to select for the training set. Default is 2000.
        n_test (int, optional): Number of geometries to select for the test set. Default is 500.

    Returns:
        train_idx (jnp.ndarray): Indices of selected training frames in the original trajectory.
        train_coords (np.ndarray): Cartesian coordinates of the training set (shape: [n_train, n_atoms, 3]).
        test_idx (jnp.ndarray): Indices of selected test frames in the original trajectory.
        test_coords (np.ndarray): Cartesian coordinates of the test set (shape: [n_test, n_atoms, 3]).
        pool_idx (jnp.ndarray): Indices of the remaining frames (not in train or test).
        pool_coords (np.ndarray): Cartesian coordinates of the pool set.

    Notes:
        - Coulomb matrix descriptors are used as input to FPS to ensure diversity.
        - FPS is performed in two stages: first for training, then for testing.
        - Coordinates are returned as NumPy arrays; indices are returned as JAX arrays.
    """

    # Load trajectory and topology
    print('[SAMPLING] Load trajectory and topology')
    traj = pt.load(traj_file, top=top_file)
    top = traj.top
    n_frames = traj.n_frames
    mask = ':LUT&!@H='

    # Extract coordinates and atomic numbers and encode
    print('[SAMPLING] Extract coordinates and atomic numbers and encode')
    coords      = traj[mask].xyz.copy()
    coords_full = traj.xyz.copy()
    atnums      = jnp.array([a.atomic_number for a in top[mask]])
    atnums_full = jnp.array([a.atomic_number for a in top])
    coul_mat    = encode_coulomb_matrix(coords, atnums)

    # First FPS: training set
    print('[SAMPLING] First FPS: training set')
    pool_after_train, train_vectors, train_idx = perform_FPS(
        coul_mat, 
        n_centers=n_train
        )

    #Get global pool idx (frames not selected in the first fps)
    print('[SAMPLING] Get global pool idx (frames not selected in the first fps)')
    pool_global_idx = jnp.array([i for i in range(n_frames) 
            if i not in train_idx])

    # Second FPS: test set (from pool)
    print('[SAMPLING] Second FPS: test set (from pool)')
    pool_after_test, test_vectors, test_rel_idx = perform_FPS(
            pool_after_train,
            n_centers=n_test
            )

    # Map realtive test idx to global idx
    print('[SAMPLING] Map relative test idx to global idx')
    test_idx = pool_global_idx[test_rel_idx]

    # Get new global idx from residual pool (not train, not test)
    print('[SAMPLING] Get new global idx from residual pool (not train, not test)')
    pool_idx = jnp.array([i for i in range(n_frames)
            if i not in train_idx and i not in test_idx])

    # Extract cartesian coordinates
    print('[SAMPLING] Extract cartesian coordinates')
    train_coords = coords_full[np.array(train_idx)]
    test_coords  = coords_full[np.array(test_idx)]
    pool_coords  = coords_full[np.array(pool_idx)]
    
    return (
        atnums_full,
        train_idx, 
        train_coords, 
        test_idx,
        test_coords,
        pool_idx,
        pool_coords
    )
