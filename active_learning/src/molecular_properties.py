import numpy as np
import pytraj as pt


def compute_bla(coordinates, topology):


    def traj_bla(traj, single_bonds, double_bonds):
        sb_dist = pt.distance(traj, single_bonds)
        db_dist = pt.distance(traj, double_bonds)
        sb_mean = np.mean(sb_dist, axis=0)
        db_mean = np.mean(db_dist, axis=0)
        bla = sb_mean - db_mean
        return bla
    
    coordinates = np.asarray(coordinates, dtype=np.float64)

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


    # coords to traj
    traj = pt.Trajectory(xyz=coordinates, top=topology)
    bla = traj_bla(traj, s_bonds_lut, d_bonds_lut)

    return bla
