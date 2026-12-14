"""Coarse-grain YADE pile dumps with PySammos (fixed particles = boundary, Weinhart).

    python cg_run.py RUN:OUT:DIM:T0:TF[:avg] [RUN:OUT:DIM:T0:TF[:avg] ...]

RUN holds particles.NNNN.dump and contacts.NNNN.dump (written by pile.py); OUT gets the h5 file.
The grid is the vertical x-y plane z = 0 (the plane of the 2D runs, the axial section of the 3D pile),
Lucy kernel with w = 0.75 d43 (c = 1.5 d43). With 'avg' the fields are averaged over T0..TF.
"""
import os, sys
os.environ.setdefault("NUMBA_NUM_THREADS", "8")
import numpy as np
from pysammos.utils.config_loader import load_config
from pysammos.coarse_graining import CoarseGraining

CONFIG = """[paths]
particles_path = {run}/particles.
contacts_path = {run}/contacts.
output_path = {out}/
[timesteps]
t0 = {t0}
tf = {tf}
dt = 1
t_pad = 4
[smoothing_function]
type = Lucy
[flags]
partialignore = True
[key_mapping]
Global_ID = id
Particle_Position = [x, y, z]
Particle_Velocity = [vx, vy, vz]
Particle_Diameter = diameter
Particle_Density = v_pdens
Particle_Volume = v_pvol
Particle_Mass = mass
Particle_Radius = radius
Coordination_Number = c_Z
Particle_i_ID = id1
Particle_j_ID = id2
Force_ij = [fx, fy, fz]
Contact_ij = [cx, cy, cz]
Fixed_Particle = v_fixed
[DEM_software]
name = lammps
[grid_info]
grid_dimension = 2
grid_axes = xy
automatic_grid = False
x_min = {x0}
x_max = {x1}
y_min = {y0}
y_max = {y1}
z_transect = 0.0
[fields_to_export]
volume_fraction = True
velocity = True
kinetic_tensor = True
contact_tensor = True
total_stress_tensor = True
pressure = True
shear_rate_tensor = True
frictional_coefficient = True
sff_friction = {sff}
[output_options]
vkthdf_output = False
h5_output = True
time_average = {avg}
"""

for task in sys.argv[1:]:
    run, out, dim, t0, tf, *rest = task.split(":")
    dim, t0, tf = int(dim), int(t0), int(tf)
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(out):                                   # PySammos appends to an existing h5
        if f.endswith(".h5"):
            os.remove(os.path.join(out, f))
    P = np.vstack([np.loadtxt(f"{run}/particles.{t:04d}.dump", skiprows=9) for t in {t0, tf}])
    grains = P[P[:, 13] == 0]                                   # grid covers the grains at T0 and TF
    d = grains[:, 7].mean()
    x0, x1 = grains[:, 1].min() - d, grains[:, 1].max() + d
    y0, y1 = grains[:, 2].min() - d, grains[:, 2].max() + d
    cfg = os.path.join(out, "config.ini")
    with open(cfg, "w") as f:
        f.write(CONFIG.format(run=run, out=out, t0=t0, tf=tf, x0=x0, x1=x1, y0=y0, y1=y1,
                              sff=dim == 3, avg=bool(rest and rest[0] == "avg")))
    CG = CoarseGraining(**load_config(cfg))
    _, D, rho, m, gid = CG.data_sampling()
    CG.get_particle_size_statistics(D, m)
    CG.get_particle_phases(D, rho, gid, 1)
    CG.set_resolution(CG.d43)
    CG.generate_grid()
    print(f"{task}: c = {CG.c:.4g} m, nodes {CG.Nodes}, spacing {CG.Spacing}", flush=True)
    CG.fields_in_time()
