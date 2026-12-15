# YADE piles fed from below, coarse-grained with PySammos

E. C. P. Breard

Granular piles simulated with [YADE](https://yade-dem.org) in 2D and 3D, with and without cohesion: poured on a
rough base, left to come to rest, then pushed from below through a central conduit. The DEM output is
coarse-grained with [PySammos](https://github.com/Claudia-Elijas/pysammos) (Elijas-Parra et al., 2026) into
continuum fields at the grain scale: volume fraction, velocity, the stress tensor (contact and kinetic parts) and
the friction μ = τ/p with all its contributions (normal and tangential contact forces, bonds in tension, fabric).
The fields satisfy the momentum balance up to the base and the conduit wall, whose fixed particles PySammos
treats as a boundary (Weinhart et al., 2012).

`results/` holds the movie and the figure of four big piles (`mini_volcanoes_big.mp4`, `fig_pile_big.png`; 30,000
grains in 2D, 83,000 in 3D) and of four small ones (`mini_volcanoes_static_first.mp4`, `fig_pile_mini.png`; about
5,000 and 22,000 grains). Every pile is static before the injection.

## Files

| File | What it does |
| --- | --- |
| `yade/pile.py` | YADE script: pour, settle until static, inject, relax; writes the particles and the contacts in the LAMMPS dump format that PySammos reads |
| `yade/run_pile.sbatch` | Slurm job running `pile.py` in the YADE Apptainer image |
| `cg/cg_run.py` | PySammos coarse graining of the dumps (Lucy kernel, c = 1.5 d43, vertical plane z = 0) |
| `analysis/friction.py` | μ and its contributions from the coarse-grained stress and from the contacts |
| `analysis/run_case.sh` | coarse graining and friction of one run (static pile and windows of 5 dumps) |
| `analysis/figure.py`, `analysis/movie.py` | the figure and the movie |

## How to run

Requirements: YADE 2023.02a or later, PySammos (main branch) with its requirements, ffmpeg for the movie.

1. DEM: `yade -n -x -j 8 yade/pile.py DIM BO runs/NAME SIZE` (DIM 2 or 3, BO the Bond number, SIZE `big` or
   `mini`; `pile.py` explains the geometries and the restart from a saved pile). The figure and the movie take
   the four runs NAME = SIZE2d_bo0, SIZE2d_bo5, SIZE3d_bo0 and SIZE3d_bo5 (for example `mini2d_bo0`). On a
   cluster, `run_pile.sbatch` runs the same command (set the account and `YADE_PILE`).
2. Copy `runs/NAME` to `data/NAME`, then `bash analysis/run_case.sh NAME DIM` (coarse graining and friction).
3. For the movie, coarse-grain every dump: `python cg/cg_run.py data/NAME:cg/NAME/movie:DIM:0:N` (N = last
   injection dump), then `python analysis/movie.py SIZE`; the figure: `python analysis/figure.py SIZE`.

A shorter starting point is the YADE example of PySammos (`examples/YADE_pile`): one YADE script, its
`config.ini`, `compute_CG.py` and a notebook.

## References

Elijas-Parra, C., Breard, E. C. P., Morrissey, J. P., Zrelak, P. J., and Naylor, M. (2026). Pysammos 1.0.0: a
discrete-to-continuum transformation Python tool to analyse the rheology of granular materials. Geoscientific
Model Development, 19, 9519–9553. https://doi.org/10.5194/gmd-19-9519-2026

Weinhart, T., Thornton, A. R., Luding, S., and Bokhove, O. (2012). From discrete particles to continuum fields
near a boundary. Granular Matter, 14, 289–294.

## License

GNU General Public License v3.0, as PySammos.
