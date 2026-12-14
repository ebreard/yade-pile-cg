#!/bin/bash
#SBATCH -A your_account
#SBATCH -p compute
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 24:00:00
#SBATCH -o %x_%j.log
# usage: sbatch -J NAME -c THREADS --mem=MEM run_pile.sbatch DIM BOND [SIZE [RESTART]]
R=${YADE_PILE:?set YADE_PILE to the folder holding pile.py, container/yade.sif and runs/}
cd $R/runs
apptainer exec $R/container/yade.sif yade -n -x -j $SLURM_CPUS_PER_TASK $R/pile.py $1 $2 $R/runs/$SLURM_JOB_NAME ${3:-small} ${4:-}
