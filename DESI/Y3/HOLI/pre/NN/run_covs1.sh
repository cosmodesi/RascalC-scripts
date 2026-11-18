#!/bin/bash
#SBATCH --account=desi
#SBATCH --constraint=cpu
#SBATCH --qos=shared
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128 # 128 hyperthreads = 64 physical cores
#SBATCH --job-name=RascalC-Y3-HOLI-NN-mocks1-4
#SBATCH --array=110,111,210,211,310,311,410,411 # ELG2 for mocks 1 through 4 (encoded in the hundreds of the id argument)

# load cosmodesi environment
source /global/common/software/desi/users/adematti/cosmodesi_environment.sh main
# module unload desi-clustering # temporarily use custom desi-clustering

python -u run_covs.py $SLURM_ARRAY_TASK_ID