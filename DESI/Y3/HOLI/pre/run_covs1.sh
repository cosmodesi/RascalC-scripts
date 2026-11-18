#!/bin/bash
#SBATCH --account=desi
#SBATCH --constraint=cpu
#SBATCH --qos=shared
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128 # 128 hyperthreads = 64 physical cores
#SBATCH --job-name=RascalC-Y3-HOLI-mocks1-4
#SBATCH --array=100,101,104,105,114,115,200,201,204,205,214,215,300,301,304,305,314,315,400,401,404,405,414,415 # BGS_BRIGHT-21.35 0.1-0.4, LRG2, QSO 0.8-2.1, for mocks 1 through 4 (encoded in the hundreds of the id argument)

# load cosmodesi environment
source /global/common/software/desi/users/adematti/cosmodesi_environment.sh main
# module unload desi-clustering # use locally installed desi-clustering if uncommented, otherwise use the global one from cosmodesi environment

python -u run_covs.py $SLURM_ARRAY_TASK_ID
