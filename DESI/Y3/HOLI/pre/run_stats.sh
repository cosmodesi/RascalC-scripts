# Run this interactively via
# srun -N 1 -C "gpu&hbm80g" -t 04:00:00 --gpus 4 --qos interactive --account desi_g bash run_stats.sh
# Should provide more certainty that the right environment is loaded and the run_stats.py script launches correctly
source /global/common/software/desi/users/adematti/cosmodesi_environment.sh main
srun -n 4 python run_stats.py