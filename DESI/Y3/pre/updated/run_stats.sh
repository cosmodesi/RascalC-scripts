# Run this interactively via
# salloc -N 1 -C "gpu&hbm80g" -t 04:00:00 --gpus 4 --qos interactive --account desi_g bash run_stats.sh
# Should provide more certainty that the right environment is loaded and the run_stats.py script launches correctly
source /global/common/software/desi/users/adematti/cosmodesi_environment.sh main
module unload desi-clustering # if uncommented, use the customized locally installed version of desi-clustering when needed
export JAX_PLATFORMS=cuda,cpu # restore good parallelism - used to run really slowly without this
srun -n 4 python -u run_stats.py QSO # optionally pass tracer names, e.g. QSO, to run only those