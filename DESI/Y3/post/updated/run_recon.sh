#!/bin/bash
#SBATCH --account desi_g
#SBATCH -C gpu&hbm80g
#SBATCH -N 1
#SBATCH --gpus 4
#SBATCH -t 02:00:00
#SBATCH -q regular
#SBATCH --job-name=RascalC-Y3-v2.5-reconstruction
# Can also run interactively via:
# salloc --account desi_g -C "gpu&hbm80g" -N 1 --gpus 4 -t 04:00:00 -q interactive bash run_recon.sh

set -e
SECONDS=0

source /global/common/software/desi/users/adematti/cosmodesi_environment.sh main
module unload desi-clustering # use locally installed desi-clustering if uncommented, otherwise use the global one from cosmodesi environment

export JAX_PLATFORMS=cuda,cpu # restore good parallelism - used to run really slowly without this

JOB_FLAGS="-N 1 -n 4"

TRACERS=("$@") # optionally pass tracer names, e.g. QSO, to run only those
if (( ${#TRACERS[@]} == 0 )); then
    TRACERS=(BGS_BRIGHT-21.35 LRG ELG_LOPnotqso LRG+ELG_LOPnotqso QSO)
fi

for tracer in "${TRACERS[@]}"; do
    srun $JOB_FLAGS python -u run_recon.py --tracer $tracer
done

srun $JOB_FLAGS python -u run_stats.py "${TRACERS[@]}"

echo " "
if (( $SECONDS > 3600 )); then
    let "hours=SECONDS/3600"
    let "minutes=(SECONDS%3600)/60"
    let "seconds=(SECONDS%3600)%60"
    echo "Completed in $hours hour(s), $minutes minute(s) and $seconds second(s)"
elif (( $SECONDS > 60 )); then
    let "minutes=(SECONDS%3600)/60"
    let "seconds=(SECONDS%3600)%60"
    echo "Completed in $minutes minute(s) and $seconds second(s)"
else
    echo "Completed in $SECONDS seconds"
fi
