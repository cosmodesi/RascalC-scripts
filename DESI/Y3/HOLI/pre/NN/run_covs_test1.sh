#!/bin/bash

# load cosmodesi environment
source /global/common/software/desi/users/adematti/cosmodesi_environment.sh main
# module unload desi-clustering # temporarily use custom desi-clustering

for i in {110,111,210,211,310,311,410,411}; do # ELG2, mock1-4 (encoded in the hundreds of the id argument)
    echo ID $i
    python -u run_covs.py -t $i
done