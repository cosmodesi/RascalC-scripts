#!/bin/bash

# load cosmodesi environment
source /global/common/software/desi/users/adematti/cosmodesi_environment.sh main
# module unload desi-clustering # temporarily use custom desi-clustering

for i in {100,101,104,105,114,115,200,201,204,205,214,215,300,301,304,305,314,315,400,401,404,405,414,415}; do # BGS_BRIGHT-21.35 0.1-0.4, LRG2, QSO 0.8-2.1, mock1-4 (encoded in the hundreds of the id argument)
    echo ID $i
    python -u run_covs.py -t $i
done