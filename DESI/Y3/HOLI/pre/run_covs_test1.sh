#!/bin/bash

# load cosmodesi environment
source /global/common/software/desi/users/adematti/cosmodesi_environment.sh main
# module unload desi-clustering # temporarily use custom desi-clustering

# for i in {100,101,104,105,112,113,200,201,204,205,212,213,300,301,304,305,312,313,400,401,404,405,412,413}; do # BGS_BRIGHT-21.35 0.1-0.4, LRG2, QSO 0.8-2.1, mock1-4 (encoded in the hundreds of the id argument)
for i in {1..4}{10,11} ; do # ELG2 for mocks 1 through 4 (encoded in the hundreds of the id argument)
    echo ID $i
    python -u run_covs.py -t $i
done