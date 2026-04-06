#!/bin/bash
# Wrapper for predict.py — fixes conda environment conflicts
# ./run.sh --cif cif_files/mp-3660_LiB3O5.cif --topk 5
# m3gnet-predict --cif cif_files/mp-3660_LiB3O5.cif --topk 5
LD_LIBRARY_PATH="" PYTHONNOUSERSITE=0 /usr/bin/python3.10 "$(dirname "$0")/predict.py" "$@"
