#!/bin/bash
# Wrapper for train_model.py — fixes conda environment conflicts
LD_LIBRARY_PATH="" PYTHONNOUSERSITE=0 /usr/bin/python3.10 "$(dirname "$0")/train_model.py" "$@"
