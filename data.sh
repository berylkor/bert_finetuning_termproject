#!/bin/bash
#SBATCH -p reserved
#SBATCH --reservation=ling282_20260929
#SBATCH -A ling282_fall_2026
#SBATCH -c 4
#SBATCH --mem=4g
#SBATCH -t 1:00:00
#SBATCH -o data.out
#SBATCH -e data.err

eval "$(conda shell.bash hook)"
conda activate /scratch/ling_282_482_2026/env

python -u load_data.py
