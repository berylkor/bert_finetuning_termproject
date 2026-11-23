#!/bin/bash
#SBATCH -p reserved
#SBATCH --reservation=ling282_20260929
#SBATCH -A ling282_fall_2026
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=22g
#SBATCH -t 4:00:00
#SBATCH -o logs/train_probe_%j.out
#SBATCH -e logs/train_probe_%j.err

eval "$(conda shell.bash hook)"
conda activate /scratch/ling_282_482_2026/env
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}

python -u train_linear_probes.py --model "$@"
echo "Finished at $(date)"
