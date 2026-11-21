#!/bin/bash
#SBATCH -p reserved
#SBATCH --reservation=ling282_20260929
#SBATCH -A ling282_fall_2026
#SBATCH --gres=gpu=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14g
#SBATCH -t 1:00:00
#SBATCH -o logs/extract_%j.out
#sbatch -e logs/extract_%j.err

eval "$(conda shell.bash hook)"
conda activate /scratch/ling_282_482_2026/env

export HF_HOME=/scratch/$USER/hf_cache
export HF_HUB_OFFLINE=1

python -u extract_hidden_layers.py --model "$1"
echo "Finished at $(date)"
