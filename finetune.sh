#!/bin/bash
#SBATCH -p reserved
#SBATCH --reservation=ling282_20260929
#SBATCH -A ling282_fall_2026
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14g
#SBATCH -t 2:00:00
#SBATCH -o logs/finetune_%j.out
#SBATCH -e logs/finetune_%j.err

eval "$(conda shell.bash hook)"
conda activate /scratch/ling_282_482_2026/env

export HF_HOME=/scratch/$USER/hf_cache
export HF_HUB_OFFLINE=1

python -u finetune_task.py --task "$@"
echo "Finished"
