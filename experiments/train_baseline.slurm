#!/bin/bash
#SBATCH --job-name=deeplesion_baseline
#SBATCH --partition=course_gpu
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/baseline_%j.out
#SBATCH --error=logs/baseline_%j.err

# Move to project directory
cd /course/2026/fall/ds/677/ikoutis/rsb54

# Load Conda
module load Miniforge3
eval "$(conda shell.bash hook)"
conda activate /course/2026/fall/ds/677/ikoutis/rsb54/envs/ds677

# Display GPU information
echo "Starting DeepLesion baseline training"
echo "Date: $(date)"
nvidia-smi

# Run experiment
python -u deeplesion_experiment.py

echo "Training job finished: $(date)"
