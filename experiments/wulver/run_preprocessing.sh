#!/bin/bash -l

#SBATCH --job-name=deeplesion_prep
#SBATCH --output=deeplesion_%j.out
#SBATCH --error=deeplesion_%j.err
#SBATCH --partition=course
#SBATCH --account=2026-fall-ds-677-ikoutis-rsb54
#SBATCH --qos=course
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00

# Load Conda
module load Miniforge3
eval "$(conda shell.bash hook)"

# Activate Python environment
conda activate /course/2026/fall/ds/677/ikoutis/rsb54/envs/ds677

# Navigate to project directory
cd /course/2026/fall/ds/677/ikoutis/rsb54

# Run preprocessing script
python -u deeplesion_preprocessing_wulver.py
