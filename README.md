# DS677 Medical Imaging Project

### Project Claim

We claim that spatial attention mechanisms can lead to higher accuracy, precision, and recall scores in a neural network, and will compare these results against a baseline ResNet-50 model on extracted lesion and context crops from the NIH DeepLesion dataset.

## 1. Set Up the Environment

1. SSH into Wulver.
2. Load Miniforge and activate the project Conda environment:

   ```bash
   module load Miniforge3
   eval "$(conda shell.bash hook)"
   conda activate /course/2026/fall/ds/677/ikoutis/rsb54/envs/ds677
   ```

3. Navigate to the project directory:

   ```bash
   cd /course/2026/fall/ds/677/ikoutis/rsb54
   ```

## 2. Prepare the Dataset

1. Place the DeepLesion images and `DL_info.csv` in:

   ```text
   data/deep-lesion-data/
   ```

2. Confirm that the following files are in the project directory:
   - `run_preprocessing.sh`
   - `deeplesion_preprocessing_wulver.py`

3. Submit the preprocessing job to Wulver:

   ```bash
   sbatch run_preprocessing.sh
   ```

4. The shell script activates the Conda environment and runs `deeplesion_preprocessing_wulver.py`.

5. Monitor the job:

   ```bash
   squeue -u $USER
   ```

6. Review the Slurm output files:
   - `deeplesion_JOBID.out`
   - `deeplesion_JOBID.err`

7. Confirm that the processed dataset was created in:

   ```text
   data/deep-lesion-data/processed/HPC_Dataset/
   ```

8. Verify that the directory contains:
   - `images/`
   - `metadata.csv`

## 3. Train the Models

1. Confirm that preprocessing completed successfully.
2. Confirm that `train_baseline.slurm` is in the project directory.
3. Submit the training job:

   ```bash
   sbatch train_baseline.slurm
   ```

4. The script trains both models:
   - Baseline ResNet-50
   - Spatial Attention ResNet-50

5. Model checkpoints are saved in:

   ```text
   checkpoints/
   ```

## 4. Monitor Training

1. Check the job status:

   ```bash
   squeue -u $USER
   ```

2. View the training output using the `.out` filename specified in the Slurm script:

   ```bash
   tail -f OUTPUT_FILENAME.out
   ```

3. Check whether the job completed successfully:

   ```bash
   sacct -j JOB_ID --format=JobID,JobName,State,ExitCode,Elapsed
   ```

## 5. Evaluate the Models

1. The experiment script evaluates both trained models on the held-out test dataset.
2. Review the printed classification metrics:
   - Accuracy
   - Sensitivity (Recall)
   - Specificity
   - Precision
   - F1 Score
   - ROC AUC
3. Review the confusion matrices and generated plots.
4. Confirm that both model checkpoints were saved in `checkpoints/`.

## 6. Reproducing the Project

Run the following steps in order:

1. Connect to Wulver and activate the Conda environment.
2. Place the original DeepLesion images and metadata in the required directory.
3. Submit `run_preprocessing.sh` using `sbatch`.
4. Verify that the processed dataset was created successfully.
5. Submit `train_baseline.slurm` using `sbatch`.
6. Monitor the training job and confirm successful completion.
7. Review the test evaluation metrics, confusion matrices, and plots.

## 7. Project Directory Structure

```text
rsb54/
│
├── data/
│   └── deep-lesion-data/
│       ├── DL_info.csv
│       ├── Images_png_*/
│       └── processed/
│           └── HPC_Dataset/
│               ├── images/
│               └── metadata.csv
│
├── deeplesion_preprocessing_wulver.py
├── run_preprocessing.sh
├── deeplesion_experiment.py
├── train_baseline.slurm
│
├── checkpoints/
├── plots/
├── logs/
│
└── envs/
    └── ds677/
```
