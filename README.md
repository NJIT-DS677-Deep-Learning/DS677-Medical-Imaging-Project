#### Note: The main branch has all of our final documents and should be referenced for grading.

# DS677 Medical Imaging Project

### Project Claim

We claim that spatial attention mechanisms can lead to higher accuracy, precision, and recall scores in a neural network, and will compare these results against a baseline ResNet-50 model on extracted lesion and context crops from the NIH DeepLesion dataset.

# DeepLesion Binary Classification Project
#### Note: For all steps, replace "rsb54" with your own user account.

## 1. Set Up the Environment

1. SSH into Wulver from your Mac Terminal:

   ```bash
   ssh rsb54@wulver.njit.edu
   ```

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

## 2. Transfer the Original DeepLesion Dataset to Wulver

1. Upload the original DeepLesion dataset folder to Google Drive from the official source: https://nihcc.app.box.com/v/DeepLesion/folder/51877983116. The folder should be named:

   ```text
   deep-lesion-data
   ```
Note that we were only able to load 70GB of data into Wulver due to the 100GB storage limitation for users. We needed the remaining storage to ensure sufficient room for the rest of our project outputs. As such, to mimic our study, please only read in Images_png_01 through Images_png_14 from the original source in addition to the metadata file called DL_info.csv. 

2. On Wulver, load rclone:

   ```bash
   module load rclone/1.68.1
   ```

3. Configure Google Drive access:

   ```bash
   rclone config
   ```

4. Create a new remote named `gdrive` and select Google Drive as the storage provider.

5. When configuring the remote, use read-only Google Drive access. Since Wulver does not have a local browser for authorization, choose the option to authorize using another machine.

6. On your Mac, open a separate Terminal window and run:

   ```bash
   rclone --bind 0.0.0.0 authorize "drive" "eyJzY29wZSI6ImRyaXZlLnJlYWRvbmx5In0"
   ```

7. Follow the authorization instructions in your browser. Copy the resulting token and paste it into the `config_token>` prompt on Wulver.

8. Verify that Google Drive is connected:

   ```bash
   rclone lsd gdrive:
   ```

9. Verify that the dataset folder is accessible:

   ```bash
   rclone lsf gdrive:deep-lesion-data
   ```

10. Copy the original dataset from Google Drive to Wulver:

    ```bash
    rclone copy gdrive:deep-lesion-data /course/2026/fall/ds/677/ikoutis/rsb54/data/deep-lesion-data --progress
    ```

11. Confirm that the original images and `DL_info.csv` are in:

    ```text
    data/deep-lesion-data/
    ```

## 3. Prepare the Dataset

1. Confirm that the following files are in the project directory:
   - `run_preprocessing.sh`
   - `deeplesion_preprocessing_wulver.py`

2. Submit the preprocessing job to Wulver:

   ```bash
   sbatch run_preprocessing.sh
   ```

3. The shell script activates the Conda environment and runs `deeplesion_preprocessing_wulver.py`.

4. Monitor the job:

   ```bash
   squeue -u $USER
   ```

5. Review the Slurm output files:
   - `deeplesion_JOBID.out`
   - `deeplesion_JOBID.err`

6. Confirm that the processed dataset was created in:

   ```text
   data/deep-lesion-data/processed/HPC_Dataset/
   ```

7. Verify that the directory contains:
   - `images/`
   - `metadata.csv`


## 4. Create the PyTorch Dataset

1. Confirm that the following file is in the project directory:
   - `deeplesion_dataset.py`

2. This file defines the `DeepLesionDataset` class, which converts the processed images and metadata into a PyTorch-compatible dataset.

3. The class reads the `metadata.csv` file and loads the corresponding `.npy` images from:

   ```text
   data/deep-lesion-data/processed/HPC_Dataset/
   ```

4. The Dataset class validates the metadata, verifies binary labels, checks image dimensions (140 × 140), and converts images and labels into PyTorch tensors.

5. The class also supports filtering the dataset by its official training, validation, and test splits:
   - Training: `Train_Val_Test = 1`
   - Validation: `Train_Val_Test = 2`
   - Testing: `Train_Val_Test = 3`

6. The `deeplesion_experiment.py` script imports `DeepLesionDataset` and uses it to create the PyTorch DataLoaders for model training and evaluation.

## 5. Train the Models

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

## 6. Monitor Training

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

## 7. Evaluate the Models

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

## 8. Reproducing the Project

Run the following steps in order:

1. Connect to Wulver and activate the Conda environment.
2. Upload the original DeepLesion dataset folder to Google Drive.
3. Configure rclone on Wulver and authorize Google Drive using your Mac.
4. Copy the original dataset to Wulver using `rclone copy`.
5. Submit `run_preprocessing.sh` using `sbatch`.
6. Verify that the processed dataset was created successfully.
7. Submit `train_baseline.slurm` using `sbatch`.
8. Monitor the training job and confirm successful completion.
9. Review the test evaluation metrics, confusion matrices, and plots.

## 9. Project Wulver Directory Structure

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
