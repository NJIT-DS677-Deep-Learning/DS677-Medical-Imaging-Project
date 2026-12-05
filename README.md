# DS677-Medical-Imaging-Project
Repository for NJIT DS677 final project.

# Our group's claim statement:
"We claim that spatial attention mechanisms can lead to higher accuracy, precision, and recall scores in a neural network, and will compare these results against those of a baseline ResNet-50 model inspired by on extracted lesion and context crops from the NIH DeepLesion dataset."


# How to run:

# DeepLesion Project — How to Run

This README provides instructions for transferring the NIH DeepLesion dataset to NJIT Wulver, preparing the environment, preprocessing the data, training the baseline ResNet50 model, and running the channel-attention experiment.

Replace `YOUR_USERNAME` with your Wulver username and `/LOCAL/PATH/` with the appropriate local directory.

## 1. Transfer the Dataset to Wulver

The project uses the NIH DeepLesion dataset. Before running preprocessing, transfer `DL_info.csv` and the available `Images_png` directories from your local computer to NJIT Wulver.

### Connect to Wulver

From your local terminal:

```bash
ssh YOUR_USERNAME@wulver.njit.edu
```

### Create the Project Data Directory

```bash
mkdir -p /course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/data/deep-lesion-data
```

Exit the SSH session:

```bash
exit
```

### Transfer the Metadata File

From your local terminal:

```bash
scp "/LOCAL/PATH/DL_info.csv" \
YOUR_USERNAME@wulver.njit.edu:/course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/data/deep-lesion-data/
```

### Transfer the Image Directories

Transfer each available image directory. For example:

```bash
scp -r "/LOCAL/PATH/Images_png 02" \
YOUR_USERNAME@wulver.njit.edu:/course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/data/deep-lesion-data/
```

Repeat for each image directory that fits within the available storage. The original project used image folders 1–15, totaling approximately 70 GB.

The directory structure should resemble:

```text
data/
└── deep-lesion-data/
    ├── DL_info.csv
    ├── Images_png_01/
    ├── Images_png 02/
    ├── Images_png 03/
    └── ...
```

**Note:** Only image directories transferred to Wulver will be available for preprocessing.

## 2. Wulver Environment Setup

Reconnect to Wulver:

```bash
ssh YOUR_USERNAME@wulver.njit.edu
```

Navigate to the project directory:

```bash
cd /course/2026/fall/ds/677/ikoutis/YOUR_USERNAME
```

Load Miniforge and activate the Conda environment:

```bash
module load Miniforge3

eval "$(conda shell.bash hook)"

conda activate /course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/envs/ds677
```

Install the required packages:

```bash
python -m pip install numpy pandas matplotlib pillow scikit-learn pyarrow torch torchvision
```

## 3. Run the Preprocessing Pipeline

Transfer the preprocessing script and Slurm submission script from your local computer to Wulver.

```bash
scp "/LOCAL/PATH/deeplesion_preprocessing_wulver.py" \
YOUR_USERNAME@wulver.njit.edu:/course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/

scp "/LOCAL/PATH/run_preprocessing.sh" \
YOUR_USERNAME@wulver.njit.edu:/course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/
```

Navigate to the project directory and activate the Conda environment if necessary.

Submit the preprocessing job:

```bash
sbatch run_preprocessing.sh
```

Record the Slurm Job ID returned by the command.

### Monitor the Preprocessing Job

```bash
squeue -u YOUR_USERNAME
```

Check the job after it finishes:

```bash
sacct -j JOB_ID --format=JobID,JobName,State,Elapsed,ExitCode
```

A successful job should report `COMPLETED` and exit code `0:0`.

The preprocessing pipeline generates the processed binary classification dataset used for model training.

## 4. Run Baseline ResNet50 Training

The baseline training script is:

```text
deeplesion_experiment.py
```

The Slurm submission script is:

```text
train_baseline.slurm
```

Submit the training job:

```bash
sbatch train_baseline.slurm
```

Record the Job ID.

### Monitor Training

Check the job status:

```bash
squeue -u YOUR_USERNAME
```

View the training output:

```bash
tail -f logs/baseline_JOB_ID.out
```

Check for errors:

```bash
cat logs/baseline_JOB_ID.err
```

The training script runs the pretrained ResNet50 model for 10 epochs and selects the best checkpoint based on validation sensitivity.

### Verify the Training Outputs

After training finishes, verify that the checkpoint and plots were saved:

```bash
ls -lh checkpoints/
ls -lh plots/
```

Expected checkpoint:

```text
checkpoints/
└── resnet50_baseline_best.pth
```

Expected plots:

```text
plots/
├── baseline_loss.png
├── baseline_accuracy.png
├── baseline_sensitivity_specificity.png
└── baseline_precision_f1.png
```

## 5. Evaluate the Baseline Model

Run the baseline evaluation script on the saved checkpoint and independent test dataset.

The evaluation should report:

- Accuracy
- Sensitivity
- Specificity
- Precision
- F1 score
- Confusion matrix

Use the saved best-validation checkpoint:

```text
checkpoints/resnet50_baseline_best.pth
```

The test dataset should remain separate from model training and validation.

