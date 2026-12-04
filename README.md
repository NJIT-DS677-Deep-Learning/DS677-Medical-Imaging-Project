# DS677-Medical-Imaging-Project
Repository for NJIT DS677 final project.

# Our group's claim statement:
"We claim that spatial attention mechanisms can lead to higher accuracy, precision, and recall scores in a neural network, and will compare these results against those of a baseline ResNet-50 model inspired by on extracted lesion and context crops from the NIH DeepLesion dataset."

# How to run:
## Running DeepLesion Preprocessing on NJIT Wulver

The preprocessing pipeline runs on NJIT's Wulver HPC cluster using Slurm.

### 1. Transfer the Dataset to Wulver

From your local terminal, connect to Wulver:

```bash
ssh YOUR_USERNAME@wulver.njit.edu
```

Create the project data directory:

```bash
mkdir -p /course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/data/deep-lesion-data
```

Exit Wulver:

```bash
exit
```

Transfer `DL_info.csv` and the available `Images_png` directories from your local computer using `scp`:

```bash
scp -r "/LOCAL/PATH/Images_png 02" \
YOUR_USERNAME@wulver.njit.edu:/course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/data/deep-lesion-data/
```

Repeat for each available image directory. Transfer `DL_info.csv` to the same destination.

### 2. Set Up the Python Environment

Reconnect to Wulver and navigate to your project directory:

```bash
ssh YOUR_USERNAME@wulver.njit.edu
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
python -m pip install numpy pandas matplotlib pillow scikit-learn pyarrow
```

### 3. Run the Preprocessing Script

Make sure `deeplesion_preprocessing_wulver.py` and `run_preprocessing.sh` are in your project directory.

Check the Python script for syntax errors:

```bash
python -m py_compile deeplesion_preprocessing_wulver.py
```

Submit the preprocessing job:

```bash
sbatch run_preprocessing.sh
```

Save the job ID returned by Slurm.

### 4. Monitor the Job

Check job status:

```bash
squeue -u YOUR_USERNAME
```

View preprocessing output:

```bash
tail -f deeplesion_JOB_ID.out
```

Check errors:

```bash
cat deeplesion_JOB_ID.err
```

Press `Ctrl+C` to stop viewing the live output without stopping the job.

### 5. Verify Completion

Check the final job status:

```bash
sacct -j JOB_ID --format=JobID,JobName,State,Elapsed,ExitCode
```

A successful run should show `COMPLETED` and an exit code of `0:0`.

The preprocessing pipeline generates intermediate files, plots, and the processed dataset in:

```text
intermediate_data/
plots/
data/deep-lesion-data/processed/HPC_Dataset/
```

**Note:** Replace `YOUR_USERNAME`, local file paths, and `JOB_ID` with the appropriate values. The Slurm account and environment paths in `run_preprocessing.sh` must also match the user's Wulver allocation.
