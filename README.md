# DS677-Medical-Imaging-Project
Repository for NJIT DS677 final project.

# Our group's claim statement:
"We claim that spatial attention mechanisms can lead to higher accuracy, precision, and recall scores in a neural network, and will compare these results against those of a baseline ResNet-50 model inspired by on extracted lesion and context crops from the NIH DeepLesion dataset."


# How to run:

1. Environment Setup
This project uses Python and PyTorch and is designed to run on the NJIT Wulver HPC cluster.

Connect to Wulver:
ssh YOUR_USERNAME@wulver.njit.edu


Load Miniforge and activate the Conda environment:
module load Miniforge3
eval "$(conda shell.bash hook)"
conda activate /course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/envs/ds677


Install the required packages:
python -m pip install numpy pandas matplotlib pillow scikit-learn pyarrow torch torchvision


2. Dataset Setup
Download the NIH DeepLesion dataset and place the available Images_png directories and DL_info.csv file in:
data/deep-lesion-data/


The directory should contain the metadata file and image folders, for example:
data/
└── deep-lesion-data/
    ├── DL_info.csv
    ├── Images_png_01/
    ├── Images_png 02/
    ├── Images_png 03/
    └── ...


The preprocessing script uses the metadata and available images to extract lesion and context crops.
3. Run the Preprocessing Pipeline
From the project directory, verify that the preprocessing script has no syntax errors:
python -m py_compile deeplesion_preprocessing_wulver.py


Submit the preprocessing job to Slurm:
sbatch run_preprocessing.sh


Save the job ID returned by Slurm.

Check the job status:
squeue -u YOUR_USERNAME


View the output:
tail -f deeplesion_JOB_ID.out


Check for errors:
cat deeplesion_JOB_ID.err


Replace JOB_ID with the ID assigned by Slurm. Press Ctrl+C to stop viewing the output without stopping the job.

Verify that the job completed successfully:
sacct -j JOB_ID --format=JobID,JobName,State,Elapsed,ExitCode


A successful run should report COMPLETED and exit code 0:0.
4. Preprocessed Dataset
The preprocessing pipeline generates lesion and context crops, intermediate data files, and plots.

The output directories are:
intermediate_data/
plots/
data/deep-lesion-data/processed/HPC_Dataset/


5. Model Training and Evaluation
After preprocessing, the project compares two approaches:
1. Baseline: ResNet-50 trained on the extracted lesion and context crops.
2. Attention Model: A ResNet-50 incorporating spatial attention.
Both models should use the same training, validation, and test splits to ensure a fair comparison. Model performance is evaluated using accuracy, precision, and recall, with additional metrics such as F1-score and confusion matrices where applicable.

Important: Replace YOUR_USERNAME and JOB_ID with your own Wulver username and Slurm job ID. The paths and Slurm account specified in run_preprocessing.sh must also match your Wulver allocation.
