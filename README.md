# DS677-Medical-Imaging-Project
Repository for NJIT DS677 final project.

# Our group's claim statement:
"We claim that spatial attention mechanisms can lead to higher accuracy, precision, and recall scores in a neural network, and will compare these results against those of a baseline ResNet-50 model inspired by on extracted lesion and context crops from the NIH DeepLesion dataset."


# How to run:

1. Transfer the Dataset to Wulver
The project uses the NIH DeepLesion dataset. Before running the preprocessing pipeline, transfer DL_info.csv and the available Images_png directories from your local computer to NJIT Wulver.
- Connect to Wulver: ssh YOUR_USERNAME@wulver.njit.edu
- Create project data directory: mkdir -p /course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/data/deep-lesion-data
- Exist SSH session: exit
- Transfer metadata file from local computer's terminal: scp "/LOCAL/PATH/DL_info.csv" YOUR_USERNAME@wulver.njit.edu:/course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/data/deep-lesion-data/
- Transfer each image directory from the appropriate location. For example: scp -r "/LOCAL/PATH/Images_png 02" YOUR_USERNAME@wulver.njit.edu:/course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/data/deep-lesion-data/
- Repeat for each image directory that fits in storage (we uploaded folders 1 - 15 totaling ~70GB storage). The folder structure will no look like:
  data/
└── deep-lesion-data/
    ├── DL_info.csv
    ├── Images_png_01/
    ├── Images_png 02/
    ├── Images_png 03/
    └── ...

  Note: Replace YOUR_USERNAME and /LOCAL/PATH/ with the appropriate variable names.

  2. Wulver Environment Setup
  - SSH back into Wulver: ssh YOUR_USERNAME@wulver.njit.edu
  - Go to your project directory: cd /course/2026/fall/ds/677/ikoutis/YOUR_USERNAME
  - Load Miniforge and activate the Conda environment:
    module load Miniforge3
    eval "$(conda shell.bash hook)"
    conda activate /course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/envs/ds677
  - Install the required packages for the preprocessing script: python -m pip install numpy pandas matplotlib pillow scikit-learn pyarrow torch torchvision
 
  3. Run the Preprocessing Pipeline
  - Transfer the deeplesion_preprocessing_wulver.py script and the run_preprocessing.sh shell script from local folder to Wulver
    scp "/LOCAL/PATH/deeplesion_preprocessing_wulver.py" \
    "YOUR_USERNAME@wulver.njit.edu:/course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/"
    scp "/LOCAL/PATH/run_preprocessing.sh" \
    "YOUR_USERNAME@wulver.njit.edu:/course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/"
  - Submit the preprocessing job to Slurm: sbatch run_preprocessing.sh
    Take note of the Job ID which is returned in the next line of the terminal.
  - Verify that the job completed correctly: sacct -j JOB_ID --format=JobID,JobName,State,Elapsed,ExitCode
    You should see COMPLETED and exit code 0:0 if so.
  
