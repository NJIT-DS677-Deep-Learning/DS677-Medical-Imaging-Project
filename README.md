# DS677-Medical-Imaging-Project

Repository for the **NJIT DS677 (Deep Learning)** final project using the **NIH DeepLesion** CT dataset.

## Research Claim

> *"We claim that spatial attention mechanisms can lead to higher accuracy, precision, and recall scores in a neural network, and will compare these results against those of a baseline ResNet-50 model on extracted lesion and context crops from the NIH DeepLesion dataset."*

This README documents the repository structure, environment setup, portable `--data-dir` data contract (for seamless transfer between any local machine and NJIT Wulver HPC), preprocessing pipeline, automated tests, and baseline ResNet-50 training/evaluation workflow.

---

## 1. Repository Layout & Pipeline Overview

```text
DS677-Medical-Imaging-Project/
├── .gitignore                                # Excludes raw/processed CT data, checkpoints, logs, and local caches
├── requirements.txt                          # Shared Python dependencies for local machines and NJIT Wulver
├── README.md                                 # Project documentation and runbook
├── train_baseline.slurm                      # Slurm GPU job script for baseline training on Wulver
├── src/
│   ├── __init__.py                           # Enables clean `python -m src...` package execution
│   ├── deeplesion_preprocessing_wulver.py    # Portable CT preprocessing CLI (`--data-dir`) -> HPC_Dataset
│   ├── deeplesion_dataset.py                 # PyTorch Dataset class (`DeepLesionDataset`, splits 1/2/3)
│   ├── run_preprocessing.sh                  # Slurm CPU job script for Wulver preprocessing
│   ├── sample_hist.png                       # Preprocessing QA: extracted lesion crop area histogram
│   ├── size_scatter.png                      # Preprocessing QA: lesion vs. context crop dimensions
│   ├── plot_extractions.png                  # Preprocessing QA: 10x10 overlay of lesion/context boxes
│   └── archive/                              # Historical Colab notebooks and earlier script iterations
├── experiments/
│   ├── deeplesion_experiment.py              # Baseline ResNet-50 training and validation script (10 epochs)
│   ├── train_baseline.slurm                  # Slurm GPU job script (Wulver)
│   ├── baseline_*.png                        # Baseline ResNet-50 training/validation metric curves
│   └── archive/                              # Earlier experiment draft
├── tests/
│   └── test_preprocessing.py                 # Automated pytest suite verifying preprocessing math & dataset loading
├── demo/                                     # Reserved for final project demo
└── report/                                   # Reserved for final DS677 written report
```

### End-to-End Pipeline

1. **Raw CT Data (`deep-lesion-data/`):** `DL_info.csv` + one or more `Images_png*` folders (local subset of ~3–5 folders for development, or folders 1–15 on Wulver).
2. **Preprocessing (`src/deeplesion_preprocessing_wulver.py`):** Extracts lesion crops (`Label = 1`) and non-overlapping tissue context crops (`Label = 0`), restricts both to `120–140 px`, symmetrically pads with air (`-1000 HU`) to `140×140`, clips `[-1000, 1000] HU`, normalizes to `[0.0, 1.0]` `float32`, verifies zero patient-level leakage across official `Train_Val_Test` splits (`1 = train`, `2 = val`, `3 = test`), and writes `HPC_Dataset/`.
3. **Dataset Loading (`src/deeplesion_dataset.py`):** Loads normalized `(1, 140, 140)` `float32` tensors and binary labels filtered by official patient-level split.
4. **Baseline & Spatial-Attention Modeling (`experiments/`):** Baseline ResNet-50 training/validation is in `experiments/deeplesion_experiment.py`; portable `--data-dir` training, spatial-attention blocks, and locked test-set evaluation are the next milestones on `feature/spatial-attention`.

---

## 2. Environment Setup (Local Machine & NJIT Wulver)

Both local development machines and NJIT Wulver use a Conda environment named **`ds677`** with dependencies pinned in `requirements.txt`.

### Option A — Local Machine (macOS Apple Silicon / Linux / Windows)

```bash
git clone https://github.com/NJIT-DS677-Deep-Learning/DS677-Medical-Imaging-Project.git
cd DS677-Medical-Imaging-Project

conda create -n ds677 python=3.12 -y
conda activate ds677
python -m pip install -r requirements.txt
```

Verify PyTorch and hardware acceleration (`CUDA` on NVIDIA GPUs, `MPS` on Apple Silicon Macs, or `CPU`):

```bash
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| MPS:', torch.backends.mps.is_available())"
```

### Option B — NJIT Wulver HPC

Replace `YOUR_USERNAME` with your NJIT Wulver UCID:

```bash
ssh YOUR_USERNAME@wulver.njit.edu
cd /course/2026/fall/ds/677/ikoutis/YOUR_USERNAME

module load Miniforge3
eval "$(conda shell.bash hook)"
conda activate /course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/envs/ds677

python -m pip install -r requirements.txt
```

---

## 3. Data Layout & Portable `--data-dir` Contract

To keep code 100% portable across teammates' laptops and NJIT Wulver—with **zero hardcoded usernames or paths**—the preprocessing pipeline takes `--data-dir <PATH>` (or reads the `DS677_DATA_DIR` environment variable).

### Expected `deep-lesion-data/` Structure (Identical Locally & on Wulver)

```text
deep-lesion-data/
├── DL_info.csv            # Required: Bounding_boxes, Patient_index, Train_Val_Test
├── Images_png_01/         # Underscore-named and space-named folders are both supported
├── Images_png 02/         # e.g., Images_png, Images_png 2, Images_png_01, ...
├── Images_png 03/
└── ...
```

- **Local Development Subset:** Download `DL_info.csv` plus ~3–5 `Images_png*` folders into a local `deep-lesion-data/` folder (either sibling to the repo such as `~/Projects/deep-lesion-data`, or `./deep-lesion-data` inside the repo—both are safe because `.gitignore` excludes `deep-lesion-data/`, `*.npy`, and `*.pth`).
- **NJIT Wulver Full Dataset:** Transfer `DL_info.csv` and all available `Images_png*` directories (folders 1–15, ~70 GB) to Wulver:

```bash
# On Wulver, create the project data directory
ssh YOUR_USERNAME@wulver.njit.edu
mkdir -p /course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/data/deep-lesion-data
exit

# From your local terminal, transfer metadata and image folders
scp "/LOCAL/PATH/DL_info.csv" \
  YOUR_USERNAME@wulver.njit.edu:/course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/data/deep-lesion-data/

scp -r "/LOCAL/PATH/Images_png 02" \
  YOUR_USERNAME@wulver.njit.edu:/course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/data/deep-lesion-data/
```

Repeat `scp -r` for each available `Images_png` folder. Only image directories present inside `--data-dir` are indexed and processed.

---

## 4. Running the Preprocessing Pipeline (Local & Wulver)

`src/deeplesion_preprocessing_wulver.py` is a portable, deterministic CLI that runs identically on your local machine and on NJIT Wulver simply by changing `--data-dir`.

### Run Locally (e.g., 3–5 `Images_png` Subset)

From the repository root with `conda activate ds677`:

```bash
python -m src.deeplesion_preprocessing_wulver --data-dir ./deep-lesion-data
```

*(For a quick 10-second sanity check before running all folders, add `--max-slices 50 --skip-plots`.)*

### Run on NJIT Wulver (Full Dataset)

From the repository root on Wulver (or inside your Slurm batch script):

```bash
python -m src.deeplesion_preprocessing_wulver \
  --data-dir /course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/data/deep-lesion-data
```

Or set the environment variable once so no CLI flag is needed:

```bash
export DS677_DATA_DIR="/course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/data/deep-lesion-data"
python -m src.deeplesion_preprocessing_wulver
```

> **Note for Slurm (`src/run_preprocessing.sh`):** Make sure `run_preprocessing.sh` passes `--data-dir` (or exports `DS677_DATA_DIR`) and runs from the repository root (`python -u -m src.deeplesion_preprocessing_wulver --data-dir ...`).

### CLI Flags Reference

| Flag | Default | Description |
| --- | --- | --- |
| `--data-dir` | `$DS677_DATA_DIR` *(required)* | Path to `deep-lesion-data/` containing `DL_info.csv` and `Images_png*` folders. |
| `--output-dir` | `<data-dir>/processed` | Root directory for processed outputs. |
| `--plot-dir` | `<output-dir>/plots` | Output directory for QA plots (`sample_hist.png`, `plot_extractions.png`, `size_scatter.png`). |
| `--intermediate-dir` | `<output-dir>/intermediate_data` | Output directory for `sample_restriction.parquet` and `sample_restriction.csv`. |
| `--seed` | `54` | Random seed for reproducible context crop sampling and QA grid sampling. |
| `--max-slices` | `None` *(all)* | Optional cap on unique matched slices (stratified across available splits) for fast smoke tests. |
| `--skip-plots` | `False` | Skip generating QA PNG plots. |

### Generated Output Layout

```text
<data-dir>/processed/
├── Lesion_Extracts/                  # Raw 16-bit lesion PNG crops (bbox ± 50 px)
├── Context_Extracts/                 # Raw 16-bit non-lesion tissue PNG crops
├── intermediate_data/
│   ├── sample_restriction.parquet    # Size-filtered (120-140 px) crop table
│   └── sample_restriction.csv
├── plots/
│   ├── sample_hist.png
│   ├── plot_extractions.png
│   └── size_scatter.png
└── HPC_Dataset/                      # Ready for DeepLesionDataset(root_dir=...)
    ├── images/*.npy                  # (140, 140) float32 normalized HU in [0.0, 1.0]
    ├── metadata.csv                  # Image_path, Label, Patient_index, Train_Val_Test, ...
    └── failed_images.csv
```

### Submitting & Monitoring Preprocessing on Wulver (Slurm)

```bash
sbatch src/run_preprocessing.sh
squeue -u YOUR_USERNAME
sacct -j JOB_ID --format=JobID,JobName,State,Elapsed,ExitCode
```

A successful job reports `COMPLETED` and exit code `0:0`.

---

## 5. Automated Verification (`pytest`)

Before pushing changes to GitHub or submitting a multi-hour Wulver job, run the automated test suite locally (takes ~10 seconds and requires no external dataset downloads):

```bash
conda activate ds677
pytest -v
```

`tests/test_preprocessing.py` verifies:
- Indexing of both underscore-named (`Images_png_01`) and space-named (`Images_png 02`) directories plus duplicate-key detection.
- Exact lesion bounding-box expansion (`box_adj = 50`) and boundary clipping.
- Non-overlapping, deterministic context crop sampling (`HU > -500`, `tissue_fraction >= 0.85`).
- Patient-level split leakage detection (`Train_Val_Test` splits `1`, `2`, `3`).
- End-to-end `--data-dir` CLI execution and direct tensor loading via `src/deeplesion_dataset.py`.

---

## 6. Baseline ResNet-50 Training & Evaluation (Wulver)

> **Branch status note:** The baseline training script below is the existing Wulver workflow on `main`. Making training/evaluation `--data-dir` portable (with Apple Silicon MPS + CUDA support), adding Spatial Attention modules, and implementing locked test-set evaluation are the next milestones on `feature/spatial-attention`.

### Submit Baseline Training on Wulver

The baseline training script is `experiments/deeplesion_experiment.py` and the Slurm submission script is `experiments/train_baseline.slurm` (also at repo root `train_baseline.slurm`):

```bash
mkdir -p logs
sbatch experiments/train_baseline.slurm
```

Monitor the job and inspect logs:

```bash
squeue -u YOUR_USERNAME
tail -f logs/baseline_JOB_ID.out
cat logs/baseline_JOB_ID.err
```

The baseline script trains an ImageNet-pretrained ResNet-50 (`ResNet50_Weights.DEFAULT`) for 10 epochs (`Adam`, `lr = 1e-4`, `CrossEntropyLoss`, train-only z-score normalization + 3-channel grayscale repeat) and saves the best validation checkpoint.

### Verify Training Outputs

```bash
ls -lh checkpoints/
ls -lh plots/
```

Expected outputs:

```text
checkpoints/
└── resnet50_baseline_best.pth

plots/
├── baseline_loss.png
├── baseline_accuracy.png
├── baseline_sensitivity_specificity.png
└── baseline_precision_f1.png
```

### Evaluate the Baseline Model

Evaluate the saved best-validation checkpoint (`checkpoints/resnet50_baseline_best.pth`) on the held-out official test split (`Train_Val_Test == 3`), reporting:

- Accuracy
- Sensitivity (Recall)
- Specificity
- Precision
- F1 score
- Confusion matrix

The test split (`split = 3`) must remain strictly separate from training and validation.

---

## 7. Engineering & Methodological Notes

- **Patient-Level Split Integrity:** Official NIH DeepLesion splits (`1 = train`, `2 = val`, `3 = test`) are preserved at the patient level so no patient appears in more than one split. `verify_and_summarize_splits()` asserts zero `Patient_index` overlap automatically during preprocessing.
- **HU Normalization Contract:** Raw 16-bit DeepLesion PNGs are shifted to Hounsfield Units (`pixel - 32768.0`), symmetrically padded to `140×140` with air (`-1000 HU`), clipped to `[-1000, 1000] HU`, and linearly scaled to `[0.0, 1.0]` `float32`.
- **Class Imbalance Awareness:** Because context sampling requires `>= 85%` non-air tissue (`HU > -500 HU`), air-heavy slices yield fewer negative context crops than positive lesions (for example, a 5-folder local subset yields `3,142` exported crops across `290` patients: `59.3%` lesion vs. `40.7%` context). Always evaluate **Precision, Recall/Sensitivity, Specificity, and F1** alongside Accuracy.
- **Git Hygiene:** `.gitignore` blocks raw/processed datasets (`deep-lesion-data/`, `*.npy`, `*.parquet`), model checkpoints (`*.pth`), logs, and `.DS_Store` files from being committed to GitHub.
