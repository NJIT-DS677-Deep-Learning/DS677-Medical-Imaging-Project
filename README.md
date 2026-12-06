# DS677-Medical-Imaging-Project

Repository for the **NJIT DS677 (Deep Learning)** final project using the **NIH DeepLesion** CT dataset.

## Research Claim

> *"We claim that spatial attention mechanisms can lead to higher accuracy, precision, and recall scores in a neural network, and will compare these results against those of a baseline ResNet-50 model on extracted lesion and context crops from the NIH DeepLesion dataset."*

This README documents the repository structure, environment setup, portable `--data-dir` data contract (for seamless transfer between any local machine and NJIT Wulver HPC), preprocessing pipeline, automated tests, baseline ResNet-50 training/evaluation, and the 4-stage Spatial-Attention ResNet-50 experiment workflow.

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
│   ├── deeplesion_experiment.py              # Original Wulver baseline ResNet-50 script (untouched)
│   ├── deeplesion_local_experiment.py        # Portable, seeded ResNet-50 baseline (Mac MPS + Wulver CUDA)
│   ├── deeplesion_spatial_attention.py       # Portable, seeded 4-stage Spatial-Attention ResNet-50 (+392 params)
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
4. **Baseline & Spatial-Attention Modeling (`experiments/`):** Original Wulver baseline training is preserved untouched in `experiments/deeplesion_experiment.py`; portable, seeded Mac/Wulver runs for Baseline ResNet-50 and 4-Stage Spatial-Attention ResNet-50 live in `experiments/deeplesion_local_experiment.py` and `experiments/deeplesion_spatial_attention.py`.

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

> **Note:** `experiments/deeplesion_experiment.py` is preserved **100% untouched** from `main` so existing Wulver runs are never disrupted. For portable seeded runs across local machines and Wulver—and for the new **Spatial-Attention ResNet-50** model—see **Section 7** below.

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

## 7. Portable Seeded Baseline & 4-Stage Spatial-Attention Experiments (Local & Wulver)

To compare **Baseline ResNet-50** vs. **Spatial-Attention ResNet-50** under identical conditions—and allow every teammate to run seamlessly on both a local machine and NJIT Wulver—two companion scripts were added alongside `experiments/deeplesion_experiment.py` (which remains **100% untouched**):

- `experiments/deeplesion_local_experiment.py` — Portable, seeded Baseline ResNet-50
- `experiments/deeplesion_spatial_attention.py` — Portable, seeded 4-Stage Spatial-Attention ResNet-50

### 7.1 Exact Additions in `experiments/deeplesion_local_experiment.py` vs. `experiments/deeplesion_experiment.py`

All core modeling and training logic (`ResNet50Baseline`, train-only `dataset_mean`/`dataset_std`, `preprocess_images()`, `Adam(lr=1e-4)`, `CrossEntropyLoss()`, `BATCH_SIZE = 32`, `NUM_EPOCHS = 10`, checkpoint contents, and 4 plots) is kept **identical** to `experiments/deeplesion_experiment.py`. Only the following targeted additions were made:

| Lines in `deeplesion_local_experiment.py` | What Was Added / Changed | Why |
| --- | --- | --- |
| `L16–L23` | **Change Log (`MN`)** header block | Clearly documents local portability and seed-locking changes at the top of the file. |
| `L42`, `L47–L51` | Additional stdlib/metric imports (`os`, `random`, `sys`, `json`, `roc_auc_score`) | Supports environment-variable paths, deterministic seeding, and future test/AUROC logging. |
| `L52–L58` | **Deterministic Seeding (`SEED = 42`)** (`random.seed`, `np.random.seed`, `torch.manual_seed`, `torch.cuda.manual_seed_all`) | Ensures reproducible initialization and fair comparison between Baseline and Spatial Attention. |
| `L60–L62` | **Auto Repo Root & `src/` Import Path** (`REPO_ROOT = Path(__file__).resolve().parents[1]`, `sys.path.insert(0, str(REPO_ROOT / "src"))`) | Lets `from deeplesion_dataset import DeepLesionDataset` (`L82`) work directly from a cloned repo on any machine without copying files flat into one directory. |
| `L66–L71`, `L84–L87` | **Environment-Variable Paths** (`DS677_PROJECT_DIR` and `DS677_DATA_DIR`) | Eliminates hardcoded personal paths; defaults locally to `<repo>/outputs/baseline_seed42` and `<repo>/deep-lesion-data/processed/HPC_Dataset`, and overrides cleanly via env vars on Wulver. |
| `L114–L140` | **Cross-Platform `DataLoader` Settings + Seeded Shuffle** (`NUM_WORKERS = 4 if torch.cuda.is_available() else 0`, `PIN_MEMORY = torch.cuda.is_available()`, `train_generator = torch.Generator().manual_seed(SEED)` with `shuffle=True`) | Keeps `num_workers=4, pin_memory=True` on Wulver CUDA while preventing macOS `spawn` multiprocessing crashes and MPS warnings locally; locks identical mini-batch shuffle order across both models. |
| `L262–L269` | **Device Auto-Selection (`cuda` → `mps` → `cpu`)** | Uses NVIDIA GPUs on Wulver, Apple Silicon GPU (`mps`) on Mac, or CPU fallback automatically. |

### 7.2 How `experiments/deeplesion_spatial_attention.py` Works

Built directly on top of `experiments/deeplesion_local_experiment.py` under **strict experimental parity** (exact same `SEED = 42`, `train_generator` batch order, `dataset_mean`/`dataset_std`, `preprocess_images()`, `ResNet50_Weights.DEFAULT`, `Adam(lr=1e-4)`, `CrossEntropyLoss()`, `BATCH_SIZE = 32`, and `NUM_EPOCHS = 10`), with three clean changes:

1. **`SpatialAttention(nn.Module)` (`L200–L240`):** Implements pure **Spatial Attention** (the spatial submodule of CBAM, Woo et al., ECCV 2018):
   - Computes channel-wise **average pooling** `mean(x, dim=1, keepdim=True)` and **max pooling** `max(x, dim=1, keepdim=True)`, each `(B, 1, H, W)`.
   - Concatenates them into `(B, 2, H, W)` and passes through `nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)` + `nn.Sigmoid()` to produce a spatial importance mask `attn_map` in `(0, 1)` of shape `(B, 1, H, W)`.
   - Stores `self.last_attention_map = attn_map.detach()` for future heatmap visualization, then reweights every spatial coordinate via `return x * attn_map`.
2. **`ResNet50SpatialAttention(nn.Module)` (`L243–L299`):** Preserves Robert's unpacked ResNet-50 backbone (`conv1..maxpool`, `layer1..layer4`, `avgpool`, `fc(2048 -> 2)`) and applies a `SpatialAttention(kernel_size=7)` block immediately after each of the four residual stages:
   - `self.sa1(self.layer1(x))` — `(B, 256, 35, 35)`
   - `self.sa2(self.layer2(x))` — `(B, 512, 18, 18)`
   - `self.sa3(self.layer3(x))` — `(B, 1024, 9, 9)`
   - `self.sa4(self.layer4(x))` — `(B, 2048, 5, 5)`
   - Adds only **`392` parameters** (`4 × 2 × 1 × 7 × 7`) on top of the `23,512,130`-parameter baseline (`+0.0017%`), printed at startup (`L327–L332`).
3. **Isolated Outputs (`L67–L72`, `L583–L654`):** Defaults to `outputs/spatial_attention_seed42/`, saving `checkpoints/resnet50_spatial_attention_best.pth` and `plots/spatial_{loss,accuracy,sensitivity_specificity,precision_f1}.png` so baseline results are never overwritten.

### 7.3 Running Locally (macOS Apple Silicon / Linux / Windows)

From the repository root with `conda activate ds677` (assuming preprocessed data is at `./deep-lesion-data/processed/HPC_Dataset`):

```bash
# Model #1 — Seeded Baseline ResNet-50 -> outputs/baseline_seed42/
python -u experiments/deeplesion_local_experiment.py

# Model #2 — 4-Stage Spatial-Attention ResNet-50 -> outputs/spatial_attention_seed42/
python -u experiments/deeplesion_spatial_attention.py
```

### 7.4 Running Both Scripts on NJIT Wulver HPC (Zero Code Changes)

Both scripts automatically detect `cuda`, switch to `num_workers=4` and `pin_memory=True`, and read your Wulver paths from `DS677_DATA_DIR` and `DS677_PROJECT_DIR`.

From your cloned repository root on Wulver (replace `YOUR_USERNAME` with your NJIT UCID):

```bash
# Example Slurm body (adapt from experiments/train_baseline.slurm):
cd /course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/DS677-Medical-Imaging-Project
mkdir -p logs

module load Miniforge3
eval "$(conda shell.bash hook)"
conda activate /course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/envs/ds677

export DS677_DATA_DIR="/course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/data/deep-lesion-data/processed/HPC_Dataset"

# Run Seeded Baseline ResNet-50 on Wulver
export DS677_PROJECT_DIR="/course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/outputs/baseline_seed42"
python -u experiments/deeplesion_local_experiment.py

# Run 4-Stage Spatial-Attention ResNet-50 on Wulver
export DS677_PROJECT_DIR="/course/2026/fall/ds/677/ikoutis/YOUR_USERNAME/outputs/spatial_attention_seed42"
python -u experiments/deeplesion_spatial_attention.py
```

> **Wulver tips:**
> - **Pre-cache ImageNet weights if compute nodes lack internet:** Run `python -c "from torchvision import models; models.resnet50(weights=models.ResNet50_Weights.DEFAULT)"` once on the Wulver login node so `ResNet50_Weights.DEFAULT` is cached in `~/.cache/torch/hub/checkpoints/`.
> - **Ensure `logs/` exists before `sbatch`:** Slurm requires the `logs/` directory to exist before writing `--output=logs/...`.

---

## 8. Engineering & Methodological Notes

- **Experimental Parity & Reproducibility:** Both `experiments/deeplesion_local_experiment.py` and `experiments/deeplesion_spatial_attention.py` lock `SEED = 42` across RNGs and the training `DataLoader` generator so Baseline and Spatial Attention train on the exact same mini-batch sequence and starting weights.

- **Patient-Level Split Integrity:** Official NIH DeepLesion splits (`1 = train`, `2 = val`, `3 = test`) are preserved at the patient level so no patient appears in more than one split. `verify_and_summarize_splits()` asserts zero `Patient_index` overlap automatically during preprocessing.
- **HU Normalization Contract:** Raw 16-bit DeepLesion PNGs are shifted to Hounsfield Units (`pixel - 32768.0`), symmetrically padded to `140×140` with air (`-1000 HU`), clipped to `[-1000, 1000] HU`, and linearly scaled to `[0.0, 1.0]` `float32`.
- **Class Imbalance Awareness:** Because context sampling requires `>= 85%` non-air tissue (`HU > -500 HU`), air-heavy slices yield fewer negative context crops than positive lesions (for example, a 5-folder local subset yields `3,142` exported crops across `290` patients: `59.3%` lesion vs. `40.7%` context). Always evaluate **Precision, Recall/Sensitivity, Specificity, and F1** alongside Accuracy.
- **Git Hygiene:** `.gitignore` blocks raw/processed datasets (`deep-lesion-data/`, `*.npy`, `*.parquet`), model checkpoints (`*.pth`), logs, and `.DS_Store` files from being committed to GitHub.
