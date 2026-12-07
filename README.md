# DS677 Medical Imaging Project

## Project Overview

This project investigates whether incorporating spatial attention mechanisms into a ResNet-50 architecture can improve binary lesion classification on extracted lesion and context crops from the NIH DeepLesion dataset.

The project compares two models:

1. **Baseline ResNet-50:** An ImageNet-pretrained ResNet-50 adapted for binary classification.
2. **ResNet-50 with Spatial Attention:** The same ResNet-50 architecture with spatial attention modules added after each of its four residual stages.

The objective is to evaluate whether spatial attention improves the model's ability to identify lesions compared with the baseline architecture.

### Project Claim

We claim that spatial attention mechanisms can lead to higher accuracy, precision, and recall scores in a neural network, and will compare these results against a baseline ResNet-50 model on extracted lesion and context crops from the NIH DeepLesion dataset.

## Dataset

The project uses the NIH DeepLesion dataset. Extracted image crops are organized into three splits:

| Split | Number of Images | Purpose |
|---|---:|---|
| Training | 6,299 | Model training |
| Validation | 950 | Model selection |
| Testing | 1,326 | Final model evaluation |

The images are grayscale and resized to 140 × 140 pixels. Each image is replicated across three channels to accommodate the ImageNet-pretrained ResNet-50 architecture.

The task is binary classification:

- `0`: No annotated lesion
- `1`: Lesion present

The absence of an annotated lesion in a crop does not necessarily establish that the image contains no other pathology.

## Environment Setup

Experiments were conducted on the NJIT Wulver HPC cluster using a dedicated Conda environment.

Activate the environment:

```bash
module load Miniforge3
eval "$(conda shell.bash hook)"
conda activate /course/2026/fall/ds/677/ikoutis/rsb54/envs/ds677
```

Navigate to the project directory:

```bash
cd /course/2026/fall/ds/677/ikoutis/rsb54
```

## Model Implementation

### Baseline ResNet-50

The baseline model uses an ImageNet-pretrained ResNet-50. Its final fully connected layer is replaced with a two-class classification head.

### ResNet-50 with Spatial Attention

The attention model uses the same ResNet-50 backbone, with four spatial attention modules inserted after residual stages 1 through 4.

Each spatial attention module:
1. Calculates average and maximum feature responses across the channel dimension.
2. Concatenates these two feature maps.
3. Applies a 7 × 7 convolution followed by a sigmoid activation.
4. Multiplies the resulting attention map by the original feature map.

Each attention module adds 98 parameters, for a total of 392 additional parameters across the four modules.

This implementation uses spatial attention rather than channel attention.

## Training

Both models were trained using the same dataset splits and preprocessing approach.

Training configuration:
- Architecture: ResNet-50
- Pretrained weights: ImageNet
- Number of epochs: 10
- Input image size: 140 × 140
- Classification task: Binary
- Checkpoint selection: Best validation sensitivity

The training script is:

```bash
deeplesion_experiment.py
```

The experiment was submitted to Wulver using the Slurm batch scheduler:

```bash
sbatch train_baseline.slurm
```

The script trains both architectures and evaluates the saved best checkpoints on the test set.

### Monitoring Wulver Jobs

Check jobs that are currently pending or running:

```bash
squeue -u $USER
```

Check the status of a specific job, including completed jobs:

```bash
sacct -j JOB_ID --format=JobID,JobName,State,ExitCode,Elapsed
```

For example:

```bash
sacct -j 1749614 --format=JobID,JobName,State,ExitCode,Elapsed
```

Monitor a job's output while it is running:

```bash
tail -f logs/YOUR_OUTPUT_FILENAME.out
```

Replace `YOUR_OUTPUT_FILENAME.out` with the actual filename specified by the `#SBATCH --output` directive in the Slurm script. Use `Ctrl+C` to stop following the log.

Find the output and error log files:

```bash
find . -type f \( -name "*.out" -o -name "*.err" -o -name "*.log" \)
```

Check the contents of a log:

```bash
cat logs/YOUR_OUTPUT_FILENAME.out
```

## Model Evaluation

The best validation checkpoints for both architectures were evaluated on the held-out test set.

The following metrics were calculated:
- **Accuracy:** Overall proportion of correct predictions.
- **Sensitivity (Recall):** Proportion of actual lesion-positive images correctly identified.
- **Specificity:** Proportion of actual lesion-negative images correctly identified.
- **Precision:** Proportion of predicted positive images that actually contain an annotated lesion.
- **F1 Score:** Harmonic mean of precision and recall.
- **ROC AUC:** Ability to distinguish between positive and negative classes across classification thresholds.

### Test Results

| Metric | Baseline ResNet-50 | ResNet-50 + Spatial Attention |
|---|---:|---:|
| Accuracy | 91.10% | 90.20% |
| Sensitivity | 91.86% | 93.00% |
| Specificity | 90.00% | 86.11% |
| Precision | 93.04% | 90.69% |
| F1 Score | 92.45% | 91.83% |
| ROC AUC | 96.34% | 96.87% |

### Confusion Matrices

**Baseline ResNet-50**

| | Predicted Negative | Predicted Positive |
|---|---:|---:|
| Actual Negative | 486 | 54 |
| Actual Positive | 64 | 722 |

**ResNet-50 + Spatial Attention**

| | Predicted Negative | Predicted Positive |
|---|---:|---:|
| Actual Negative | 465 | 75 |
| Actual Positive | 55 | 731 |

## Results and Discussion

The spatial attention model achieved higher sensitivity and ROC AUC than the baseline ResNet-50.

The attention model correctly identified 731 lesion-positive images, compared with 722 for the baseline. It also produced fewer false negatives (55 versus 64), indicating that it missed fewer annotated lesions.

However, this improvement came with a tradeoff. The attention model generated 75 false positives, compared with 54 for the baseline. Consequently, the baseline achieved higher accuracy, specificity, precision, and F1 score.

These results suggest that spatial attention may help the model prioritize lesion-positive predictions, but it did not produce an overall improvement across all evaluation metrics.

The ROC AUC improvement was relatively small, increasing from 96.34% to 96.87%. Further experiments would be needed to determine whether this difference is consistent across multiple training runs.

## Limitations and Future Work

Several limitations should be considered when interpreting these findings:

- **Overfitting:** Training accuracy was substantially higher than validation accuracy, suggesting that both models may be overfitting.
- **Single experiment:** Results are from one training run per architecture. Additional random seeds would help establish whether the observed differences are consistent.
- **Dataset size:** The relatively small training set may limit the ability of a large pretrained architecture to generalize.
- **Annotation limitations:** A negative label indicates that no annotated lesion was identified in the crop, not necessarily that the crop is free of pathology.
- **Classification scope:** This project evaluates extracted image crops rather than detecting lesions throughout an entire CT scan.
- **Patient-level independence:** Patient-level separation between the dataset splits should be verified before claiming that the evaluation is free of patient leakage.

Future work could investigate additional attention configurations, threshold selection using validation data, data augmentation, and repeated experiments with different random seeds.

## Repository Structure

The repository is organized to separate implementation, experiment configuration, and generated outputs.

```text
DS677-Medical-Imaging-Project/
│
├── deeplesion_experiment.py
├── train_baseline.slurm
├── README.md
│
├── checkpoints/
│   ├── resnet50_baseline_best.pth
│   └── resnet50_attention_best.pth
│
├── plots/
│   ├── training_curves
│   ├── confusion_matrices
│   ├── roc_curves
│   └── metrics_comparison
│
├── logs/
│   ├── Slurm output logs
│   └── Slurm error logs
│
└── experiments/
    └── wulver/
```

Generated datasets and model checkpoints may be excluded from GitHub when they are too large to store in the repository.

