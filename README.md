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
