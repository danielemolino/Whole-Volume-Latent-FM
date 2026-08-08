# Whole-Volume Latent FM

Whole-body volumetric translation in latent space with a single diffusion model across multiple tasks and anatomical districts.

This repository contains the codebase behind our SASHIMI paper on whole-volume latent foundation models for medical image translation. The core setup trains one model across heterogeneous translation tasks, with support for single-task runs when needed.

## Method

The method figure is available here:

- [Method Figure (PDF)](assets/method.pdf)

Once `assets/method.pdf` is added to the GitHub release, this section will point to the final public diagram used in the paper.

## Model Overview

The pipeline is built around three components:

- A volumetric autoencoder that compresses 3D scans into latent tensors.
- A conditional 3D diffusion model trained in latent space.
- A multitask routing scheme that supports multiple anatomical districts and modality pairs within the same training framework.

The current codebase supports:

- SynthRAD MRI -> CT
- BraTS MRI -> MRI
- SynthRAD CBCT -> CT

The main multitask implementation is in:

- [`scripts/diff_model_train_multitask.py`](scripts/diff_model_train_multitask.py)
- [`scripts/diff_model_infer_multitask.py`](scripts/diff_model_infer_multitask.py)

## Repository Layout

```text
configs/                 experiment and environment configs
scripts/                 preprocessing, training, inference, evaluation
modified_maisi_unet/     local modifications of the MAISI-style UNet components
```

The most relevant scripts are:

- `scripts/encoder_VAE_dataset_eval.py`
  unified preprocessing + latent extraction entrypoint for SynthRAD MRI -> CT, BraTS MRI, and SynthRAD CBCT -> CT.
- `scripts/diff_model_train_multitask.py`
  main trainer for multitask and single-task training.
- `scripts/diff_model_infer_multitask.py`
  main inference script for multitask and single-task evaluation.
- `scripts/get_metrics.py`
  utility script for metric aggregation.

## Supported Tasks

### SynthRAD Task1

- `('brain', 'mr', 'ct')`
- `('pelvis', 'mr', 'ct')`
- `('headneck', 'mr', 'ct')`
- `('abdomen', 'mr', 'ct')`
- `('thorax', 'mr', 'ct')`

### BraTS

Examples already supported in the codebase:

- `('brats', 't1n', 't1c')`
- `('brats', 't1c', 't1n')`
- `('brats', 't1n', 't2w')`
- `('brats', 't2w', 't1n')`
- `('brats', 't2w', 't2f')`
- `('brats', 't2f', 't2w')`

### SynthRAD Task2

- `('brain', 'cbct', 'ct')`
- `('pelvis', 'cbct', 'ct')`
- `('headneck', 'cbct', 'ct')`
- `('thorax', 'cbct', 'ct')`

## Environment

The project was developed around:

- Python 3.11
- PyTorch 2.1
- MONAI 1.4

Install dependencies with:

```bash
pip install -r requirements.txt
```

Note:
- `requirements.txt` is intentionally minimal and targets the public multitask translation pipeline described in this README.

## Data Preparation

The repository expects preprocessed volumes and latent tensors to be stored outside version control.

Typical local folders used by the pipeline are:

- `preprocessed_samples/vae_preproc_<region>`
- `preprocessed_samples/vae_preproc_<region>_cbct`
- `latents/vae_latents_<region>`
- `latents/vae_latents_<region>_cbct`

### Latent Extraction

Examples:

```bash
python scripts/encoder_VAE_dataset_eval.py \
  --help
```

SynthRAD MRI -> CT:

```bash
python scripts/encoder_VAE_dataset_eval.py \
  --task-family synthrad_mr_ct \
  --dataset-root /path/to/synthrad/task1/brain \
  --preprocessed-dir ./preprocessed_samples/vae_preproc_brain \
  --latents-dir ./latents/vae_latents_brain
```

BraTS:

```bash
python scripts/encoder_VAE_dataset_eval.py \
  --task-family brats_mri \
  --dataset-root /path/to/brats \
  --preprocessed-dir ./preprocessed_samples/vae_preproc_brats \
  --latents-dir ./latents/vae_latents_brats \
  --target-size 256 256 256 \
  --percentile 99.5 \
  --ignore-zeros
```

SynthRAD CBCT -> CT:

```bash
python scripts/encoder_VAE_dataset_eval.py \
  --task-family synthrad_cbct_ct \
  --dataset-root /path/to/synthrad/task2/brain \
  --preprocessed-dir ./preprocessed_samples/vae_preproc_brain_cbct \
  --latents-dir ./latents/vae_latents_brain_cbct
```

## Training

The main trainer accepts a list of tasks through `--dataset_tasks`, so the same script can run either:

- a single task, or
- a joint multitask training setup

### Single-task Example

```bash
python scripts/diff_model_train_multitask.py \
  --model_def ./configs/config_maisi_translation.json \
  --model_config ./configs/config_maisi_diff_model.json \
  --env_config ./configs/environment_maisi_diff_model_train.json \
  --num_gpus 1 \
  --split_mode kfold \
  --holdout_center A \
  --dataset_tasks "[('brain','cbct','ct')]"
```

### Multitask Example

```bash
python scripts/diff_model_train_multitask.py \
  --model_def ./configs/config_maisi_translation.json \
  --model_config ./configs/config_maisi_diff_model.json \
  --env_config ./configs/environment_maisi_diff_model_train.json \
  --num_gpus 1 \
  --split_mode kfold \
  --holdout_center A \
  --dataset_tasks "[('brain','mr','ct'),('pelvis','mr','ct'),('headneck','mr','ct'),('abdomen','mr','ct'),('thorax','mr','ct')]"
```

BraTS example:

```bash
python scripts/diff_model_train_multitask.py \
  --model_def ./configs/config_maisi_translation.json \
  --model_config ./configs/config_maisi_diff_model.json \
  --env_config ./configs/environment_maisi_diff_model_train.json \
  --num_gpus 1 \
  --split_mode kfold \
  --holdout_center A \
  --dataset_tasks "[('brats','t1n','t1c'),('brats','t2w','t2f')]"
```

## Inference

Inference uses the same task specification interface:

```bash
python scripts/diff_model_infer_multitask.py \
  --model_def ./configs/config_maisi_translation.json \
  --model_config ./configs/config_maisi_diff_model.json \
  --env_config ./configs/environment_maisi_diff_model_eval.json \
  --num_gpus 1 \
  --model_dir ./models/train_cbct_brain \
  --use_best_ssim_unet \
  --split_mode kfold \
  --holdout_center A \
  --dataset_tasks "[('brain','cbct','ct')]"
```

Predictions are typically written under:

```text
predictions/models/<model_name>/<dataset_label>/<task_name>/
```

## Configuration

The public release keeps only the minimal configuration set:

- [`configs/config_maisi_translation.json`](configs/config_maisi_translation.json)
- [`configs/config_maisi_diff_model.json`](configs/config_maisi_diff_model.json)
- [`configs/environment_maisi_diff_model_train.json`](configs/environment_maisi_diff_model_train.json)
- [`configs/environment_maisi_diff_model_eval.json`](configs/environment_maisi_diff_model_eval.json)

The intended workflow is to edit `environment_maisi_diff_model_train.json` and `environment_maisi_diff_model_eval.json` depending on the dataset locations and output model directory you want to use.

Typical fields to adapt are:

- `data_base_dir_2023`
- `data_base_dir_2025`
- `data_base_dir_BraTS`
- `embedding_base_dir_all`
- `preprocessed_base_dir`
- `model_dir`
- `trained_autoencoder_path`
- `existing_ckpt_filepath`

The selected task is controlled at runtime through `--dataset_tasks`, not through separate per-task config files.

## Pretrained Components

The autoencoder weights are not redistributed in this repository.

For the public release, the intended setup is to download the pretrained autoencoder from the MAISI ecosystem and point:

- `trained_autoencoder_path`

to the corresponding checkpoint in the environment JSON.

We gratefully acknowledge the MAISI and MONAI teams for releasing the underlying generative components that made this work possible.

## Notes

- This is a research codebase. Several scripts reflect intermediate experimental branches kept for reproducibility.
- Large assets such as datasets, latents, checkpoints, predictions, and Slurm logs are intentionally not part of the GitHub-facing code release.
- For a clean public release, the main path to follow is:
  latent extraction -> multitask training -> multitask inference
- The intended public VAE entrypoint is `scripts/encoder_VAE_dataset_eval.py`.

## Citation

If you use this repository, please cite the corresponding SASHIMI paper. A BibTeX entry can be added here once the final citation block is fixed for the public release.
