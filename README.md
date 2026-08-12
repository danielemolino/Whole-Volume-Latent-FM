<div align="center">

# Whole-Volume Latent FM

### Compositional Cross-Modality Translation via Whole-Volume Multitask Latent Flow Matching

<p>
  <a href="#"><img src="https://img.shields.io/badge/SASHIMI-2026-0b7285?style=for-the-badge&labelColor=1a1a1a" alt="SASHIMI 2026"></a>
  <a href="https://arxiv.org/abs/2608.08135"><img src="https://img.shields.io/badge/arXiv-2608.08135-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white&labelColor=1a1a1a" alt="arXiv"></a>
  <a href="#"><img src="https://img.shields.io/badge/PyTorch-2.1-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white&labelColor=1a1a1a" alt="PyTorch"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2ea44f?style=for-the-badge&labelColor=1a1a1a" alt="License"></a>
</p>

**Daniele Molino**<sup>1</sup> · **Alessio Zoboli**<sup>1</sup> · **Camillo Maria Caruso**<sup>1</sup> · **Valerio Guarrasi**<sup>3</sup> · **Paolo Soda**<sup>1,2</sup>

<sub><sup>1</sup> Università Campus Bio-Medico di Roma &nbsp;·&nbsp; <sup>2</sup> Umeå University &nbsp;·&nbsp; <sup>3</sup> UniCamillus</sub>

<p>
  <a href="https://arxiv.org/abs/2608.08135"><b>Paper</b></a> &nbsp;·&nbsp;
  <a href="#-method"><b>Method</b></a> &nbsp;·&nbsp;
  <a href="#-what-joint-training-unlocks"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="#-supported-tasks"><b>Tasks</b></a> &nbsp;·&nbsp;
  <a href="#-quickstart"><b>Quickstart</b></a> &nbsp;·&nbsp;
  <a href="#-citation"><b>Citation</b></a>
</p>

**One flow-matching model. Whole volumes, not patches. Every translation task at once.**

</div>

---

![method](assets/method.jpg)

## 🧠 Method

Cross-modality translation is stuck on two coupled habits: models work on 2D slices or 3D patches instead of whole volumes, and each translation task gets its own network. Both come from the same root cause — without a strong volumetric prior, a generative model has to learn *how medical volumes look* and *how to map between modalities* at the same time, which is ill-posed given how scarce paired data is.

We decouple the two.

**Stage 1 — latent compression.** A frozen 3D VAE, pretrained on over 55,000 CT and MRI volumes, maps whole scans into a compact latent space. The volumetric prior comes for free, and full-volume processing becomes computationally tractable.

**Stage 2 — latent translation.** Translation reduces to a conditional **flow-matching** problem in that latent space. A target-modality token conditions the model, so a single network covers every task — and supports *compositional* inference by chaining translation steps.

A resolution-aware bucketed sampling strategy keeps each volume at its native anatomical scale, with no resampling to a common voxel grid.

---

## 📈 What Joint Training Unlocks

| | |
| --- | --- |
| **Whole volumes > patches** | Whole-volume processing outperforms its patch-based counterpart across all tasks — global anatomical context measurably helps. |
| **One model instead of N** | The multitask model matches task-specific baselines while replacing a separate network per task. |
| **Zero-shot to unseen anatomy** | Generalizes to anatomical regions never seen in training, within 0.15 SSIM of the fully supervised model. |
| **Compositional translation** | Translates along modality/dataset paths that were never directly supervised. |

The last two are the point: they are structurally inaccessible to task-specific models, and they only emerge from joint training over a shared representation.

---

## 🗂 Supported Tasks

| Benchmark | Translation | Districts / pairs |
| --- | --- | --- |
| **SynthRAD Task 1** | MR → CT | brain · pelvis · head & neck · abdomen · thorax |
| **SynthRAD Task 2** | CBCT → CT | brain · pelvis · head & neck · thorax |
| **BraTS** | MRI → MRI | t1n ↔ t1c · t1n ↔ t2w · t2w ↔ t2f |

Tasks are selected at runtime through `--dataset_tasks`, not through per-task config files. The same script runs a single task or joint multitask training — pass one tuple or several.

---

## 🚀 Quickstart

### Environment

Python 3.11 · PyTorch 2.1 · MONAI 1.4

```bash
pip install -r requirements.txt
```

### 1. Latent extraction

Preprocessing and latent extraction share a single entrypoint, `scripts/encoder_VAE_dataset_eval.py`, parameterised by task family.

<details>
<summary><b>SynthRAD MR → CT</b></summary>

```bash
python scripts/encoder_VAE_dataset_eval.py \
  --task-family synthrad_mr_ct \
  --dataset-root /path/to/synthrad/task1/brain \
  --preprocessed-dir ./preprocessed_samples/vae_preproc_brain \
  --latents-dir ./latents/vae_latents_brain
```

</details>

<details>
<summary><b>SynthRAD CBCT → CT</b></summary>

```bash
python scripts/encoder_VAE_dataset_eval.py \
  --task-family synthrad_cbct_ct \
  --dataset-root /path/to/synthrad/task2/brain \
  --preprocessed-dir ./preprocessed_samples/vae_preproc_brain_cbct \
  --latents-dir ./latents/vae_latents_brain_cbct
```

</details>

<details>
<summary><b>BraTS</b></summary>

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

</details>

### 2. Training

**Single task**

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

**Multitask** — just extend the list:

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

### 3. Inference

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

Predictions are written to `predictions/models/<model_name>/<dataset_label>/<task_name>/`.

Metrics can be aggregated with `scripts/get_metrics.py`.

---

## 📁 Repository Layout

```
configs/                 experiment and environment configs
scripts/                 preprocessing, training, inference, evaluation
modified_maisi_unet/     local modifications of the MAISI-style UNet components
assets/                  figures
```

| Script | Role |
| --- | --- |
| `scripts/encoder_VAE_dataset_eval.py` | Preprocessing + latent extraction for all task families |
| `scripts/diff_model_train_multitask.py` | Trainer, single-task and multitask |
| `scripts/diff_model_infer_multitask.py` | Inference and evaluation |
| `scripts/get_metrics.py` | Metric aggregation |

Datasets, latents, checkpoints and predictions live outside version control. The pipeline expects them under:

```
preprocessed_samples/vae_preproc_<region>[_cbct]
latents/vae_latents_<region>[_cbct]
```

---

## ⚙️ Configuration

| File | Purpose |
| --- | --- |
| `configs/config_maisi_translation.json` | Model definition |
| `configs/config_maisi_diff_model.json` | Flow-matching model hyperparameters |
| `configs/environment_maisi_diff_model_train.json` | Paths and output dirs for training |
| `configs/environment_maisi_diff_model_eval.json` | Paths and output dirs for evaluation |

In practice you only edit the two `environment_*` files. The fields that matter:

`data_base_dir_2023` · `data_base_dir_2025` · `data_base_dir_BraTS` · `embedding_base_dir_all` · `preprocessed_base_dir` · `model_dir` · `trained_autoencoder_path` · `existing_ckpt_filepath`

---

## 🧩 Pretrained Components

The 3D VAE weights are not redistributed here. Download the pretrained autoencoder from the [MAISI ecosystem](https://github.com/Project-MONAI/tutorials/tree/main/generation/maisi) and point `trained_autoencoder_path` to the checkpoint in your environment JSON.

---

## 📝 Citation

```bibtex
@inproceedings{molino2026compositional,
  title     = {Compositional Cross-Modality Translation via Whole-Volume Multitask Latent Flow Matching},
  author    = {Molino, Daniele and Zoboli, Alessio and Caruso, Camillo Maria and Guarrasi, Valerio and Soda, Paolo},
  booktitle = {Simulation and Synthesis in Medical Imaging (SASHIMI), MICCAI Workshop},
  year      = {2026}
}
```

---

## 🙏 Acknowledgements

Built on the generative components released by the **MAISI** and **MONAI** teams — [MAISI tutorials](https://github.com/Project-MONAI/tutorials/tree/main/generation/maisi).

## 📬 Contact

**Daniele Molino** — [daniele.molino@unicampus.it](mailto:daniele.molino@unicampus.it)
