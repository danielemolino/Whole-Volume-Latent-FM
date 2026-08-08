# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import argparse
import ast
import logging
import os
import random
from datetime import datetime
import sys
import math
import json
sys.path.append('scripts')
sys.path.append('./')

import nibabel as nib
import numpy as np
import torch
import torch.distributed as dist
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from monai.inferers.inferer import SlidingWindowInferer
from monai.networks.schedulers import RFlowScheduler
from monai.utils import set_determinism
from pathlib import Path
import re

from scripts.diff_model_setting import initialize_distributed, load_config, setup_logging
from scripts.sample import ReconModel, check_input
from scripts.utils import define_instance, dynamic_infer
from scipy.ndimage import zoom
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import copy
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    CropForegroundd,
    Orientationd,
    SpatialCrop,
    Invertd,
    SaveImage
)
from monai.transforms.utils import generate_spatial_bounding_box
from monai.data import MetaTensor

from diff_model_train_BraTS import collect_ct_mri_pairs, split_dataset

from nibabel.orientations import aff2axcodes

CT_WINDOW = dict(a_min=-1024.0, a_max=3000.0, b_min=0.0, b_max=1.0, clip=True)
PET_SUV_WINDOW = dict(a_min=0.0, a_max=20.0, b_min=0.0, b_max=1.0, clip=True)

BODY_REGIONS = ["brain", "headneck", "pelvis", "abdomen", "thorax", "brats", "ct2pet"]
REGION_TO_DATASET = {
    "brain": "2023",
    "pelvis": "2023",
    "headneck": "2025",
    "abdomen": "2025",
    "thorax": "2025",
    "brats": "brats",
    "ct2pet": "ct2pet",
}

REGION_SPACING = {
    "brain": (1.0, 1.0, 1.0),
    "headneck": (1.0, 1.0, 3.0),
    "pelvis": (1.0, 1.0, 2.5),
    "abdomen": (1.0, 1.0, 3.0),
    "thorax": (1.0, 1.0, 3.0),
    "brats": (1.0, 1.0, 1.0),
    "ct2pet": (1.0, 1.0, 1.0),
}

print('REGION SPACING:', REGION_SPACING)

MODALITY_TO_ID = {
    "ct": 1,
    "mr": 2,
    "cbct": 8,
    "t1n": 3,
    "t1c": 4,
    "t2f": 5,
    "t2w": 6,
    "pet": 7,
}

'''MODALITY_TO_ID = {
    "ct": 1,
    "mr": 1,
    "t1n": 1,
    "t1c": 1,
    "t2f": 1,
    "t2w": 1,
    "pet": 1,
}'''

def normalize_region_name(region: str) -> str:
    key = region.strip().lower()
    aliases = {
        "brain": "brain",
        "headneck": "headneck",
        "pelvis": "pelvis",
        "abdomen": "abdomen",
        "thorax": "thorax",
        "brats": "brats",
        "ct2pet": "ct2pet",
    }
    if key not in aliases:
        raise ValueError(f"Unknown region '{region}'. Supported: {BODY_REGIONS}")
    return aliases[key]


def is_cbct_task(mod_in: str, mod_out: str) -> bool:
    return str(mod_in).strip().lower() == "cbct" and str(mod_out).strip().lower() == "ct"


def storage_suffix_for_task(mod_in: str, mod_out: str) -> str:
    return "_cbct" if is_cbct_task(mod_in, mod_out) else ""


def resolve_embedding_region_dir(base_dir: str | Path, region: str, mod_in: str, mod_out: str) -> Path:
    suffix = storage_suffix_for_task(mod_in, mod_out)
    return Path(base_dir) / f"vae_latents_{region}{suffix}"


def resolve_preprocessed_region_dir(base_dir: str | Path, region: str, mod_in: str, mod_out: str) -> Path:
    suffix = storage_suffix_for_task(mod_in, mod_out)
    return Path(base_dir) / f"vae_preproc_{region}{suffix}"


def parse_dataset_tasks(raw: str) -> list[tuple[str, str, str]]:
    try:
        parsed = ast.literal_eval(raw)
    except Exception as exc:
        raise ValueError(
            "Invalid --dataset_tasks format. Expected e.g. "
            "\"[('Brain','mr','ct'), ('BraTS','t1n','t1c')]\""
        ) from exc
    if not isinstance(parsed, (list, tuple)):
        raise ValueError("--dataset_tasks must be a list/tuple of 3-item tuples.")
    out: list[tuple[str, str, str]] = []
    for item in parsed:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise ValueError(f"Invalid task item {item}. Expected (region, mod_in, mod_out).")
        out.append(
            (
                normalize_region_name(str(item[0])),
                str(item[1]).strip().lower(),
                str(item[2]).strip().lower(),
            )
        )
    if not out:
        raise ValueError("No tasks found in --dataset_tasks.")
    return out


def _resolve_roots_for_region(
    args: argparse.Namespace,
    region: str,
    mod_in: str,
    mod_out: str,
) -> tuple[Path, Path]:
    ds_tag = REGION_TO_DATASET.get(region, "2025").lower()
    if ds_tag == "2023":
        base = Path(args.data_base_dir_2023)
    elif ds_tag == "2025":
        base = Path(args.data_base_dir_2025)
    elif ds_tag == "brats":
        base = Path(args.data_base_dir_BraTS)
    elif ds_tag == "ct2pet":
        base = Path(args.data_base_dir if getattr(args, "data_base_dir", None) else args.data_base_dir_BraTS)
    else:
        raise ValueError(f"Unsupported dataset tag '{ds_tag}' for region '{region}'.")

    data_root = resolve_preprocessed_region_dir(base, region, mod_in, mod_out)
    emb_root = resolve_embedding_region_dir(args.embedding_base_dir_all, region, mod_in, mod_out)
    return data_root, emb_root


def region_spacing(path: str) -> list[float]:
    region = infer_region_from_path(path)
    return list(REGION_SPACING[region])


def _save_and_log(metrics_list: list[dict], name: str, output_dir):
        if not metrics_list:
            return None
        metrics_path = Path(output_dir) / f"{name}.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics_list, f, indent=2)
        keys = [k for k in metrics_list[0] if k != "case"]
        avg = {k: float(np.mean([m[k] for m in metrics_list])) for k in keys}
        print(f"Average {name} -> {avg}")
        return avg


def infer_region_from_path(path: str) -> str:
    lower = path.lower()
    for region in BODY_REGIONS:
        if (
            f"vae_latents_{region}" in lower
            or f"vae_preproc_{region}" in lower
            or f"preproc_{region}" in lower
            or f"{region}_bucketed" in lower
            or f"/{region}/" in lower
            or f"_{region}_" in lower
        ):
            return region
    raise ValueError(f"Unable to infer region from path: {path}")


def region_onehot(path: str) -> list[int]:
    region = infer_region_from_path(path)
    return [1 if r == region else 0 for r in BODY_REGIONS]


def _infer_center_from_case_id(case_id: str, dataset_tag: str) -> str | None:
    idx = 2 if dataset_tag == "2023" else 3
    if len(case_id) <= idx:
        return None
    center = case_id[idx].upper()
    return center if center in ("A", "B", "C") else None


def _infer_dataset_tag(path: str | Path) -> str:
    try:
        region = infer_region_from_path(str(path))
        return REGION_TO_DATASET.get(region, "2025")
    except Exception:
        return "2025"


def split_dataset_loco(
    directories: list[str],
    holdout_center: str,
    val_ratio: float = 0.1,
    logger: logging.Logger | None = None,
):
    holdout_center = holdout_center.upper()
    if holdout_center not in ("A", "B", "C"):
        raise ValueError("holdout_center must be one of: A, B, C.")
    dev = []
    test = []
    for folder in directories:
        case_id = Path(folder).name
        dataset_tag = _infer_dataset_tag(folder)
        center = _infer_center_from_case_id(case_id, dataset_tag)
        if center is None:
            if logger:
                logger.warning(f"Unable to infer center for case '{case_id}', keeping in dev.")
            dev.append(folder)
            continue
        if center == holdout_center:
            test.append(folder)
        else:
            dev.append(folder)
    val_count = int(len(dev) * val_ratio)
    val_count = min(val_count, 5)
    if len(dev) > 0 and val_count == 0:
        val_count = 1
    val = dev[:val_count]
    train = dev[val_count:]
    return train, val, test

    
def override_unet_weights(
    unet: torch.nn.Module,
    override_path: Path,
    device: torch.device,
    logger: logging.Logger,
) -> None:
    if not override_path.exists():
        raise FileNotFoundError(f"UNet override weights not found: {override_path}")
    override_ckpt = torch.load(str(override_path), map_location=device, weights_only=False)
    if isinstance(override_ckpt, dict) and "unet_state_dict" in override_ckpt:
        override_state = override_ckpt["unet_state_dict"]
    else:
        override_state = override_ckpt
    unet.load_state_dict(override_state, strict=True)
    logger.info(f"UNet weights overridden from {override_path}.")


def load_filenames(data_list_path: str) -> list:
    """
    Load filenames from the JSON data list.

    Args:
        data_list_path (str): Path to the JSON data list file.

    Returns:
        list: List of filenames.
    """
    with open(data_list_path, "r") as file:
        json_data = json.load(file)
        filenames_raw = json_data["validation"] if "validation" in json_data else json_data["training"]
    return [_item["image"] for _item in filenames_raw]


def set_random_seed(seed: int) -> int:
    """
    Set random seed for reproducibility.

    Args:
        seed (int): Random seed.

    Returns:
        int: Set random seed.
    """
    random_seed = random.randint(0, 99999) if seed is None else seed
    set_determinism(random_seed)
    return random_seed


def _load_npy(path):
    return torch.tensor(np.load(path), dtype=torch.float32)


def compute_metrics(gt: torch.Tensor, pred: torch.Tensor) -> dict:
    gt_np = gt.squeeze().cpu().numpy().astype(np.float32)
    pred_np = pred.squeeze().cpu().numpy().astype(np.float32)
    var = float(np.var(gt_np))
    mse = float(np.mean((gt_np - pred_np) ** 2))
    nmse = float(mse / var) if var > 0 else float("inf")
    psnr = float(peak_signal_noise_ratio(gt_np, pred_np, data_range=1.0))
    ssim = float(structural_similarity(gt_np, pred_np, data_range=1.0))
    return {"psnr": psnr, "ssim": ssim, "nmse": nmse}


def normalized_mean_squared_error(gt, pred):
    mse = np.mean((gt - pred) ** 2)
    var = np.var(gt)
    if var == 0:
        return 0
    return mse / var

def load_latent_nifti(path: str, device: torch.device) -> torch.Tensor:
    """
    Load a latent saved as NIfTI (H, W, D, C) and return tensor shape [1, C, H, W, D].
    """
    img = nib.load(path)
    data = img.get_fdata().astype(np.float32)
    if data.ndim != 4:
        raise ValueError(f"Expected latent with 4 dims, got shape {data.shape} at {path}")
    tensor = torch.from_numpy(np.transpose(data, (3, 0, 1, 2)))  # -> [C, H, W, D]
    return tensor.unsqueeze(0).to(device=device, dtype=torch.float32)


def load_models(
    args: argparse.Namespace,
    device: torch.device,
    logger: logging.Logger,
    mod_in: str,
    mod_out: str,
) -> tuple:
    """
    Load the autoencoder and UNet models.

    Args:
        args (argparse.Namespace): Configuration arguments.
        device (torch.device): Device to load models on.
        logger (logging.Logger): Logger for logging information.

    Returns:
        tuple: Loaded autoencoder, UNet model, and scale factor.
    """
    autoencoder = define_instance(args, "autoencoder_def").to(device)
    try:
        checkpoint_autoencoder = torch.load(args.trained_autoencoder_path, weights_only=True)
        autoencoder.load_state_dict(checkpoint_autoencoder)
    except Exception:
        logger.error("The trained_autoencoder_path does not exist!")

    unet = define_instance(args, "diffusion_unet_def").to(device)
    checkpoint = torch.load(f"{args.model_dir}/{args.model_filename}", map_location=device, weights_only=False)
    # prefer EMA weights if present
    state_key = "unet_ema_state_dict" if "EMA" in args.model_dir else "unet_state_dict"
    
    unet.load_state_dict(checkpoint[state_key], strict=True)
    logger.info(f"checkpoints {args.model_dir}/{args.model_filename} loaded (state={state_key}).")

    sf_by_mod = checkpoint.get("scale_factor_by_modality")
    if isinstance(sf_by_mod, dict):
        scale_factor_out = sf_by_mod.get(str(mod_out).lower())
        scale_factor_in = sf_by_mod.get(str(mod_in).lower())
    else:
        scale_factor_out = None
        scale_factor_in = None

    # Prefer modality-specific keys saved by diff_model_train_BraTS.
    # Keep backward compatibility with older generic keys.
    if scale_factor_out is None:
        scale_factor_out = checkpoint.get(f"scale_factor_{mod_out}")
    if scale_factor_in is None:
        scale_factor_in = checkpoint.get(f"scale_factor_{mod_in}")
    if scale_factor_out is None:
        scale_factor_out = checkpoint.get("scale_factor")
    if scale_factor_in is None:
        scale_factor_in = checkpoint.get("scale_factor_mri", scale_factor_out)
    if scale_factor_out is None or scale_factor_in is None:
        m = re.search(r"([a-z0-9]+)_to_([a-z0-9]+)$", Path(args.model_dir).name.lower())
        if scale_factor_in is None:
            scale_factor_in = scale_factor_in or checkpoint.get(f"scale_factor_{m.group(1)}")
        if scale_factor_out is None:
            scale_factor_out = scale_factor_out or checkpoint.get(f"scale_factor_{m.group(2)}")
    if scale_factor_out is None or scale_factor_in is None:
        raise KeyError(
            f"Checkpoint missing scale factors. Tried keys: "
            f"'scale_factor_{mod_out}', 'scale_factor_{mod_in}', 'scale_factor', 'scale_factor_mri'."
        )

    def _as_tensor(value: torch.Tensor | float | int) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value.to(device=device, dtype=torch.float32)
        return torch.tensor(value, dtype=torch.float32, device=device)

    scale_factor_out = _as_tensor(scale_factor_out)
    scale_factor_in = _as_tensor(scale_factor_in)

    scale_factors = {mod_out: scale_factor_out, mod_in: scale_factor_in}
    logger.info(
        f"scale_factors -> {mod_out}={scale_factor_out.item():.6f}, {mod_in}={scale_factor_in.item():.6f}."
    )

    return autoencoder, unet, scale_factors

def run_inference(
    args: argparse.Namespace,
    device: torch.device,
    autoencoder: torch.nn.Module,
    unet: torch.nn.Module,
    mod_in: str,
    mod_out: str,
    scale_factors: dict[str, torch.Tensor],
    divisor: int,
    logger: logging.Logger,
    mri_latents: torch.Tensor,
    decoder_sliding_window: bool = False,
    decoder_roi_size: tuple[int, int, int] = (80, 80, 80),
    decoder_overlap: float = 0.4,
    region_tensor = None,
    spacing_tensor = None,
    modality_tensor = None
) -> np.ndarray:
    """
    Run the inference to generate synthetic images.

    Args:
        args (argparse.Namespace): Configuration arguments.
        device (torch.device): Device to run inference on.
        autoencoder (torch.nn.Module): Autoencoder model.
        unet (torch.nn.Module): UNet model.
        scale_factors (dict[str, torch.Tensor]): Scale factors for CT and MRI latents.
        modality_tensor (torch.Tensor): Modality tensor.
        divisor (int): Divisor for downsample level.
        logger (logging.Logger): Logger for logging information.
        mri_latents (torch.Tensor): Conditioning MRI latents.

    Returns:
        np.ndarray: Generated synthetic image data.
    """
    noise = torch.randn_like(mri_latents, device=device)
    conditioned_latents = mri_latents * scale_factors[mod_in]

    image = noise
    logger.info(f"noise: {noise.device}, {noise.dtype}, {type(noise)}")

    noise_scheduler = define_instance(args, "noise_scheduler")
    if isinstance(noise_scheduler, RFlowScheduler):
        noise_scheduler.set_timesteps(
            num_inference_steps=args.diffusion_unet_inference["num_inference_steps"],
            input_img_size_numel=torch.prod(torch.tensor(noise.shape[2:])),
        )
    else:
        noise_scheduler.set_timesteps(num_inference_steps=args.diffusion_unet_inference["num_inference_steps"])

    recon_model = ReconModel(autoencoder=autoencoder, scale_factor=scale_factors[mod_out]).to(device)
    autoencoder.eval()
    unet.eval()

    all_timesteps = noise_scheduler.timesteps
    all_next_timesteps = torch.cat((all_timesteps[1:], torch.tensor([0], dtype=all_timesteps.dtype)))
    progress_bar = tqdm(
        zip(all_timesteps, all_next_timesteps),
        total=min(len(all_timesteps), len(all_next_timesteps)),
    )

    with torch.amp.autocast("cuda", enabled=True):
        for t, next_t in progress_bar:
            
            combined_latent = torch.cat([conditioned_latents, image], dim=1)  # shape -> [B, 8, 64, 64, 64]

            unet_inputs = {
                "x": combined_latent,
                "timesteps": torch.tensor((t,), device=device),
            }

            if region_tensor is not None:
                unet_inputs["region_tensor"] = region_tensor
            
            if spacing_tensor is not None:
                unet_inputs["spacing_tensor"] = spacing_tensor

            if modality_tensor is not None:
                unet_inputs["class_labels"] = modality_tensor
            
            model_output = unet(
                **unet_inputs
            )
            
            if not isinstance(noise_scheduler, RFlowScheduler):
                image, _ = noise_scheduler.step(model_output, t, image) 
            else:
                image, _ = noise_scheduler.step(model_output, t, image, next_t) 

        amp_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        with torch.inference_mode(), amp_ctx:
            if decoder_sliding_window:
                inferer = SlidingWindowInferer(
                    roi_size=decoder_roi_size,
                    sw_batch_size=1,
                    progress=True,
                    mode="gaussian",
                    overlap=decoder_overlap,
                    sw_device=device,
                    device=device,
                )
                decoded = dynamic_infer(inferer, recon_model, image)
            else:
                decoded = autoencoder.decode_stage_2_outputs(image / scale_factors[mod_out])

        decoded = decoded.squeeze(0).float().cpu()
        decoded = decoded.clamp(0.0, 1.0)
        return decoded


@torch.inference_mode()
def diff_model_infer(
    env_config_path: str,
    model_config_path: str,
    model_def_path: str,
    num_gpus: int,
    decoder_sw: bool = False,
    override_data_base_dir: str | None = None,
    override_embedding_base_dir: str | None = None,
    override_model_dir: str | None = None,
    use_best_ssim_unet: bool = False,
    minus_1000: bool = False,
    split_mode: str = "kfold",
    holdout_center: str = "A",
    dataset_tasks: str | None = None,
) -> None:
    """
    Main function to run the diffusion model inference.

    Args:
        env_config_path (str): Path to the environment configuration file.
        model_config_path (str): Path to the model configuration file.
        model_def_path (str): Path to the model definition file.
    """
    args = load_config(env_config_path, model_config_path, model_def_path)
    # apply CLI overrides
    if override_data_base_dir:
        args.data_base_dir = override_data_base_dir
    if override_embedding_base_dir:
        args.embedding_base_dir = override_embedding_base_dir
    if override_model_dir:
        args.model_dir = override_model_dir
    if not getattr(args, "output_dir", None):
        args.output_dir = "./predictions"
    local_rank, world_size, device = initialize_distributed(num_gpus)
    
    logger = setup_logging("inference")
    random_seed = set_random_seed(
        args.diffusion_unet_inference["random_seed"] + local_rank
        if args.diffusion_unet_inference["random_seed"]
        else None
    )
    logger.info(f"Using {device} of {world_size} with random seed: {random_seed}")

    if dataset_tasks:
        task_specs = parse_dataset_tasks(dataset_tasks)
    else:
        raise ValueError(
            "dataset_tasks is required. Pass e.g. "
            "--dataset_tasks \"[('Brain','mr','ct'), ('BraTS','t1n','t1c')]\""
        )

    model_name = Path(args.model_dir).name
    split_cfg = getattr(args, "diffusion_unet_train", {}).get("split", {}) or {}
    cv_splits = split_cfg.get("cv_splits", 4) # 4 capoccia --> 5 zoboli
    fold_index = split_cfg.get("fold_index", split_cfg.get("fold", 0))
    val_ratio = split_cfg.get("val_ratio", 0.1)
    dec_sw = decoder_sw or args.diffusion_unet_inference.get("decoder_sliding_window", False)
    dec_roi = (80, 80, 80)
    dec_overlap =  (0.4)

    for region, mod_in, mod_out in task_specs:
        data_base, latent_base = _resolve_roots_for_region(args, region, mod_in, mod_out)
        filenames_all = collect_ct_mri_pairs(str(data_base), mod_in, mod_out)
        if split_mode == "loco" and REGION_TO_DATASET.get(region, "2025").lower() in ("2023", "2025"):
            _ , _, filenames_test = split_dataset_loco(
                filenames_all, holdout_center=holdout_center, val_ratio=val_ratio, logger=logger
            )
        else:
            _ , _, filenames_test = split_dataset(
                filenames_all, cv_splits=cv_splits, fold_index=fold_index, val_ratio=val_ratio
            )

        infer_files = []
        for folder in filenames_test:
            infer_files.append({mod_out: f"{folder}/{mod_out}.nii.gz", mod_in: f"{folder}/{mod_in}.nii.gz"})

        autoencoder, unet, scale_factors = load_models(args, device, logger, mod_in=mod_in, mod_out=mod_out)
        if use_best_ssim_unet:
            base_path = Path(args.model_dir) / Path(args.model_filename)
            candidate_paths = [
                base_path.with_name(f"{base_path.stem}_best_ssim{base_path.suffix}"),
                base_path.with_name(f"{args.output_prefix}_best_ssim{base_path.suffix}"),
            ]
            best_path = next((p for p in candidate_paths if p.exists()), None)
            if best_path is None:
                raise FileNotFoundError(
                    "Could not find a best-SSIM checkpoint. Tried: "
                    + ", ".join(str(p) for p in candidate_paths)
                )
            override_unet_weights(unet, best_path, device, logger)

        num_downsample_level = max(
            1,
            (
                len(args.diffusion_unet_def["num_channels"])
                if isinstance(args.diffusion_unet_def["num_channels"], list)
                else len(args.diffusion_unet_def["attention_levels"])
            ),
        )
        divisor = 2 ** (num_downsample_level - 2)

        if dist.is_initialized():
            include_body_region = unet.module.include_region_input
            include_spacing = unet.module.include_spacing_input
            include_modality = unet.module.num_class_embeds is not None
        else:
            include_body_region = unet.include_region_input
            include_spacing = unet.include_spacing_input
            include_modality = unet.num_class_embeds is not None

        if region == "brats":
            dataset_label = "BraTS"
            task_leaf = f"{mod_in}_to_{mod_out}"
        elif region == "ct2pet":
            dataset_label = "enhance_1.6k"
            task_leaf = f"{mod_in}_to_{mod_out}"
        else:
            dataset_label = "Synth"
            task_leaf = region
        #task_leaf = f"{mod_in}_to_{mod_out}" if region == "brats" else region
        task_output_dir = Path(args.output_dir) / "models" / model_name / dataset_label / task_leaf     #model_name -> "debug_infer_multitask" ,per fare debug 
        task_output_dir.mkdir(parents=True, exist_ok=True)

        raw_metrics_all: list[dict] = []
        crop_metrics_all: list[dict] = []
        mask_metrics_all: list[dict] = []

        for p in infer_files:
            mod_in_path = Path(p[mod_in])
            mod_out_path = Path(p[mod_out])

            latent_path = latent_base / mod_in_path.relative_to(data_base)
            mr_latents = load_latent_nifti(str(latent_path), device)

            region_tensor = None
            spacing_tensor = None
            modality_tensor = None

            if include_body_region:
                region_tensor = torch.tensor(
                    region_onehot(str(mod_in_path)),
                    device=device,
                    dtype=mr_latents.dtype
                ).unsqueeze(0) * 1e2

            if include_spacing:
                spacing_tensor = torch.tensor(
                    region_spacing(str(mod_in_path)),
                    device=device,
                    dtype=mr_latents.dtype
                ).unsqueeze(0) * 1e2

            if include_modality:
                modality_tensor = torch.full(
                    (mr_latents.shape[0],),
                    MODALITY_TO_ID[mod_out],
                    dtype=torch.long,
                    device=device,
                )

            data = run_inference(
                args,
                device,
                autoencoder,
                unet,
                mod_in,
                mod_out,
                scale_factors,
                divisor,
                logger,
                mr_latents,
                decoder_sliding_window=dec_sw,
                decoder_roi_size=dec_roi,
                decoder_overlap=dec_overlap,
                region_tensor=region_tensor,
                spacing_tensor=spacing_tensor,
                modality_tensor=modality_tensor
            )

            gt_tensor = torch.Tensor(nib.load(mod_out_path).get_fdata())
            input_tensor = torch.Tensor(nib.load(mod_in_path).get_fdata())

            if mod_out == "ct":
                gt_tensor = (gt_tensor - CT_WINDOW["a_min"]) / (CT_WINDOW["a_max"] - CT_WINDOW["a_min"])
            
                if minus_1000:
                    data = data * (1000 - (-1000)) + (-1000)
                    data = (data - CT_WINDOW["a_min"]) / (CT_WINDOW["a_max"] - CT_WINDOW["a_min"])

            if mod_out == "pet":
                gt_tensor = (gt_tensor - PET_SUV_WINDOW["a_min"]) / (PET_SUV_WINDOW["a_max"] - PET_SUV_WINDOW["a_min"])

            pred_tensor = data.squeeze()
            if mod_out == "pet":
                # Temporary CT2PET workaround: PET predictions are rotated by 180 degrees
                # in the primary in-plane axes relative to the PET target.
                pred_tensor = torch.flip(pred_tensor, dims=[0, 1])

            raw_metrics = compute_metrics(gt_tensor, pred_tensor)
            raw_metrics["case"] = p[mod_out]
            raw_metrics_all.append(raw_metrics)

            affine = nib.load(mod_out_path).affine

            gt = np.asarray(gt_tensor)
            input = np.asarray(input_tensor)
            pred = np.asarray(pred_tensor)

            if mod_out == "ct":
                gt = gt * (CT_WINDOW["a_max"] - CT_WINDOW["a_min"]) + CT_WINDOW["a_min"]
                pred = pred * (CT_WINDOW["a_max"] - CT_WINDOW["a_min"]) + CT_WINDOW["a_min"]
                gt = np.clip(gt, -32768, 32767).astype(np.int16)
                pred = np.clip(pred, -32768, 32767).astype(np.int16)
                input = np.clip(input, -32768, 32767).astype(np.int16)

            eps = 1e-3
            pred[np.abs(pred) < eps] = 0.0

            nii1 = nib.Nifti1Image(gt, affine)
            nii2 = nib.Nifti1Image(input, affine)
            nii3 = nib.Nifti1Image(pred, affine)

            case_rel = mod_in_path.relative_to(data_base)
            case_dir = task_output_dir / case_rel.parent
            case_dir.mkdir(parents=True, exist_ok=True)

            nib.save(nii1, case_dir / f'{mod_out}.nii.gz')
            nib.save(nii2, case_dir / f'{mod_in}.nii.gz')
            nib.save(nii3, case_dir / 'pred.nii.gz')

            pre = nib.load(str(mod_out_path))
            prd = nib.load(str(case_dir / "pred.nii.gz"))
            lat = nib.load(str(latent_path))



            print("\n=== DEBUG ORIENTATION ===")
            print("CASE:", mod_out_path)

            print("PRE shape :", pre.shape)
            print("PRE axcodes:", aff2axcodes(pre.affine))

            print("PRED shape:", prd.shape)
            print("PRED axcodes:", aff2axcodes(prd.affine))

            print("LAT shape :", lat.shape)
            print("LAT axcodes:", aff2axcodes(lat.affine))
            print("========================\n")
        

        if raw_metrics_all:
            avg_raw = _save_and_log(raw_metrics_all, "metrics_raw", task_output_dir)
            if avg_raw is not None:
                with open(task_output_dir / "metrics_raw_mean.json", "w") as f:
                    json.dump(avg_raw, f, indent=2)

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Diffusion Model Inference")
    parser.add_argument("--env_config", type=str, default="./configs/environment_maisi_diff_model_eval.json", help="Path to environment configuration file")
    parser.add_argument("--model_config", type=str, default="./configs/config_maisi_diff_model_train.json", help="Path to model training/inference configuration")
    parser.add_argument("--model_def", type=str, default="./configs/config_maisi.json", help="Path to model definition file")
    parser.add_argument("--num_gpus", type=int, default=1, help="Number of GPUs to use for distributed inference")
    parser.add_argument("--decoder_sliding_window", action="store_true", help="Use sliding window inference for the decoder output")
    parser.add_argument("--data_base_dir", type=str, default=None, help="Override data_base_dir for inference")
    parser.add_argument("--embedding_base_dir", type=str, default=None, help="Override embedding_base_dir for inference")
    parser.add_argument("--model_dir", type=str, default=None, help="Override model_dir (checkpoint folder)")
    parser.add_argument("--use_best_ssim_unet", action="store_true", help="Override UNet weights with <model_filename>_best_ssim.pt after loading the checkpoint.")
    parser.add_argument("--minus1000", action="store_true", help="If the model was trained on -1000 1000 samples")
    parser.add_argument("--split_mode", type=str, default="kfold", choices=["kfold", "loco"], help="Dataset split mode.")
    parser.add_argument("--holdout_center", type=str, default="A", choices=["A", "B", "C"], help="LOCO holdout center.")
    parser.add_argument("--dataset_tasks", type=str, required=True, help="List of tuples (region, mod_in, mod_out), e.g. \"[('Brain','mr','ct'), ('BraTS','t1n','t1c')]\"")

    args = parser.parse_args()
    diff_model_infer(
        args.env_config,
        args.model_config,
        args.model_def,
        args.num_gpus,
        decoder_sw=args.decoder_sliding_window,
        override_data_base_dir=args.data_base_dir,
        override_embedding_base_dir=args.embedding_base_dir,
        override_model_dir=args.model_dir,
        use_best_ssim_unet=args.use_best_ssim_unet,
        minus_1000=args.minus1000,
        split_mode=args.split_mode,
        holdout_center=args.holdout_center,
        dataset_tasks=args.dataset_tasks,
    )
