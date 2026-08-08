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

#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations
import sys
sys.path.append('scripts')
sys.path.append('./')

import argparse
import ast
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import List, Dict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import math 

import torch
import torch.distributed as dist
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm
import nibabel as nib

import monai
from monai.data import DataLoader, partition_dataset
from monai.transforms import Compose
from monai.utils import first
from monai.networks.schedulers import RFlowScheduler
from monai.inferers.inferer import SlidingWindowInferer
from monai.networks.schedulers.ddpm import DDPMPredictionType
from monai.metrics import SSIMMetric

from scripts.diff_model_setting import initialize_distributed, load_config, setup_logging
from scripts.utils import define_instance, dynamic_infer
from scripts.sample import ReconModel
from scripts.encoder_VAE_dataset_eval import compute_metrics

import warnings
warnings.filterwarnings("ignore")

BODY_REGIONS = ["brain", "headneck", "pelvis", "abdomen", "thorax", "brats", "ct2pet"]
DATASETS = ["2023", "2025", "brats"]
CT_WINDOW = dict(a_min=-1024.0, a_max=3000.0, b_min=0.0, b_max=1.0, clip=True)
PET_SUV_WINDOW = dict(a_min=0.0, a_max=20.0, b_min=0.0, b_max=1.0, clip=True)


REGION_TO_DATASET = {
    "brain": "2023",
    "pelvis": "2023",
    "headneck": "2025",
    "abdomen": "2025",
    "thorax": "2025",
    "brats": "brats",
    "ct2pet": "ct2pet",
}

DATASET_REGION_FOLDER = {
    "brain": "brain",
    "headneck": "HN",
    "pelvis": "pelvis",
    "abdomen": "AB",
    "thorax": "TH",
    "brats": "brats",
    "ct2pet": "ct2pet",
    }

PREPROC_REGION_FOLDER = {
    "brain": "vae_preproc_brain",
    "headneck": "vae_preproc_headneck",
    "pelvis": "vae_preproc_pelvis",
    "abdomen": "vae_preproc_abdomen",
    "thorax": "vae_preproc_thorax",
    "brats": "vae_preproc_brats",
    "ct2pet": "vae_preproc_ct2pet"
}

REGION_SPACING = {
    "brain": (1.0, 1.0, 1.0),
    "headneck": (1.0, 1.0, 3.0),
    "pelvis": (1.0, 1.0, 2.5),
    "abdomen": (1.0, 1.0, 3.0),
    "thorax": (1.0, 1.0, 3.0),
    "brats" : (1.0, 1.0, 1.0)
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

LATENT_IN_KEY = "latent_in"
LATENT_OUT_KEY = "latent_out"
RAW_IN_PATH_KEY = "raw_in_image_path"
RAW_OUT_PATH_KEY = "raw_out_image_path"
MOD_IN_NAME_KEY = "mod_in_name"
MOD_OUT_NAME_KEY = "mod_out_name"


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
    """
    Parse string format:
      \"[('Brain','mr','ct'), ('BraTS','t1n','t1c')]\"
    """
    try:
        parsed = ast.literal_eval(raw)
    except Exception as exc:
        raise ValueError(
            "Invalid --dataset_tasks format. Expected a Python-like list of tuples, e.g. "
            "\"[('Brain','mr','ct'), ('BraTS','t1n','t1c')]\"."
        ) from exc

    if not isinstance(parsed, (list, tuple)):
        raise ValueError("--dataset_tasks must be a list/tuple of 3-item tuples.")

    out: list[tuple[str, str, str]] = []
    for item in parsed:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise ValueError(
                f"Invalid task item {item}. Each item must be (region, mod_in, mod_out)."
            )
        region = normalize_region_name(str(item[0]))
        mod_in = str(item[1]).strip().lower()
        mod_out = str(item[2]).strip().lower()
        if not mod_in or not mod_out:
            raise ValueError(f"Invalid modalities in task {item}.")
        out.append((region, mod_in, mod_out))

    if not out:
        raise ValueError("No tasks found in --dataset_tasks.")
    return out


def get_image_shape(path: str) -> tuple:
    """Legge l'header NIfTI per ottenere le dimensioni spaziali senza caricare i dati."""
    try:
        img = nib.load(path)
        return tuple(img.shape[:3])
    except Exception as e:
        raise ValueError(f"Errore nella lettura dello shape per {path}: {e}")


def create_dynamic_buckets(
    file_dicts: list[dict], 
    batch_size: int, 
    logger: logging.Logger,
    args: argparse.Namespace
) -> list[list[dict]]:

    buckets = {}
    
    logger.info("Analisi delle dimensioni dei campioni per il bucketing dinamico...")
    for entry in tqdm(file_dicts, desc="Scanning shapes"):
        # Controlliamo la shape sulla MRI (assumiamo CT abbia la stessa shape essendo coppie)
        shape = get_image_shape(entry[LATENT_IN_KEY])
        if shape not in buckets:
           buckets[shape] = []
        buckets[shape].append(entry)
    
    final_buckets_data = []
    
    for shape, items in buckets.items():  
        count = len(items)
        logger.info(f"Shape {shape}: Count {count}")   
            
        final_buckets_data.append(items)
        
    return final_buckets_data


class MetaBucketLoader:
    """
    Wrapper che gestisce multipli DataLoader. 
    Ad ogni epoca crea una sequenza randomica di bucket ID per mostrare tutti i dati.
    """
    def __init__(self, loaders: list[DataLoader], seed: int = 0):
        self.loaders = loaders
        self.seed = seed
        self.epoch = 0
        
        self.loader_lengths = [len(loader) for loader in self.loaders]
        self.total_batches = sum(self.loader_lengths)

    def __len__(self):
        return self.total_batches

    def __iter__(self, steps_per_epoch: int = None):
       
        schedule = []
        for loader_idx, length in enumerate(self.loader_lengths):
            schedule.extend([loader_idx] * length)
        
        rng = np.random.default_rng(seed=self.seed + self.epoch)
        rng.shuffle(schedule)

        if steps_per_epoch is not None: 
            schedule = schedule[:steps_per_epoch]
        
        iterators = [iter(loader) for loader in self.loaders]
        
        for loader_idx in schedule:
            try:
                batch = next(iterators[loader_idx])
            except StopIteration:
                iterators[loader_idx] = iter(self.loaders[loader_idx])
                batch = next(iterators[loader_idx])
            yield batch
            
        self.epoch += 1


def infer_region_from_path(path: str) -> str:
    lower = path.lower()
    for region in BODY_REGIONS:
        if (
            f"vae_latents_{region}" in lower
            or f"vae_preproc_{region}" in lower
            or f"/{region}/" in lower
            or f"_{region}_" in lower
        ):
            return region
    raise ValueError(f"Unable to infer region from path: {path}")


def region_onehot(path: str) -> list[int]:
    region = infer_region_from_path(path)
    return [1 if r == region else 0 for r in BODY_REGIONS]


def region_spacing(path: str) -> list[float]:
    region = infer_region_from_path(path)
    return list(REGION_SPACING[region])

def collect_ct_mri_pairs(dataset_root: str | Path, mod_in: str, mod_out: str) -> list[str]:
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root '{dataset_root}' not found.")

    def _has_modality_file(case_dir: Path, modality: str) -> bool:
        return any((case_dir / f"{modality}{ext}").exists() for ext in (".nii.gz", ".nii", ".mha"))

    out = []
    for case_dir in sorted(p for p in root.rglob("*") if p.is_dir()):
        if _has_modality_file(case_dir, mod_out) and _has_modality_file(case_dir, mod_in):
            out.append(str(case_dir))
    return out


def split_dataset(directories: list[str], cv_splits=4, fold_index=0, val_ratio=0.1):
    if cv_splits < 1:
        raise ValueError("cv_splits must be >= 1.")
    dev = []
    test = []
    for i, folder in enumerate(directories):
        if i % cv_splits == fold_index:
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


def _infer_center_from_case_id(case_id: str, dataset_tag: str) -> str | None:
    dataset_tag = dataset_tag.lower()
    if dataset_tag == "2023":
        idx = 2
    elif dataset_tag == "2025":
        idx = 3
    else:
        return None
    if len(case_id) <= idx:
        return None
    center = case_id[idx].upper()
    return center if center in ("A", "B", "C") else None


def split_dataset_loco(
    directories: list[str],
    dataset_tag: str,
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


def _find_first_with_ext(case_dir: Path, stem: str) -> Path | None:
    for ext in (".nii.gz", ".nii", ".mha"):
        candidate = case_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def _resolve_dataset_root(args, dataset_tag: str, mod_in: str | None = None, mod_out: str | None = None) -> Path:
    tag = dataset_tag.lower()
    wants_task2 = mod_in is not None and mod_out is not None and is_cbct_task(mod_in, mod_out)
    if tag == "2023":
        base = Path(args.data_base_dir_2023)
        if wants_task2:
            task2_root = base.parent / "Task2"
            nested_task2_root = task2_root / "Task2"
            return nested_task2_root if nested_task2_root.exists() else task2_root
        return base
    if tag == "2025":
        base = Path(args.data_base_dir_2025)
        if wants_task2:
            return base.parent / "Task2"
        return base
    if tag == "brats":
        if not getattr(args, "data_base_dir_BraTS", None):
            raise AttributeError("Missing 'data_base_dir_BraTS' in config for BraTS dataset.")
        return Path(args.data_base_dir_BraTS)
    raise ValueError(f"Unsupported dataset tag '{dataset_tag}'.")


def _resolve_case_raw_dir(
    dataset_root: Path,
    region: str,
    case_id: str,
    dataset_tag: str,
    mod_in: str,
    mod_out: str,
) -> tuple[Path | None, Path | None, Path | None]:
    tag = dataset_tag.lower()
    subfolder = DATASET_REGION_FOLDER[region]
    if tag in ("2023", "2025"):
        candidate_dirs = [
            dataset_root / subfolder / case_id,
            dataset_root / case_id,
        ]
    else:
        candidate_dirs = [
            dataset_root / case_id,
            dataset_root / subfolder / case_id,
            dataset_root / region / case_id,
        ]

    for case_raw_dir in candidate_dirs:
        if not case_raw_dir.exists():
            continue
        mod_in_image_path = _find_first_with_ext(case_raw_dir, mod_in)
        mod_out_image_path = _find_first_with_ext(case_raw_dir, mod_out)
        if mod_in_image_path and mod_out_image_path:
            return case_raw_dir, mod_in_image_path, mod_out_image_path

    return None, None, None


def _make_file_dicts(
    folders: list[str],
    mod_in: str,
    mod_out: str,
    region: str,
    include_image_paths: bool = False,
    embedding_root: str | Path | None = None,
    args=None,
    logger: logging.Logger | None = None,
) -> list[dict]:

    file_dicts: list[dict] = []

    for folder in folders:
        folder_path = Path(folder)
        mod_in_lat_path = _find_first_with_ext(folder_path, mod_in)
        mod_out_lat_path = _find_first_with_ext(folder_path, mod_out)
        if not mod_in_lat_path or not mod_out_lat_path:
            raise FileNotFoundError(
                f"Missing latent pair '{mod_in}/{mod_out}' under '{folder_path}'."
            )

        file_entry = {
            LATENT_IN_KEY: str(mod_in_lat_path),
            LATENT_OUT_KEY: str(mod_out_lat_path),
            MOD_IN_NAME_KEY: mod_in,
            MOD_OUT_NAME_KEY: mod_out,
        }

        if include_image_paths and args:

            case_id = folder_path.name

            dataset_tag = REGION_TO_DATASET[region].lower()

            preprocessed_base_dir = getattr(args, "preprocessed_base_dir", None)
            mod_in_image_path = None
            mod_out_image_path = None
            if preprocessed_base_dir:
                case_raw_dir = resolve_preprocessed_region_dir(
                    preprocessed_base_dir,
                    region,
                    mod_in,
                    mod_out,
                ) / case_id
                mod_in_image_path = _find_first_with_ext(case_raw_dir, mod_in)
                mod_out_image_path = _find_first_with_ext(case_raw_dir, mod_out)
            if not mod_in_image_path or not mod_out_image_path:
                if logger is not None:
                    logger.warning(
                        "Validation fallback to RAW for case_id='%s' region='%s' task='%s->%s'. "
                        "Missing preprocessed file(s) in '%s' (in_found=%s, out_found=%s).",
                        case_id,
                        region,
                        mod_in,
                        mod_out,
                        str(case_raw_dir) if preprocessed_base_dir else "<preprocessed_base_dir missing>",
                        bool(mod_in_image_path),
                        bool(mod_out_image_path),
                    )
                dataset_root = _resolve_dataset_root(args, dataset_tag, mod_in=mod_in, mod_out=mod_out)
                case_raw_dir, mod_in_image_path, mod_out_image_path = _resolve_case_raw_dir(
                    dataset_root=dataset_root,
                    region=region,
                    case_id=case_id,
                    dataset_tag=dataset_tag,
                    mod_in=mod_in,
                    mod_out=mod_out,
                )

            if not mod_in_image_path or not mod_out_image_path:
                raise FileNotFoundError(
                    f"Unable to resolve raw files '{mod_in}/{mod_out}' for case '{case_id}' "
                    f"in region '{region}'."
                )

            file_entry[RAW_OUT_PATH_KEY] = str(mod_out_image_path)
            file_entry[RAW_IN_PATH_KEY] = str(mod_in_image_path)
            file_entry["case_id"] = case_id

        file_entry["region"] = file_entry[LATENT_OUT_KEY]
        file_entry["spacing"] = file_entry[LATENT_OUT_KEY]
        file_entry["modality"] = file_entry[MOD_OUT_NAME_KEY]

        file_dicts.append(file_entry)

    return file_dicts


def prepare_data(
    train_files: list,
    device: torch.device,
    cache_rate: float,
    mod_in: str,
    mod_out: str,
    num_workers: int = 2,
    batch_size: int = 1,
    shuffle: bool = True,
    drop_last: bool = True,
    include_body_region: bool = False,
    include_spacing: bool = False,
    include_modality: bool = False,
) -> DataLoader:

    train_transforms_list = [
        monai.transforms.LoadImaged(keys=[LATENT_OUT_KEY]),
        monai.transforms.EnsureChannelFirstd(keys=[LATENT_OUT_KEY]),
        monai.transforms.LoadImaged(keys=[LATENT_IN_KEY]),
        monai.transforms.EnsureChannelFirstd(keys=[LATENT_IN_KEY]),
    ]

    if include_body_region:
        train_transforms_list += [
            monai.transforms.Lambdad(keys="region", func=lambda x: region_onehot(x)),
            monai.transforms.Lambdad(keys="region", func=lambda x: torch.tensor(x, dtype=torch.float32) * 1e2)
        ]

    if include_spacing:
        train_transforms_list += [
            monai.transforms.Lambdad(keys="spacing", func=lambda x: region_spacing(x)),
            monai.transforms.Lambdad(keys="spacing", func=lambda x:  torch.tensor(x, dtype=torch.float32) * 1e2),
        ]

    if include_modality:
        train_transforms_list += [
            monai.transforms.Lambdad(keys="modality", func=lambda x: modality_to_id(x)),
        ]

    train_transforms = Compose(train_transforms_list)
    train_ds = monai.data.CacheDataset(
        data=train_files, transform=train_transforms, cache_rate=cache_rate, num_workers=num_workers
    )
    return DataLoader(
        train_ds,
        num_workers=num_workers,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        persistent_workers=False,
    )


def load_unet(args: argparse.Namespace, device: torch.device, logger: logging.Logger):
    unet = define_instance(args, "diffusion_unet_def").to(device)
    unet = torch.nn.SyncBatchNorm.convert_sync_batchnorm(unet)
    if dist.is_initialized():
        unet = DistributedDataParallel(
            unet, device_ids=[device.index], output_device=device.index, find_unused_parameters=True
        )
    if args.existing_ckpt_filepath is None:
        logger.info("Training from scratch.")
    else:
        checkpoint_unet = torch.load(f"{args.existing_ckpt_filepath}", map_location=device, weights_only=False)
        if dist.is_initialized():
            unet.module.load_state_dict(checkpoint_unet["unet_state_dict"], strict=False)
        else:
            unet.load_state_dict(checkpoint_unet["unet_state_dict"], strict=False)
        logger.info(f"Pretrained checkpoint {args.existing_ckpt_filepath} loaded.")
    return unet


def load_autoencoder(args: argparse.Namespace, device: torch.device, logger: logging.Logger):
    if not getattr(args, "trained_autoencoder_path", None):
        logger.warning("trained_autoencoder_path not provided; validation decoding disabled.")
        return None
    autoencoder = define_instance(args, "autoencoder_def").to(device)
    try:
        checkpoint = torch.load(args.trained_autoencoder_path, map_location=device, weights_only=True)
        autoencoder.load_state_dict(checkpoint)
        logger.info(f"Loaded autoencoder weights from {args.trained_autoencoder_path}.")
    except Exception as exc:
        logger.error(f"Failed to load autoencoder weights: {exc}")
        return None
    autoencoder.eval()
    return autoencoder


def load_training_state(args: argparse.Namespace, device: torch.device, logger: logging.Logger, unet):
    checkpoint_unet = torch.load(f"{args.existing_ckpt_filepath}", map_location=device)
    optimizer = create_optimizer(unet, args.diffusion_unet_train["lr"])
    optimizer.load_state_dict(checkpoint_unet["optimizer"])
    logger.info("Optimizer state loaded.")
    scheduler = checkpoint_unet["scheduler"]
    logger.info("Scheduler state loaded.")
    scaler = checkpoint_unet["grad_scaler"]
    logger.info("Gradient scaler state loaded.")
    return optimizer, scheduler, scaler


def create_optimizer(model: torch.nn.Module, lr: float):
    return torch.optim.Adam(params=model.parameters(), lr=lr)


def create_lr_scheduler(optimizer: torch.optim.Optimizer, total_steps: int):
    return torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=total_steps, power=2.0)


def _batch_names(batch: dict, key: str, batch_size: int) -> list[str]:
    value = batch.get(key)
    if isinstance(value, (list, tuple)):
        return [str(v).lower() for v in value]
    if value is None:
        return [""] * batch_size
    return [str(value).lower()] * batch_size


def modality_to_id(modality_name: str) -> int:
    key = str(modality_name).strip().lower()
    if key not in MODALITY_TO_ID:
        raise ValueError(
            f"Unsupported modality '{modality_name}'. "
            f"Known modalities: {sorted(MODALITY_TO_ID.keys())}"
        )
    return MODALITY_TO_ID[key]


def calculate_scale_factors_dynamic(
    loaders: list[DataLoader],
    device: torch.device,
    logger: logging.Logger,
    max_batches: int = 10000,
) -> dict[str, torch.Tensor]:
    modality_vars: dict[str, list[torch.Tensor]] = {}
    num_seen = 0
    
    for loader in tqdm(loaders):
        for batch in tqdm(loader):
            if num_seen >= max_batches:
                break
            mod_out_lat = batch[LATENT_OUT_KEY].to(device)
            mod_in_lat = batch[LATENT_IN_KEY].to(device)
            bsz = int(mod_out_lat.shape[0])
            mod_out_names = _batch_names(batch, MOD_OUT_NAME_KEY, bsz)
            mod_in_names = _batch_names(batch, MOD_IN_NAME_KEY, bsz)
            for i in range(bsz):
                out_name = mod_out_names[i]
                in_name = mod_in_names[i]
                modality_vars.setdefault(out_name, []).append(
                    torch.var(mod_out_lat[i], unbiased=False)
                )
                modality_vars.setdefault(in_name, []).append(
                    torch.var(mod_in_lat[i], unbiased=False)
                )
            num_seen += 1
            
            del mod_in_lat, mod_out_lat
            torch.cuda.empty_cache()

    if not modality_vars:
        logger.warning("No batches seen for scale factor computation; using scale=1.0.")
        return {"default": torch.tensor(1.0, device=device)}

    scale_factors: dict[str, torch.Tensor] = {}
    for modality, vars_list in modality_vars.items():
        if len(vars_list) == 0:
            continue
        modality_var = torch.stack(vars_list).mean()
        modality_scale = 1 / torch.sqrt(modality_var)
        scale_factors[modality] = modality_scale
        logger.info(
            f"Scaling factor {modality}={modality_scale} (samples used={len(vars_list)})."
        )

    return scale_factors


def train_one_epoch(
    epoch: int,
    unet: torch.nn.Module,
    meta_loader: MetaBucketLoader,
    steps_per_epoch: int,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler.PolynomialLR,
    loss_pt: torch.nn.L1Loss,
    scaler: GradScaler,
    scale_factors: dict[str, torch.Tensor],
    noise_scheduler: torch.nn.Module,
    num_images_per_batch: int,
    num_train_timesteps: int,
    device: torch.device,
    logger: logging.Logger,
    local_rank: int,
    amp: bool = True,
    freq_to_print: int = 1,
    include_body_region = False,
    include_spacing = False,
    include_modality = False
) -> torch.Tensor:

    if local_rank == 0:
            current_lr = optimizer.param_groups[0]["lr"]
            logger.info(f"Epoch {epoch + 1}, lr {current_lr}.")

    _iter = 0  
    loss_torch = torch.zeros(2, dtype=torch.float, device=device)
    unet.train()

    meta_iter = iter(meta_loader)
    for step in range(steps_per_epoch):
        try:
            train_data = next(meta_iter)
        except StopIteration:
            meta_iter = iter(meta_loader)
            train_data = next(meta_iter)
        modality_tensor = None

        if include_body_region:
           region_tensor = train_data["region"].to(device) 

        if include_spacing:
           spacing_tensor = train_data["spacing"].to(device) 

        if include_modality:
            modality_tensor = train_data["modality"].to(device=device, dtype=torch.long)

        current_lr = optimizer.param_groups[0]["lr"]
        _iter += 1
        images_A = train_data[LATENT_IN_KEY].to(device)
        images_B = train_data[LATENT_OUT_KEY].to(device)
        bsz = int(images_A.shape[0])
        in_names = _batch_names(train_data, MOD_IN_NAME_KEY, bsz)
        out_names = _batch_names(train_data, MOD_OUT_NAME_KEY, bsz)
        in_scales = torch.stack(
            [scale_factors.get(n, torch.tensor(1.0, device=device)) for n in in_names]
        ).to(device=device, dtype=images_A.dtype).view(bsz, 1, 1, 1, 1)
        out_scales = torch.stack(
            [scale_factors.get(n, torch.tensor(1.0, device=device)) for n in out_names]
        ).to(device=device, dtype=images_B.dtype).view(bsz, 1, 1, 1, 1)
        images_A = images_A * in_scales
        images_B = images_B * out_scales

        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=amp):
            noise = torch.randn_like(images_B)
            if isinstance(noise_scheduler, RFlowScheduler):
                timesteps = noise_scheduler.sample_timesteps(images_B)
            else:
                timesteps = torch.randint(0, num_train_timesteps, (images_B.shape[0],), device=images_B.device).long()
            noisy_latent = noise_scheduler.add_noise(original_samples=images_B, noise=noise, timesteps=timesteps)
            combined_latent = torch.cat([images_A, noisy_latent], dim=1)
            unet_inputs = {
                "x": combined_latent,
                "timesteps": timesteps,
            }
            if include_body_region:
                unet_inputs.update(
                    {
                        "region_tensor": region_tensor,
                    }
                )
            if include_spacing:
                unet_inputs.update(
                    {
                        "spacing_tensor": spacing_tensor,
                    }
                )
            if include_modality:
                unet_inputs.update(
                    {
                        "class_labels": modality_tensor,
                    }
                )
            model_output = unet(**unet_inputs)
            if noise_scheduler.prediction_type == DDPMPredictionType.EPSILON:
                model_gt = noise
            elif noise_scheduler.prediction_type == DDPMPredictionType.SAMPLE:
                model_gt = images_B
            elif noise_scheduler.prediction_type == DDPMPredictionType.V_PREDICTION:
                model_gt = images_B - noise
            else:
                raise ValueError("Invalid prediction type.")
            loss = loss_pt(model_output.float(), model_gt.float())
        if not torch.isfinite(loss):
            logger.error(f"Non-finite loss: {loss.item()}")
        if amp:
            scaler.scale(loss).backward()
            with torch.no_grad():
                total_norm = torch.sqrt(sum(
                    (p.grad.detach().data.norm(2) ** 2)
                    for p in unet.parameters() if p.grad is not None
                ))
                if not torch.isfinite(total_norm):
                    logger.error(f"Grad norm non finito: {total_norm}")
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            with torch.no_grad():
                total_norm = torch.sqrt(sum(
                    (p.grad.detach().data.norm(2) ** 2)
                    for p in unet.parameters() if p.grad is not None
                ))
                if not torch.isfinite(total_norm):
                    logger.error(f"Grad norm non finito: {total_norm}")
            optimizer.step()
        lr_scheduler.step()
        loss_torch[0] += loss.item()
        loss_torch[1] += 1.0
        if local_rank == 0:
            if _iter % freq_to_print == 0 or _iter == 1:
                logger.info(
                    "[{0}] epoch {1}, iter {2}/{3}, loss: {4:.4f}, lr: {5:.12f}.".format(
                        str(datetime.now())[:19], epoch + 1, _iter,steps_per_epoch, loss.item(), current_lr
                    )
                )
        del (
            train_data,
            images_A,
            images_B,
            noise,
            noisy_latent,
            combined_latent,
            timesteps,
            model_output,
            model_gt,
            modality_tensor,
            loss,
        )
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

    if dist.is_initialized():
        dist.all_reduce(loss_torch, op=torch.distributed.ReduceOp.SUM)
    return loss_torch


def save_checkpoint(
    epoch: int,
    unet: torch.nn.Module,
    loss_torch_epoch: float,
    num_train_timesteps: int,
    scale_factors: dict[str, torch.Tensor],
    ckpt_folder: str,
    args: argparse.Namespace,
    optimizer=None,
    scheduler=None,
    grad_scaler=None,
):
    unet_state_dict = unet.module.state_dict() if dist.is_initialized() else unet.state_dict()
    if optimizer is None and scheduler is None and grad_scaler is None:
        torch.save(
            {
                "epoch": epoch + 1,
                "loss": loss_torch_epoch,
                "num_train_timesteps": num_train_timesteps,
                "scale_factor_by_modality": scale_factors,
                "unet_state_dict": unet_state_dict,
            },
            f"{ckpt_folder}/{str(args.model_filename).replace('.pt', f'_{epoch+1}.pt')}",
        )
    else:
        torch.save(
            {
                "epoch": epoch + 1,
                "loss": loss_torch_epoch,
                "num_train_timesteps": num_train_timesteps,
                "scale_factor_by_modality": scale_factors,
                "unet_state_dict": unet_state_dict,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler,
                "grad_scaler": grad_scaler
            },
            f"{ckpt_folder}/{str(args.model_filename).replace('.pt', f'_{epoch}_stopping.pt')}",
        )


@torch.no_grad()
def evaluate_validation_set(
    epoch: int,
    unet: torch.nn.Module,
    val_loader: DataLoader | None,
    autoencoder: torch.nn.Module | None,
    noise_scheduler: torch.nn.Module | None,
    scale_factors: dict[str, torch.Tensor],
    num_inference_steps: int,
    ssim_metric: SSIMMetric,
    device: torch.device,
    logger: logging.Logger,
    amp: bool = True,
    region_name: str = None,   
    include_body_region: bool = False,
    include_spacing = False,
    include_modality = False
):
    if (
        val_loader is None
        or autoencoder is None
        or noise_scheduler is None
        or len(val_loader) == 0
    ):
        return None

    autoencoder.eval()
    unet.eval()
    metrics_sum = {"nmse": 0.0, "psnr": 0.0, "ssim": 0.0}
    num_cases = 0

    for val_data in val_loader:
        torch.cuda.empty_cache()
        mod_in_latents = val_data[LATENT_IN_KEY].to(device)
        mod_in_name = str(val_data[MOD_IN_NAME_KEY][0]).lower()
        mod_out_name = str(val_data[MOD_OUT_NAME_KEY][0]).lower()
        in_scale = scale_factors.get(mod_in_name, torch.tensor(1.0, device=device)).to(
            device=device, dtype=mod_in_latents.dtype
        )
        mod_in_latents = mod_in_latents * in_scale

        if isinstance(noise_scheduler, RFlowScheduler):
            noise_scheduler.set_timesteps(
                num_inference_steps=num_inference_steps,
                input_img_size_numel=int(np.prod(mod_in_latents.shape[2:])),
            )
        else:
            noise_scheduler.set_timesteps(num_inference_steps)

        noise = torch.randn_like(mod_in_latents, device=device)
        latents = noise
        all_timesteps = noise_scheduler.timesteps
        all_next = torch.cat((all_timesteps[1:], torch.tensor([0], dtype=all_timesteps.dtype)))

        for t, next_t in zip(all_timesteps, all_next):
            combined_latent = torch.cat([mod_in_latents, latents], dim=1)
            unet_inputs = {
                "x": combined_latent,
                "timesteps": torch.tensor((t,), device=device),
            }
            if include_body_region:
                region_tensor = val_data["region"].to(device, dtype=mod_in_latents.dtype)
                unet_inputs["region_tensor"] = region_tensor
            if include_spacing:
                spacing_tensor = val_data["spacing"].to(device, dtype=mod_in_latents.dtype)
                unet_inputs["spacing_tensor"] = spacing_tensor
            if include_modality:
                modality_tensor = val_data["modality"].to(device, dtype=torch.long)
                unet_inputs["class_labels"] = modality_tensor
            with autocast(enabled=amp):
                model_output = unet(**unet_inputs)

            if isinstance(noise_scheduler, RFlowScheduler):
                latents, _ = noise_scheduler.step(model_output, t, latents, next_t)
            else:
                latents, _ = noise_scheduler.step(model_output, t, latents)

            del combined_latent, model_output
            torch.cuda.empty_cache()

        with autocast(enabled=amp):
            out_scale = scale_factors.get(mod_out_name, torch.tensor(1.0, device=device)).to(
                device=device, dtype=mod_in_latents.dtype
            )
            recon_model = ReconModel(autoencoder=autoencoder, scale_factor=out_scale).to(device)
            inferer = SlidingWindowInferer(
                roi_size=[80, 80, 80],
                sw_batch_size=1,
                progress=False,
                mode="gaussian",
                overlap=0.4,
                sw_device=device,
                device=device,
            )
            decoded = dynamic_infer(inferer, recon_model, latents)

        predicted = decoded.squeeze(0).float().cpu()   

        mod_out_image_path = val_data[RAW_OUT_PATH_KEY][0]

        gt_tensor = torch.Tensor(nib.load(mod_out_image_path).get_fdata())
        if mod_out_name == "ct":
            gt_tensor = (gt_tensor - CT_WINDOW["a_min"]) / (CT_WINDOW["a_max"] - CT_WINDOW["a_min"])
        if mod_out_name == "pet":
            gt_tensor = (gt_tensor - PET_SUV_WINDOW["a_min"]) / (PET_SUV_WINDOW["a_max"] - PET_SUV_WINDOW["a_min"])

        metrics = compute_metrics(gt_tensor.unsqueeze(0), predicted, ssim_metric)
        metrics_sum["nmse"] += metrics["nmse"]
        metrics_sum["psnr"] += metrics["psnr"]
        metrics_sum["ssim"] += metrics["ssim"]

        num_cases += 1

        del val_data, mod_in_latents, latents, decoded, predicted, metrics
        torch.cuda.empty_cache()
        
    if num_cases == 0:
        return None

    averaged = {k: v / num_cases for k, v in metrics_sum.items()}
    logger.info(
        f"epoch {epoch + 1} validation metrics -> nmse: {averaged['nmse']:.4f}, "
        f"psnr: {averaged['psnr']:.4f}, ssim: {averaged['ssim']:.4f}. "
    )
    return averaged


def _task_display_label(task_name: str) -> str:
    """
    Convert internal task id 'region:mod_in->mod_out' to a compact plot label.
    For BraTS we keep directionality explicit (e.g. t2w_to_t2f), for other
    regions we use just the region name when unique.
    """
    region = task_name
    mod_in = ""
    mod_out = ""
    if ":" in task_name and "->" in task_name:
        region, mod_pair = task_name.split(":", 1)
        mod_in, mod_out = mod_pair.split("->", 1)
    if region.lower() == "brats" and mod_in and mod_out:
        return f"{mod_in}_to_{mod_out}"
    return region


def save_val_metrics_plot(
    val_metric_history: dict[str, dict[str, list[float]]],
    val_epochs: list[int],
    output_dir: str | Path,
):
    if not val_metric_history or not val_epochs:
        return

    metrics = ["nmse", "psnr", "ssim"]
    task_names = list(val_metric_history.keys())
    cmap = plt.get_cmap("tab20")

    for metric_name in metrics:
        plt.figure(figsize=(8, 5))

        for idx, task_name in enumerate(task_names):
            values = val_metric_history[task_name][metric_name]
            if len(values) != len(val_epochs):
                continue
            color = cmap(idx % cmap.N)

            plt.plot(
                val_epochs,
                values,
                label=_task_display_label(task_name),
                linewidth=2,
                color=color,
            )

        plt.xlabel("Epoch")
        plt.ylabel(metric_name.upper())
        plt.title(f"{metric_name.upper()} across validation tasks")
        plt.grid(True, linestyle="--", alpha=0.3)
        plt.legend()

        out_path = Path(output_dir) / f"val_{metric_name}.png"
        plt.savefig(out_path, bbox_inches="tight")
        plt.close()


def save_loss_plot(
    train_history: list[float],
    output_dir: str | Path,
    filename: str = "loss_curve.png",
):
    if not train_history:
        return
    epochs = range(1, len(train_history) + 1)
    plt.figure()
    plt.plot(epochs, train_history, label="train")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.3)
    output_path = Path(output_dir) / filename
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def save_training_history(
    train_loss_history: list[float],
    val_loss_history: list[float],
    val_epochs: list[int],
    val_metric_history: dict[str, list[float]],
    output_dir: str | Path,
    filename: str = "training_history.json",
) -> None:
    history = {
        "train_loss": train_loss_history,
        "val_loss": val_loss_history,
        "val_epochs": val_epochs,
        "val_metrics": val_metric_history,
    }
    output_path = Path(output_dir) / filename
    with open(output_path, "w") as f:
        json.dump(history, f, indent=2)

def diff_model_train(
    env_config_path: str,
    model_config_path: str,
    model_def_path: str,
    num_gpus: int,
    amp: bool = True,
    dataset_tasks: str | None = None,
    split_mode: str = "kfold",
    holdout_center: str = "A",
) -> None:
    if dataset_tasks:
        task_specs = parse_dataset_tasks(dataset_tasks)
    else:
        raise ValueError(
            "dataset_tasks is required. Pass e.g. "
            "--dataset_tasks \"[('Brain','mr','ct'), ('BraTS','t1n','t1c')]\""
        )

    if not task_specs:
        raise ValueError("No dataset tasks specified.")

    selected_regions = sorted({region for region, _, _ in task_specs})
    args = load_config(env_config_path, model_config_path, model_def_path)
    local_rank, world_size, device = initialize_distributed(num_gpus)
    logger = setup_logging("training")
    logger.info(f"Using {device} of {world_size}")

    if local_rank == 0:
        logger.info(f"[config] ckpt_folder -> {args.model_dir}.")
        logger.info(f"[config] lr -> {args.diffusion_unet_train['lr']}.")
        logger.info(f"[config] num_epochs -> {args.diffusion_unet_train['n_epochs']}.")
        logger.info(f"[config] num_train_timesteps -> {args.noise_scheduler['num_train_timesteps']}.")

        Path(args.model_dir).mkdir(parents=True, exist_ok=True)

    logger.info(f"Using regions: {selected_regions}")
    logger.info(f"Using tasks: {task_specs}")

    unet = load_unet(args, device, logger)
    noise_scheduler = define_instance(args, "noise_scheduler")

    if dist.is_initialized():
        include_body_region = unet.module.include_region_input
        include_spacing = unet.module.include_spacing_input
        include_modality = unet.module.num_class_embeds is not None
    else:
        include_body_region = unet.include_region_input
        include_spacing = unet.include_spacing_input
        include_modality = unet.num_class_embeds is not None

    split_cfg = args.diffusion_unet_train.get("split", {}) or {}
    cv_splits = split_cfg.get("cv_splits", 4)
    fold_index = split_cfg.get("fold_index", split_cfg.get("fold", 0))
    val_ratio = split_cfg.get("val_ratio", 0.1)
    loader_num_workers = int(args.diffusion_unet_train.get("num_workers", 0))
    if loader_num_workers < 0:
        loader_num_workers = 0
    logger.info(f"DataLoader num_workers: {loader_num_workers}")
    logger.info(f"Split mode: {split_mode}, holdout_center: {holdout_center}")

    train_files_all: list[dict] = []
    val_files_per_task: dict[str, list[dict]] = {}

    for region, mod_in_task, mod_out_task in task_specs:
        ds_tag = REGION_TO_DATASET.get(region, "2025").lower()

        emb_root = Path(args.embedding_base_dir_all)
        emb_region = resolve_embedding_region_dir(emb_root, region, mod_in_task, mod_out_task)

        folders = collect_ct_mri_pairs(str(emb_region), mod_in=mod_in_task, mod_out=mod_out_task)

        if split_mode == "loco" and ds_tag in ("2023", "2025"):
            train_r, val_r, test_r = split_dataset_loco(
                folders,
                dataset_tag=ds_tag,
                holdout_center=holdout_center,
                val_ratio=val_ratio,
                logger=logger,
            )
        elif split_mode == "loco":
            logger.warning(
                f"LOCO not supported for dataset tag '{ds_tag}' (region='{region}'). "
                "Falling back to kfold split."
            )
            train_r, val_r, test_r = split_dataset(
                folders,
                cv_splits=cv_splits,
                fold_index=fold_index,
                val_ratio=val_ratio
            )
        else:
            train_r, val_r, test_r = split_dataset(
                folders,
                cv_splits=cv_splits,
                fold_index=fold_index,
                val_ratio=val_ratio
            )

        task_name = f"{region}:{mod_in_task}->{mod_out_task}"
        train_files_all.extend(
            _make_file_dicts(
                train_r,
                mod_in=mod_in_task,
                mod_out=mod_out_task,
                region=region,
                include_image_paths=False,
                embedding_root=args.embedding_base_dir_all,
                args=args,
                logger=logger,
            )
        )
        val_files_per_task[task_name] = _make_file_dicts(
            val_r,
            mod_in=mod_in_task,
            mod_out=mod_out_task,
            region=region,
            include_image_paths=True,
            embedding_root=args.embedding_base_dir_all,
            args=args,
            logger=logger,
        )

    if local_rank == 0:
        logger.info(f"Total training samples collected: {len(train_files_all)}")
        preproc_root = str(getattr(args, "preprocessed_base_dir", "") or "")
        for task_name, vf in val_files_per_task.items():
            fallback_count = 0
            for entry in vf:
                raw_out_path = str(entry.get(RAW_OUT_PATH_KEY, ""))
                if preproc_root and (preproc_root not in raw_out_path):
                    fallback_count += 1
            logger.info(
                "[validation source] task=%s total=%d raw_fallback=%d",
                task_name,
                len(vf),
                fallback_count,
            )

    if dist.is_initialized():
        train_files_all = partition_dataset(
            data=train_files_all,
            shuffle=True,
            num_partitions=dist.get_world_size(),
            even_divisible=True
        )[local_rank]
    batch_size = args.diffusion_unet_train["batch_size"]
    num_train_samples = len(train_files_all)
    steps_per_epoch = math.ceil(num_train_samples / batch_size)

    buckets_data = create_dynamic_buckets(train_files_all, batch_size, logger, args)

    bucket_loaders = []
    for bucket_data in buckets_data:
        if not bucket_data:
            continue
        
        loader = prepare_data(
            bucket_data,
            device,
            args.diffusion_unet_train["cache_rate"],
            mod_out=LATENT_OUT_KEY,
            mod_in=LATENT_IN_KEY,
            num_workers=loader_num_workers,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
            include_body_region=include_body_region,
            include_spacing=include_spacing,
            include_modality=include_modality
        )
        bucket_loaders.append(loader)

    if not bucket_loaders:
        raise ValueError("Nessun dato di training trovato o bucket vuoti.")

    meta_loader = MetaBucketLoader(bucket_loaders, seed=0)

    val_loaders: dict[str, DataLoader] = {}
    if not dist.is_initialized() or local_rank == 0:
        for task_name, vf in val_files_per_task.items():
            if len(vf) == 0:
                continue
            val_loaders[task_name] = prepare_data(
                vf,
                device,
                args.diffusion_unet_train["cache_rate"],
                mod_out=LATENT_OUT_KEY,
                mod_in=LATENT_IN_KEY,
                num_workers=loader_num_workers,
                batch_size=1,
                shuffle=False,
                drop_last=False,
                include_body_region=include_body_region,
                include_spacing = include_spacing,
                include_modality=include_modality
            )

    autoencoder = None
    val_noise_scheduler = None
    ssim_metric = None

    if val_loaders:
        autoencoder = load_autoencoder(args, device, logger)
        val_noise_scheduler = define_instance(args, "noise_scheduler")
        ssim_metric = SSIMMetric(spatial_dims=3, data_range=1.0)

    scale_factors = calculate_scale_factors_dynamic(
        bucket_loaders,
        device,
        logger,
    )
    if dist.is_initialized():
        shared_scale_factors = [scale_factors if local_rank == 0 else None]
        dist.broadcast_object_list(shared_scale_factors, src=0)
        scale_factors = {
            k: (
                v.to(device=device)
                if isinstance(v, torch.Tensor)
                else torch.tensor(float(v), device=device)
            )
            for k, v in shared_scale_factors[0].items()
        }

    optimizer = create_optimizer(unet, args.diffusion_unet_train["lr"])

    total_steps = args.diffusion_unet_train["n_epochs_total"] * steps_per_epoch
    #lr_scheduler = create_lr_scheduler(optimizer, int(total_steps))

    loss_pt = torch.nn.L1Loss()
    scaler = GradScaler()

    torch.set_float32_matmul_precision("highest")

    if args.diffusion_unet_train['warmup_learning_rate']:
        warmup_steps = total_steps / 100 * 20
        main_steps = max(total_steps - warmup_steps, 1)

        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=1.0,
            end_factor=1.0,
            total_iters=warmup_steps,
        )

        poly_sched = torch.optim.lr_scheduler.PolynomialLR(
            optimizer,
            total_iters=main_steps,
            power=2.0,
        )

        lr_scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_sched, poly_sched],
            milestones=[warmup_steps],
        )

    else:
        lr_scheduler = create_lr_scheduler(optimizer, int(total_steps))
    
    start_epoch = 0
    if args.diffusion_unet_train.get("continue_training_from") is not None:
        optimizer, lr_scheduler, scaler = load_training_state(args, device, logger, unet)
        start_epoch = args.diffusion_unet_train["continue_training_from"]
        epochs = range(start_epoch, start_epoch + args.diffusion_unet_train["n_epochs"])
    else:
        epochs = range(args.diffusion_unet_train["n_epochs"])

    if hasattr(args, "diffusion_unet_inference"):
        num_val_inference_steps = args.diffusion_unet_inference.get(
            "num_inference_steps", args.noise_scheduler["num_train_timesteps"]
        )
    else:
        num_val_inference_steps = args.noise_scheduler["num_train_timesteps"]

    val_every = args.diffusion_unet_train.get("validation_frequency", 1)
    
    global_loss = 0
    global_step = 0
    train_loss_history = []
    val_loss_history = []
    val_epochs = []
    val_metric_history = {
        task_name: {"nmse": [], "psnr": [], "ssim": []}
        for task_name in val_files_per_task.keys()
    }
    best_ssim = 0
    last_val_ssim = None

    for epoch in epochs:
        torch.cuda.empty_cache()

        meta_loader.epoch = epoch

        loss_torch = train_one_epoch(
            epoch,
            unet,
            meta_loader,
            steps_per_epoch,
            optimizer,
            lr_scheduler,
            loss_pt,
            scaler,
            scale_factors,
            noise_scheduler,
            args.diffusion_unet_train["batch_size"],
            args.noise_scheduler["num_train_timesteps"],
            device,
            logger,
            local_rank,
            amp=amp,
            freq_to_print=args.diffusion_unet_train["freq_to_print"],
            include_body_region = include_body_region,
            include_spacing = include_spacing,
            include_modality = include_modality
        )

        loss_torch = loss_torch.tolist()
        if torch.cuda.device_count() == 1 or local_rank == 0:
            loss_torch_epoch = loss_torch[0] / loss_torch[1]
            global_loss += loss_torch[0]
            global_step += loss_torch[1]
            train_loss_history.append(loss_torch_epoch)
            logger.info(f"epoch {epoch + 1} average loss: {loss_torch_epoch:.4f}.")
            logger.info(f"global loss: {global_loss/global_step:.4f}.")

        save_loss_plot(
            train_loss_history,
            args.model_dir,
        )

        run_validation = (epoch % val_every == 0 or epoch == epochs[-1])
        last_val_ssim = None

        if run_validation and (local_rank == 0 or not dist.is_initialized()):
            logger.info(f"Running validation at epoch {epoch + 1}")
            all_region_metrics = {}
            # Reserve one slot per validation epoch for every task so all curves stay aligned.
            for task_name in val_metric_history.keys():
                val_metric_history[task_name]["nmse"].append(np.nan)
                val_metric_history[task_name]["psnr"].append(np.nan)
                val_metric_history[task_name]["ssim"].append(np.nan)

            for task_name, task_loader in val_loaders.items():
                metrics = evaluate_validation_set(
                    epoch,
                    unet,
                    task_loader,
                    autoencoder,
                    val_noise_scheduler,
                    scale_factors,
                    num_val_inference_steps,
                    ssim_metric,
                    device,
                    logger,
                    amp=amp,
                    region_name=task_name,
                    include_body_region=include_body_region,
                    include_spacing=include_spacing,
                    include_modality=include_modality
                )

                if metrics is not None:
                    all_region_metrics[task_name] = metrics
                    val_metric_history[task_name]["nmse"][-1] = metrics["nmse"]
                    val_metric_history[task_name]["psnr"][-1] = metrics["psnr"]
                    val_metric_history[task_name]["ssim"][-1] = metrics["ssim"]

            if len(all_region_metrics) > 0:
                mean_nmse = np.mean([m["nmse"] for m in all_region_metrics.values()])
                mean_psnr = np.mean([m["psnr"] for m in all_region_metrics.values()])
                mean_ssim = np.mean([m["ssim"] for m in all_region_metrics.values()])
                last_val_ssim = float(mean_ssim)

                logger.info(
                    f"[GLOBAL MEAN] epoch {epoch+1} -> "
                    f"nmse={mean_nmse:.4f}, psnr={mean_psnr:.4f}, ssim={mean_ssim:.4f}"
                )

            val_epochs.append(epoch + 1)
            save_val_metrics_plot(val_metric_history, val_epochs, args.model_dir)

        if local_rank == 0:
            save_training_history(
                train_loss_history,
                val_loss_history,
                val_epochs,
                val_metric_history,
                args.model_dir,
            )

            if last_val_ssim is not None and last_val_ssim > best_ssim:
                best_ssim = last_val_ssim
                torch.save(unet.module.state_dict() if dist.is_initialized() else unet.state_dict(),
                        f"{args.model_dir}/{str(args.model_filename).replace('.pt', f'_best_ssim.pt')}",
                )

            if epoch % args.diffusion_unet_train["save_epoch_freq"] == 0 or epoch == epochs[-1]:
                save_checkpoint(
                    epoch,
                    unet,
                    loss_torch_epoch,
                    args.noise_scheduler["num_train_timesteps"],
                    scale_factors,
                    args.model_dir,
                    args,
                )
        if dist.is_initialized():
            dist.barrier()

    if local_rank == 0:
        save_checkpoint(
            epoch,
            unet,
            loss_torch_epoch,
            args.noise_scheduler["num_train_timesteps"],
            scale_factors,
            args.model_dir,
            args,
            optimizer=optimizer,
            scheduler=lr_scheduler,
            grad_scaler=scaler,
        )

    if dist.is_initialized():
        dist.destroy_process_group()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Diffusion Model Training – Multi-District")
    parser.add_argument("--env_config", type=str, help="Path to environment configuration file")
    parser.add_argument("--model_config", type=str, help="Path to model training/inference configuration")
    parser.add_argument("--model_def", type=str, help="Path to model definition file")
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--no_amp", dest="amp", action="store_false")
    parser.add_argument("--split_mode", type=str, default="kfold", choices=["kfold", "loco"], help="Dataset split mode.")
    parser.add_argument("--holdout_center", type=str, default="A", choices=["A", "B", "C"], help="LOCO holdout center.")
    parser.add_argument("--dataset_tasks",type=str,default=None,help="List of tuples (region, mod_in, mod_out), e.g. \"[('Brain','mr','ct'), ('BraTS','t1n','t1c')]\"")
    args_cli = parser.parse_args()
    diff_model_train(
        args_cli.env_config,
        args_cli.model_config,
        args_cli.model_def,
        args_cli.num_gpus,
        args_cli.amp,
        dataset_tasks=args_cli.dataset_tasks,
        split_mode=args_cli.split_mode,
        holdout_center=args_cli.holdout_center,
    )
