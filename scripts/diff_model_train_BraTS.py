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

BODY_REGIONS = ["brain", "headneck", "pelvis", "abdomen", "thorax","brats"]
CT_WINDOW = dict(a_min=-1024.0, a_max=3000.0, b_min=0.0, b_max=1.0, clip=True)


REGION_TO_DATASET = {
    "brain": "2023",
    "pelvis": "2023",
    "headneck": "2025",
    "abdomen": "2025",
    "thorax": "2025",
    "brats": "brats"
}

DATASET_REGION_FOLDER = {
    "brain": "brain",
    "headneck": "HN",
    "pelvis": "pelvis",
    "abdomen": "AB",
    "thorax": "TH",
    "braTS": "brats"
    }

PREPROC_REGION_FOLDER = {
    "brain": "vae_preproc_brain_bucketed",
    "headneck": "vae_preproc_headneck_bucketed",
    "pelvis": "vae_preproc_pelvis_bucketed",
    "abdomen": "vae_preproc_abdomen_bucketed",
    "thorax": "vae_preproc_thorax_bucketed",
    "brats": "vae_preproc_brats"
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

OUT_MODALITY = {
    "CT": 1,
    "MR": 2,
}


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
   
    mod_in,mod_out = args.modality_transl

    buckets = {}
    
    logger.info("Analisi delle dimensioni dei campioni per il bucketing dinamico...")
    for entry in tqdm(file_dicts, desc="Scanning shapes"):
        # Controlliamo la shape sulla MRI (assumiamo CT abbia la stessa shape essendo coppie)
        shape = get_image_shape(entry[mod_in])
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
        if f"vae_latents_{region}" in lower or f"/{region}/" in lower or f"_{region}_" in lower:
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
    out = []
    for case_dir in sorted(p for p in root.rglob("*") if p.is_dir()):
        if (case_dir / f"{mod_out}.nii.gz").exists() and (case_dir / f"{mod_in}.nii.gz").exists():   #TODO: questo check è solo per SR, farne un altro per BraTS o toglierlo? 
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
    idx = 2 if dataset_tag == "2023" else 3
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


def _make_file_dicts(
    folders: list[str],
    include_image_paths: bool = False,
    embedding_root: str | Path | None = None,
    args=None,
) -> list[dict]:

    file_dicts: list[dict] = []

    for folder in folders:
        folder_path = Path(folder)

        mod_in, mod_out =  args.modality_transl

        file_entry = {    
            mod_in: str(folder_path / f"{mod_in}.nii.gz"),  #BraTS
            mod_out: str(folder_path / f"{mod_out}.nii.gz"),  #BraTS
        }

        if include_image_paths and args:

            case_id = folder_path.name

            region = infer_region_from_path(str(folder_path))

            preprocessed_base_dir = getattr(args, "preprocessed_base_dir", None)
            if preprocessed_base_dir:
                dataset_root = Path(preprocessed_base_dir) / PREPROC_REGION_FOLDER[region]
                case_raw_dir = dataset_root / case_id
            else:
                dataset_tag = REGION_TO_DATASET[region]
                if dataset_tag == "2023":
                    dataset_root = Path(args.data_base_dir_2023)
                elif dataset_tag == "2025":
                    dataset_root = Path(args.data_base_dir_2025)
                elif dataset_tag == "BraTS":
                    dataset_root = Path(args.data_base_dir_BraTS)
                subfolder = DATASET_REGION_FOLDER[region]
                case_raw_dir = dataset_root / subfolder / case_id

            mod_in_image_path = _find_first_with_ext(case_raw_dir, mod_in)
            mod_out_image_path = _find_first_with_ext(case_raw_dir, mod_out)
            #mask_image_path = _find_first_with_ext(case_raw_dir, "mask")  #TODO: BraTS non ha le mask come SR  ---> commentate tutte le righe con le maschere

            if not mod_in_image_path or not mod_out_image_path :
                raise FileNotFoundError(f"{mod_out}/{mod_in}/mask not found under {case_raw_dir}")

            file_entry[f"{mod_out}_image_path"] = str(mod_out_image_path)
            file_entry[f"{mod_in}_image_path"] = str(mod_in_image_path)
            #file_entry["mask_image_path"] = str(mask_image_path)
            #file_entry["mask_rel_path"] = mask_image_path.relative_to(dataset_root).as_posix() 
            file_entry["case_id"] = case_id

        file_entry["region"] = file_entry[mod_out]  
        file_entry["spacing"] = file_entry[mod_out] 
        file_entry["modality"] = file_entry[mod_out]  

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
        monai.transforms.LoadImaged(keys=[mod_out]),
        monai.transforms.EnsureChannelFirstd(keys=[mod_out]),
        monai.transforms.LoadImaged(keys=[mod_in]),
        monai.transforms.EnsureChannelFirstd(keys=[mod_in]),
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
            monai.transforms.Lambdad(keys="modality", func=lambda x: OUT_MODALITY['CT']), # TODO: Non ha senso cosi, poi andrà distinto per i vari task
        ]

    train_transforms = Compose(train_transforms_list)
    train_ds = monai.data.CacheDataset(
        data=train_files, transform=train_transforms, cache_rate=cache_rate, num_workers=num_workers
    )
    return DataLoader(
        train_ds, num_workers=6, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last
    )


def load_unet(args: argparse.Namespace, device: torch.device, logger: logging.Logger):
    unet = define_instance(args, "diffusion_unet_def").to(device)
    unet = torch.nn.SyncBatchNorm.convert_sync_batchnorm(unet)
    if dist.is_initialized():
        unet = DistributedDataParallel(unet, device_ids=[device], find_unused_parameters=True)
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


def calculate_scale_factors_dynamic(
    loaders: list[DataLoader],
    device: torch.device,
    logger: logging.Logger,
    mod_in: str,
    mod_out: str,
    max_batches: int = 10000,
) -> dict[str, torch.Tensor]:
    mod_out_vars = []
    mod_in_vars = []
    num_seen = 0
    
    for loader in loaders:
        if num_seen >= max_batches:
            break
        for batch in loader:
            if num_seen >= max_batches:
                break
            mod_out_lat = batch[mod_out].to(device)
            mod_in_lat = batch[mod_in].to(device)
            mod_out_vars.append(torch.var(mod_out_lat, unbiased=False))
            mod_in_vars.append(torch.var(mod_in_lat, unbiased=False))
            num_seen += 1
            
            del mod_in_lat, mod_out_lat
            torch.cuda.empty_cache()

    if not mod_out_vars or not mod_in_vars:
        logger.warning("No batches seen for scale factor computation; using scale=1.0.")
        mod_out_scale = torch.tensor(1.0, device=device)
        mod_in_scale = torch.tensor(1.0, device=device)
    else:
        mod_out_var = torch.stack(mod_out_vars).mean()
        mod_in_var = torch.stack(mod_in_vars).mean()
        mod_out_scale = 1 / torch.sqrt(mod_out_var)
        mod_in_scale = 1 / torch.sqrt(mod_in_var)
        logger.info(f"Scaling factors {mod_in}={mod_in_scale}, {mod_out}={mod_out_scale} (batches used={len(mod_out_vars)}).")
        
    scales = torch.stack([mod_out_scale, mod_in_scale])
    if dist.is_initialized():
        dist.barrier()
        dist.all_reduce(scales, op=torch.distributed.ReduceOp.AVG)
    return {mod_out: scales[0], mod_in: scales[1]}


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
    mod_in: str,
    mod_out: str,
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

        if include_body_region:
           region_tensor = train_data["region"].to(device) 

        if include_spacing:
           spacing_tensor = train_data["spacing"].to(device) 

        if include_modality:
            modality_tensor = train_data["modality"].to(device=device, dtype=torch.long)

        current_lr = optimizer.param_groups[0]["lr"]
        _iter += 1
        images_A = train_data[mod_in].to(device)
        images_B = train_data[mod_out].to(device)
        images_A = images_A * scale_factors[mod_in]
        images_B = images_B * scale_factors[mod_out]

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
    mod_in,mod_out = args.modality_transl
    unet_state_dict = unet.module.state_dict() if dist.is_initialized() else unet.state_dict()
    if optimizer is None and scheduler is None and grad_scaler is None:
        torch.save(
            {
                "epoch": epoch + 1,
                "loss": loss_torch_epoch,
                "num_train_timesteps": num_train_timesteps,
                f"scale_factor_{mod_out}": scale_factors[mod_out],
                f"scale_factor_{mod_in}": scale_factors[mod_in],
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
                f"scale_factor_{mod_out}": scale_factors[mod_out],
                f"scale_factor_{mod_in}": scale_factors[mod_in],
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
    mod_in: str,
    mod_out: str,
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
        mod_in_latents = val_data[mod_in].to(device)
        mod_in_latents = mod_in_latents * scale_factors[mod_in]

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
            recon_model = ReconModel(autoencoder=autoencoder, scale_factor=scale_factors[mod_out]).to(device)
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

        mod_out_image_path = val_data[f"{mod_out}_image_path"][0]

        gt_tensor = torch.Tensor(nib.load(mod_out_image_path).get_fdata())
        if mod_out == 'ct':
            gt_tensor = (gt_tensor - CT_WINDOW["a_min"]) / (CT_WINDOW["a_max"] - CT_WINDOW["a_min"])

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


def save_val_metrics_plot(
    val_metric_history: dict[str, dict[str, list[float]]],
    val_epochs: list[int],
    output_dir: str | Path,
):
    if not val_metric_history or not val_epochs:
        return

    metrics = ["nmse", "psnr", "ssim"]
    regions = list(val_metric_history.keys())
    colors = ["blue", "red", "green", "purple", "orange"]

    for metric_name in metrics:
        plt.figure(figsize=(8, 5))

        for region, color in zip(regions, colors):
            values = val_metric_history[region][metric_name]
            if len(values) == 0:
                continue

            plt.plot(
                val_epochs,
                values,
                label=region,
                linewidth=2,
                color=color,
            )

        plt.xlabel("Epoch")
        plt.ylabel(metric_name.upper())
        plt.title(f"{metric_name.upper()} across body regions")
        plt.grid(True, linestyle="--", alpha=0.3)
        plt.legend()

        out_path = Path(output_dir) / f"{metric_name}_regions.png"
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


def save_val_metrics_plot(
    val_metric_history: dict[str, dict[str, list[float]]],
    val_epochs: list[int],
    output_dir: str | Path,
):
    if not val_metric_history or not val_epochs:
        return

    metrics = ["nmse", "psnr", "ssim"]
    regions = list(val_metric_history.keys())
    colors = ["blue", "red", "green", "purple", "orange"]

    for metric_name in metrics:
        plt.figure(figsize=(8, 5))

        for region, color in zip(regions, colors):
            values = val_metric_history[region][metric_name]
            if len(values) == 0:
                continue

            plt.plot(
                val_epochs,
                values,
                label=region,
                linewidth=2,
                color=color,
            )

        plt.xlabel("Epoch")
        plt.ylabel(metric_name.upper())
        plt.title(f"{metric_name.upper()} across body regions")
        plt.grid(True, linestyle="--", alpha=0.3)
        plt.legend()

        out_path = Path(output_dir) / f"val_{metric_name}.png"
        plt.savefig(out_path, bbox_inches="tight")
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
    modality_transl = ('mr', 'ct')  #TODO
) -> None:
    args = load_config(env_config_path, model_config_path, model_def_path)
    args.modality_transl = modality_transl #BraTS
    mod_in, mod_out = args.modality_transl
    local_rank, world_size, device = initialize_distributed(num_gpus)
    logger = setup_logging("training")
    logger.info(f"Using {device} of {world_size}")

    if local_rank == 0:
        logger.info(f"[config] ckpt_folder -> {args.model_dir}.")
        logger.info(f"[config] lr -> {args.diffusion_unet_train['lr']}.")
        logger.info(f"[config] num_epochs -> {args.diffusion_unet_train['n_epochs']}.")
        logger.info(f"[config] num_train_timesteps -> {args.noise_scheduler['num_train_timesteps']}.")

        Path(args.model_dir).mkdir(parents=True, exist_ok=True)

    selected_regions = [r.strip() for r in args_cli.regions.split(",") if r.strip()]
    logger.info(f"Using regions: {selected_regions}")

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
    split_mode = args_cli.split_mode
    holdout_center = args_cli.holdout_center
    logger.info(f"Split mode: {split_mode}, holdout_center: {holdout_center}")

    train_all_regions = []
    val_files_per_region: dict[str, list[dict]] = {}

    for region in selected_regions:
        ds_tag = REGION_TO_DATASET.get(region, "2025")
        
        if ds_tag == "2023":
            dataset_root = Path(args.data_base_dir_2023)
        elif ds_tag == "2025":
            dataset_root = Path(args.data_base_dir_2025)
        elif ds_tag == "BraTS":
            dataset_root = Path(args.data_base_dir_BraTS)

        emb_root = Path(args.embedding_base_dir_all)
        emb_region = emb_root / f"vae_latents_{region}"

        folders = collect_ct_mri_pairs(str(emb_region), mod_in=mod_in, mod_out=mod_out)

        if split_mode == "loco":
            train_r, val_r, test_r = split_dataset_loco(
                folders,
                dataset_tag=ds_tag,
                holdout_center=holdout_center,
                val_ratio=val_ratio,
                logger=logger,
            )
        else:
            train_r, val_r, test_r = split_dataset(
                folders,
                cv_splits=cv_splits,
                fold_index=fold_index,
                val_ratio=val_ratio
            )

        train_all_regions.extend(train_r)

        val_files_per_region[region] = _make_file_dicts(
            val_r,
            include_image_paths=True,
            embedding_root=args.embedding_base_dir_all,
            args=args,
        )

    if local_rank == 0:
        logger.info(f"Total training folders collected: {len(train_all_regions)}")

    if dist.is_initialized():
        train_all_regions = partition_dataset(
            data=train_all_regions, 
            shuffle=True,
            num_partitions=dist.get_world_size(), 
            even_divisible=False
        )[local_rank]

    train_files_all = _make_file_dicts(train_all_regions, args=args)
    batch_size = args.diffusion_unet_train["batch_size"]
    num_train_samples = len(train_files_all)
    steps_per_epoch = math.ceil(num_train_samples / batch_size)

    buckets_data = create_dynamic_buckets(train_files_all, batch_size, logger, args)

    bucket_loaders = []
    for bucket_data in buckets_data:
        if not bucket_data:
            continue
        
        #mod_in, mod_out = args_cli.modality_transl
    
        loader = prepare_data(
            bucket_data,
            device,
            args.diffusion_unet_train["cache_rate"],
            mod_out=mod_out,
            mod_in=mod_in,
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
        for region, vf in val_files_per_region.items():
            if len(vf) == 0:
                continue
            val_loaders[region] = prepare_data(
                vf,
                device,
                args.diffusion_unet_train["cache_rate"],
                mod_out=mod_out,
                mod_in=mod_in,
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
        mod_out=mod_out,
        mod_in=mod_in
    )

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
    val_metric_history = {region: {"nmse": [], "psnr": [], "ssim": []} for region in selected_regions}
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
            mod_in,
            mod_out,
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

            for region in selected_regions:
                if region not in val_loaders:
                    continue

                metrics = evaluate_validation_set(
                    epoch,
                    unet,
                    val_loaders[region],
                    autoencoder,
                    val_noise_scheduler,
                    scale_factors,
                    num_val_inference_steps,
                    ssim_metric,
                    device,
                    logger,
                    mod_in=mod_in,
                    mod_out=mod_out,
                    amp=amp,
                    region_name=region,
                    include_body_region=include_body_region,
                    include_spacing=include_spacing,
                    include_modality=include_modality
                )

                if metrics is not None:
                    all_region_metrics[region] = metrics
                    val_metric_history[region]["nmse"].append(metrics["nmse"])
                    val_metric_history[region]["psnr"].append(metrics["psnr"])
                    val_metric_history[region]["ssim"].append(metrics["ssim"])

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
    parser.add_argument("--regions", type=str, default="brain,headneck,pelvis,abdomen,thorax", help="Comma-separated list of body regions to use (default: all).")
    parser.add_argument("--split_mode", type=str, default="kfold", choices=["kfold", "loco"], help="Dataset split mode.")
    parser.add_argument("--holdout_center", type=str, default="A", choices=["A", "B", "C"], help="LOCO holdout center.")
    parser.add_argument("--modality_transl", nargs=2, default=("mr", "ct"), metavar=("MOD_IN", "MOD_OUT"), help="If set: use MRI-to-MRI translation, e.g. --mri_transl t1n t1c")
    args_cli = parser.parse_args()
    diff_model_train(args_cli.env_config, args_cli.model_config, args_cli.model_def, args_cli.num_gpus, args_cli.amp, args_cli.modality_transl)
