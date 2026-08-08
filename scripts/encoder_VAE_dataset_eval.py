#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from monai.metrics import SSIMMetric
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    MapTransform,
    Orientationd,
    ScaleIntensityRanged,
    ScaleIntensityRangePercentilesd,
    SpatialPadd,
)
from tqdm import tqdm

from diff_model_setting import load_config
from utils import define_instance


MRI_PERCENTILES = dict(lower=0.0, upper=99.5, b_min=0.0, b_max=1.0, clip=True)
CT_WINDOW = dict(a_min=-1024.0, a_max=3000.0, b_min=0.0, b_max=1.0, clip=True)

CAP_Z, CAP_Y, CAP_X = 256, 512, 512
NEAREST_THRESHOLD = 32
SPECIAL_CASE = "1ABB151"

ENV_CONFIG = "configs/environment_maisi_diff_model_train.json"
MODEL_CONFIG = "configs/config_maisi_diff_model.json"
MODEL_DEF = "configs/config_maisi_translation.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = torch.cuda.is_available()
BRATS_KEYS = ["t1n", "t1c", "t2w", "t2f"]


@dataclass(frozen=True)
class PairCasePaths:
    case_id: str
    image_a: Path
    image_b: Path
    mask: Optional[Path] = None


@dataclass(frozen=True)
class BratsCasePaths:
    case_id: str
    t1n: Path
    t1c: Path
    t2w: Path
    t2f: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified MAISI VAE preprocessing and latent extraction entrypoint."
    )
    parser.add_argument(
        "--task-family",
        choices=["synthrad_mr_ct", "brats_mri", "synthrad_cbct_ct"],
        required=True,
        help="Select the preprocessing/extraction pipeline to run.",
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--preprocessed-dir", type=Path, required=True)
    parser.add_argument("--latents-dir", type=Path, required=True)
    parser.add_argument("--env-config", type=str, default=ENV_CONFIG)
    parser.add_argument("--model-config", type=str, default=MODEL_CONFIG)
    parser.add_argument("--model-def", type=str, default=MODEL_DEF)
    parser.add_argument(
        "--target-size",
        type=int,
        nargs="+",
        metavar="SIZE",
        default=(256, 256, 256),
        help="Used by brats_mri: one value for a cube or three values for (X Y Z).",
    )
    parser.add_argument(
        "--percentile",
        type=float,
        default=99.5,
        help="Used by brats_mri: robust patient-wise percentile reference.",
    )
    parser.add_argument(
        "--ignore-zeros",
        action="store_true",
        help="Used by brats_mri: compute percentile on voxels > 0 only.",
    )
    return parser.parse_args()


def ensure_numpy_affine(meta) -> np.ndarray:
    affine = meta.get("affine")
    if affine is None:
        return np.eye(4, dtype=np.float32)
    if isinstance(affine, torch.Tensor):
        affine = affine.cpu().numpy()
    return np.asarray(affine, dtype=np.float32)


def save_volume(tensor: torch.Tensor, affine: np.ndarray, outdir: Path, case_id: str, name: str) -> Path:
    safe = case_id.replace("/", "__")
    outpath = outdir / safe / f"{name}.nii.gz"
    outpath.parent.mkdir(parents=True, exist_ok=True)
    arr = tensor.squeeze(0).numpy().astype(np.float32)
    nib.save(nib.Nifti1Image(arr, affine), str(outpath))
    return outpath


def save_latents(latents: torch.Tensor, latents_dir: Path, case_id: str, modality: str) -> Path:
    safe = case_id.replace("/", "__")
    outpath = latents_dir / safe / f"{modality}.nii.gz"
    outpath.parent.mkdir(parents=True, exist_ok=True)
    arr = latents.permute(1, 2, 3, 0).numpy().astype(np.float32)
    nib.save(nib.Nifti1Image(arr, np.eye(4)), str(outpath))
    return outpath


def load_autoencoder(cfg, device: torch.device) -> torch.nn.Module:
    autoencoder = define_instance(cfg, "autoencoder_def").to(device)
    state_dict = torch.load(cfg.trained_autoencoder_path, map_location=device, weights_only=True)
    autoencoder.load_state_dict(state_dict, strict=True)
    autoencoder.eval()
    autoencoder.requires_grad_(False)
    return autoencoder


def compute_metrics(original: torch.Tensor, reconstructed: torch.Tensor, ssim_metric: SSIMMetric) -> Dict[str, float]:
    diff = reconstructed.numpy() - original.numpy()
    mse = float(np.mean(diff ** 2))
    var = float(np.var(original.numpy()))
    nmse = float(mse / var) if var > 0 else float("inf")
    if mse <= 0:
        psnr = float("inf")
    else:
        rng = float(original.numpy().max() - original.numpy().min())
        if rng == 0:
            rng = 1.0
        psnr = 20 * np.log10(max(1.0, rng)) - 10 * np.log10(mse)
    with torch.no_grad():
        ssim = ssim_metric(reconstructed.unsqueeze(0), original.unsqueeze(0)).item()
    return {"mse": mse, "nmse": nmse, "psnr": psnr, "ssim": ssim}


def encode_and_reconstruct(autoencoder, image01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = image01.unsqueeze(0).to(DEVICE)
    amp_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16) if USE_AMP else nullcontext()
    with torch.inference_mode(), amp_ctx:
        lat = autoencoder.encode_stage_2_inputs(x)
        dec = autoencoder.decode_stage_2_outputs(lat)
    return lat.squeeze(0).float().cpu(), dec.squeeze(0).float().cpu()


def evaluate(autoencoder, tensor: torch.Tensor, modality: str, ssim_metric: SSIMMetric):
    data = {"image": tensor}
    if modality in {"ct", "cbct"}:
        data = Compose([ScaleIntensityRanged(keys="image", **CT_WINDOW)])(data)
    elif modality == "mr":
        data = Compose([ScaleIntensityRangePercentilesd(keys="image", **MRI_PERCENTILES)])(data)
    else:
        raise ValueError(f"Unsupported modality '{modality}'.")
    image = data["image"]
    lat, dec = encode_and_reconstruct(autoencoder, image)
    if modality in {"ct", "cbct"}:
        dec = dec.clamp(CT_WINDOW["b_min"], CT_WINDOW["b_max"])
    orig = image.float().cpu()
    return compute_metrics(orig, dec, ssim_metric), orig, dec, lat


def _find_first(case_dir: Path, stem: str) -> Optional[Path]:
    for ext in (".nii.gz", ".nii", ".mha"):
        candidate = case_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def find_synthrad_pair_cases(root: Path, image_a_name: str, image_b_name: str, with_mask: bool = True) -> List[PairCasePaths]:
    out: List[PairCasePaths] = []
    for case_dir in sorted([p for p in root.rglob("*") if p.is_dir() and "__MACOSX" not in p.parts]):
        image_a = _find_first(case_dir, image_a_name)
        image_b = _find_first(case_dir, image_b_name)
        mask = _find_first(case_dir, "mask") if with_mask else None
        if image_a and image_b and ((mask is not None) if with_mask else True):
            rel = case_dir.relative_to(root).as_posix()
            out.append(PairCasePaths(case_id=rel, image_a=image_a, image_b=image_b, mask=mask))
    return out


def find_brats_cases(root: Path) -> List[BratsCasePaths]:
    out: List[BratsCasePaths] = []
    for case_dir in sorted([p for p in root.rglob("*") if p.is_dir() and "__MACOSX" not in p.parts]):
        prefix = case_dir.name
        found = {}
        for stem in BRATS_KEYS:
            for ext in (".nii.gz", ".nii", ".mha"):
                candidate = case_dir / f"{prefix}-{stem}{ext}"
                if candidate.exists() and candidate.is_file():
                    found[stem] = candidate
                    break
        if len(found) == len(BRATS_KEYS):
            rel = case_dir.relative_to(root).as_posix()
            out.append(BratsCasePaths(case_id=rel, **found))
    return out


def _nearest_or_ceil_128(x: int, threshold: int, force_floor: bool = False):
    low = (x // 128) * 128
    high = int(math.ceil(x / 128) * 128)
    if force_floor and low > 0:
        return low, (x - low), True
    if low > 0 and abs(x - low) < threshold:
        return low, (x - low), True
    return high, 0, False


def _cap_and_bucket_len(length: int, cap: int, threshold: int, force_floor: bool = False):
    removed_cap = max(length - cap, 0)
    capped = min(length, cap)
    target, removed_round, _ = _nearest_or_ceil_128(capped, threshold, force_floor=force_floor)
    removed_total = removed_cap + removed_round
    left = removed_round // 2 if removed_round > 0 else 0
    right = removed_round - left if removed_round > 0 else 0
    return target, removed_total, left, right


def _bbox_from_mask(mask_xyz: np.ndarray):
    coords = np.where(mask_xyz > 0)
    if coords[0].size == 0:
        return None
    xmin, xmax = int(coords[0].min()), int(coords[0].max())
    ymin, ymax = int(coords[1].min()), int(coords[1].max())
    zmin, zmax = int(coords[2].min()), int(coords[2].max())
    return zmin, zmax, ymin, ymax, xmin, xmax


def _crop_or_pad_center_xyz(vol: torch.Tensor, start_xyz, end_xyz, pad_value: float):
    _, dim_x, dim_y, dim_z = vol.shape
    sx, sy, sz = start_xyz
    ex, ey, ez = end_xyz
    pad_before_x = max(0, -sx)
    pad_before_y = max(0, -sy)
    pad_before_z = max(0, -sz)
    pad_after_x = max(0, ex - dim_x)
    pad_after_y = max(0, ey - dim_y)
    pad_after_z = max(0, ez - dim_z)
    sx0 = max(0, sx)
    sy0 = max(0, sy)
    sz0 = max(0, sz)
    ex0 = min(dim_x, ex)
    ey0 = min(dim_y, ey)
    ez0 = min(dim_z, ez)
    cropped = vol[:, sx0:ex0, sy0:ey0, sz0:ez0]
    if any(v > 0 for v in [pad_before_z, pad_after_z, pad_before_y, pad_after_y, pad_before_x, pad_after_x]):
        cropped = F.pad(
            cropped,
            pad=(pad_before_z, pad_after_z, pad_before_y, pad_after_y, pad_before_x, pad_after_x),
            mode="constant",
            value=float(pad_value),
        )
    return cropped


class BucketCropPadFromMaskd(MapTransform):
    def __init__(self, keys, mask_key: str, image_a_key: str, image_b_key: str, image_a_pad: float, image_b_pad: float):
        super().__init__(keys)
        self.mask_key = mask_key
        self.image_a_key = image_a_key
        self.image_b_key = image_b_key
        self.image_a_pad = image_a_pad
        self.image_b_pad = image_b_pad

    def __call__(self, data):
        d = dict(data)
        mask = d[self.mask_key]
        image_a = d[self.image_a_key]
        image_b = d[self.image_b_key]
        mask_np = mask[0].detach().cpu().numpy()
        bb = _bbox_from_mask(mask_np)
        if bb is None:
            return d
        zmin, zmax, ymin, ymax, xmin, xmax = bb
        info_z = zmax - zmin + 1
        info_y = ymax - ymin + 1
        info_x = xmax - xmin + 1
        cid = d.get("case_id", "")
        mask_rel = d.get("mask_rel_path", "")
        force_floor_y = (SPECIAL_CASE in cid) or (SPECIAL_CASE in mask_rel)
        tz, zrem, zl, zr = _cap_and_bucket_len(info_z, CAP_Z, NEAREST_THRESHOLD, force_floor=False)
        ty, yrem, yl, yr = _cap_and_bucket_len(info_y, CAP_Y, NEAREST_THRESHOLD, force_floor=force_floor_y)
        tx, xrem, xl, xr = _cap_and_bucket_len(info_x, CAP_X, NEAREST_THRESHOLD, force_floor=False)
        d["bucket_zyx"] = (int(tz), int(ty), int(tx))
        cx = (xmin + xmax) / 2.0
        cy = (ymin + ymax) / 2.0
        cz = (zmin + zmax) / 2.0
        start_x = int(round(cx - tx / 2.0))
        start_y = int(round(cy - ty / 2.0))
        start_z = int(round(cz - tz / 2.0))
        end_x = start_x + tx
        end_y = start_y + ty
        end_z = start_z + tz
        d[self.image_a_key] = _crop_or_pad_center_xyz(
            image_a, (start_x, start_y, start_z), (end_x, end_y, end_z), self.image_a_pad
        )
        d[self.image_b_key] = _crop_or_pad_center_xyz(
            image_b, (start_x, start_y, start_z), (end_x, end_y, end_z), self.image_b_pad
        )
        d[self.mask_key] = _crop_or_pad_center_xyz(mask, (start_x, start_y, start_z), (end_x, end_y, end_z), 0.0)
        if (zrem + yrem + xrem) > 0:
            tag = " [SPECIAL FLOOR Y]" if force_floor_y else ""
            print(
                f"[BUCKET]{tag} {cid} | info(Z,Y,X)=({info_z},{info_y},{info_x}) -> final=({tz},{ty},{tx}) | "
                f"removed_z={zrem} (round L={zl},R={zr}) | removed_y={yrem} (round L={yl},R={yr}) | "
                f"removed_x={xrem} (round L={xl},R={xr})"
            )
        return d


def build_synthrad_preprocess(image_a_key: str, image_b_key: str, image_a_pad: float, image_b_pad: float, scale_ct_on: str):
    return Compose([
        LoadImaged(keys=[image_a_key, image_b_key, "mask"]),
        EnsureChannelFirstd(keys=[image_a_key, image_b_key, "mask"]),
        Orientationd(keys=[image_a_key, image_b_key, "mask"], axcodes="RAS"),
        EnsureTyped(keys=[image_a_key, image_b_key, "mask"], dtype=torch.float32, track_meta=True),
        BucketCropPadFromMaskd(
            keys=[image_a_key, image_b_key, "mask"],
            mask_key="mask",
            image_a_key=image_a_key,
            image_b_key=image_b_key,
            image_a_pad=image_a_pad,
            image_b_pad=image_b_pad,
        ),
        ScaleIntensityRanged(keys=[scale_ct_on], **CT_WINDOW),
    ])


def build_brats_preprocess(target_size):
    return Compose([
        LoadImaged(keys=BRATS_KEYS),
        EnsureChannelFirstd(keys=BRATS_KEYS),
        Orientationd(keys=BRATS_KEYS, axcodes="RAS"),
        EnsureTyped(keys=BRATS_KEYS, dtype=torch.float32, track_meta=True),
        SpatialPadd(keys=BRATS_KEYS, spatial_size=tuple(target_size), mode="constant", value=0.0),
    ])


def robust_global_ref_percentile(vols: Dict[str, torch.Tensor], q: float, ignore_zeros: bool, eps: float = 1e-8) -> float:
    refs: List[float] = []
    qi = float(q) / 100.0
    for tensor in vols.values():
        x = tensor.detach().float().cpu().view(-1)
        if ignore_zeros:
            x = x[x > 0]
        if x.numel() == 0:
            refs.append(0.0)
            continue
        value = float(torch.quantile(x, qi).item())
        refs.append(value if np.isfinite(value) else 0.0)
    ref = float(max(refs)) if refs else 0.0
    if (not np.isfinite(ref)) or ref <= eps:
        return 0.0
    return ref


def normalize_patient_by_global_ref(vols: Dict[str, torch.Tensor], global_ref: float) -> Dict[str, torch.Tensor]:
    if global_ref <= 0.0:
        return vols
    return {key: (tensor / global_ref).clamp(0.0, 1.0) for key, tensor in vols.items()}


def write_bucket_assignment(latents_dir: Path, case_id: str, bucket) -> None:
    csv_path = latents_dir / "bucket_assignments.csv"
    write_header = (not csv_path.exists()) or (csv_path.stat().st_size == 0)
    with open(csv_path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["case_id", "bucket_zyx"])
        if write_header:
            writer.writeheader()
        writer.writerow({"case_id": case_id, "bucket_zyx": str(tuple(bucket))})


def run_synthrad_mr_ct(args: argparse.Namespace, autoencoder, ssim_metric: SSIMMetric) -> None:
    preprocess = build_synthrad_preprocess("mr", "ct", 0.0, CT_WINDOW["a_min"], "ct")
    cases = find_synthrad_pair_cases(args.dataset_root, "mr", "ct", with_mask=True)
    print(f"Found {len(cases)} cases.")
    all_results = []
    for case in tqdm(cases):
        safe = case.case_id.replace("/", "__")
        expected = [
            args.preprocessed_dir / safe / "mr.nii.gz",
            args.preprocessed_dir / safe / "ct.nii.gz",
            args.preprocessed_dir / safe / "mask.nii.gz",
            args.latents_dir / safe / "mr.nii.gz",
            args.latents_dir / safe / "ct.nii.gz",
            args.latents_dir / safe / "mask.nii.gz",
        ]
        if all(path.exists() for path in expected):
            continue
        data = preprocess({
            "mr": str(case.image_a),
            "ct": str(case.image_b),
            "mask": str(case.mask),
            "case_id": case.case_id,
            "mask_rel_path": str(case.mask.relative_to(args.dataset_root)),
        })
        write_bucket_assignment(args.latents_dir, case.case_id, data["bucket_zyx"])
        mr_tensor = data["mr"]
        ct_tensor = data["ct"]
        mask = data["mask"].float()
        ct_tensor = ct_tensor * (CT_WINDOW["a_max"] - CT_WINDOW["a_min"]) + CT_WINDOW["a_min"]
        affine = ensure_numpy_affine(ct_tensor.meta)
        save_volume(mr_tensor, affine, args.preprocessed_dir, case.case_id, "mr")
        save_volume(ct_tensor, affine, args.preprocessed_dir, case.case_id, "ct")
        save_volume(mask, affine, args.preprocessed_dir, case.case_id, "mask")
        mask_lat = F.avg_pool3d(mask.unsqueeze(0), kernel_size=(4, 4, 4), stride=(4, 4, 4)).squeeze(0).clamp(0.0, 1.0)
        save_latents(torch.flip(mask_lat, dims=[1, 2]), args.latents_dir, case.case_id, "mask")
        mr_metrics, _, _, mr_lat = evaluate(autoencoder, mr_tensor, "mr", ssim_metric)
        ct_metrics, _, _, ct_lat = evaluate(autoencoder, ct_tensor, "ct", ssim_metric)
        save_latents(mr_lat, args.latents_dir, case.case_id, "mr")
        save_latents(ct_lat, args.latents_dir, case.case_id, "ct")
        all_results.extend([("mr", mr_metrics), ("ct", ct_metrics)])
    _print_summary(all_results, ["mr", "ct"])


def run_synthrad_cbct_ct(args: argparse.Namespace, autoencoder, ssim_metric: SSIMMetric) -> None:
    preprocess = build_synthrad_preprocess("cbct", "ct", CT_WINDOW["a_min"], CT_WINDOW["a_min"], "ct")
    cases = find_synthrad_pair_cases(args.dataset_root, "cbct", "ct", with_mask=True)
    print(f"Found {len(cases)} cases.")
    all_results = []
    for case in tqdm(cases):
        safe = case.case_id.replace("/", "__")
        expected = [
            args.preprocessed_dir / safe / "cbct.nii.gz",
            args.preprocessed_dir / safe / "ct.nii.gz",
            args.preprocessed_dir / safe / "mask.nii.gz",
            args.latents_dir / safe / "cbct.nii.gz",
            args.latents_dir / safe / "ct.nii.gz",
            args.latents_dir / safe / "mask.nii.gz",
        ]
        if all(path.exists() for path in expected):
            continue
        data = preprocess({
            "cbct": str(case.image_a),
            "ct": str(case.image_b),
            "mask": str(case.mask),
            "case_id": case.case_id,
            "mask_rel_path": str(case.mask.relative_to(args.dataset_root)),
        })
        write_bucket_assignment(args.latents_dir, case.case_id, data["bucket_zyx"])
        cbct_tensor = data["cbct"]
        ct_tensor = data["ct"]
        mask = data["mask"].float()
        ct_tensor = ct_tensor * (CT_WINDOW["a_max"] - CT_WINDOW["a_min"]) + CT_WINDOW["a_min"]
        affine = ensure_numpy_affine(ct_tensor.meta)
        save_volume(cbct_tensor, affine, args.preprocessed_dir, case.case_id, "cbct")
        save_volume(ct_tensor, affine, args.preprocessed_dir, case.case_id, "ct")
        save_volume(mask, affine, args.preprocessed_dir, case.case_id, "mask")
        mask_lat = F.avg_pool3d(mask.unsqueeze(0), kernel_size=(4, 4, 4), stride=(4, 4, 4)).squeeze(0).clamp(0.0, 1.0)
        save_latents(torch.flip(mask_lat, dims=[1, 2]), args.latents_dir, case.case_id, "mask")
        cbct_metrics, _, _, cbct_lat = evaluate(autoencoder, cbct_tensor, "cbct", ssim_metric)
        ct_metrics, _, _, ct_lat = evaluate(autoencoder, ct_tensor, "ct", ssim_metric)
        save_latents(cbct_lat, args.latents_dir, case.case_id, "cbct")
        save_latents(ct_lat, args.latents_dir, case.case_id, "ct")
        all_results.extend([("cbct", cbct_metrics), ("ct", ct_metrics)])
    _print_summary(all_results, ["cbct", "ct"])


def run_brats_mri(args: argparse.Namespace, autoencoder, ssim_metric: SSIMMetric) -> None:
    target_size = tuple([args.target_size[0]] * 3) if len(args.target_size) == 1 else tuple(args.target_size)
    preprocess = build_brats_preprocess(target_size)
    cases = find_brats_cases(args.dataset_root)
    print(f"Found {len(cases)} cases.")
    metrics_csv = args.latents_dir / "recon_metrics.csv"
    write_header = (not metrics_csv.exists()) or (metrics_csv.stat().st_size == 0)
    all_results = []
    with open(metrics_csv, "a", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["case_id", "modality", "global_ref", "mse", "nmse", "psnr", "ssim"],
        )
        if write_header:
            writer.writeheader()
        for case in tqdm(cases):
            safe = case.case_id.replace("/", "__")
            expected_pre = [args.preprocessed_dir / safe / f"{key}.nii.gz" for key in BRATS_KEYS]
            expected_lat = [args.latents_dir / safe / f"{key}.nii.gz" for key in BRATS_KEYS]
            if all(path.exists() for path in expected_pre + expected_lat):
                continue
            data = preprocess({
                "t1n": str(case.t1n),
                "t1c": str(case.t1c),
                "t2w": str(case.t2w),
                "t2f": str(case.t2f),
                "case_id": case.case_id,
            })
            affine = ensure_numpy_affine(data["t1n"].meta)
            patient_vols = {key: data[key] for key in BRATS_KEYS}
            global_ref = robust_global_ref_percentile(patient_vols, float(args.percentile), bool(args.ignore_zeros))
            patient_vols_01 = normalize_patient_by_global_ref(patient_vols, global_ref)
            for mod in BRATS_KEYS:
                pre_path = args.preprocessed_dir / safe / f"{mod}.nii.gz"
                lat_path = args.latents_dir / safe / f"{mod}.nii.gz"
                if pre_path.exists() and lat_path.exists():
                    continue
                img01 = patient_vols_01[mod]
                save_volume(img01, affine, args.preprocessed_dir, case.case_id, mod)
                lat, rec = encode_and_reconstruct(autoencoder, img01)
                save_latents(lat, args.latents_dir, case.case_id, mod)
                rec = rec.clamp(0.0, 1.0)
                metrics = compute_metrics(img01.cpu(), rec.cpu(), ssim_metric)
                all_results.append((mod, metrics))
                writer.writerow({"case_id": case.case_id, "modality": mod, "global_ref": float(global_ref), **metrics})
                handle.flush()
    _print_summary(all_results, BRATS_KEYS)


def _print_summary(all_results, modalities: List[str]) -> None:
    if not all_results:
        print("No new cases processed.")
        return
    print("\n===== AVERAGE METRICS =====")
    for modality in modalities:
        vals_mod = [metrics for mod, metrics in all_results if mod == modality]
        if not vals_mod:
            continue
        summary = {key: float(np.mean([item[key] for item in vals_mod])) for key in vals_mod[0].keys()}
        print(f"{modality}: " + ", ".join(f"{key}={value:.6f}" for key, value in summary.items()))


def main() -> None:
    args = parse_args()
    args.preprocessed_dir.mkdir(parents=True, exist_ok=True)
    args.latents_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.env_config, args.model_config, args.model_def)
    autoencoder = load_autoencoder(cfg, DEVICE)
    ssim_metric = SSIMMetric(spatial_dims=3, data_range=1.0)
    if args.task_family == "synthrad_mr_ct":
        run_synthrad_mr_ct(args, autoencoder, ssim_metric)
    elif args.task_family == "synthrad_cbct_ct":
        run_synthrad_cbct_ct(args, autoencoder, ssim_metric)
    elif args.task_family == "brats_mri":
        run_brats_mri(args, autoencoder, ssim_metric)
    else:
        raise ValueError(f"Unsupported task family '{args.task_family}'.")


if __name__ == "__main__":
    main()
