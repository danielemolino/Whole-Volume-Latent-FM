from __future__ import annotations

import csv
from pathlib import Path

import nibabel as nib
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

CT_WINDOW = dict(a_min=-1024.0, a_max=3000.0, b_min=0.0, b_max=1.0, clip=True)
DISTRICTS = ["brain", "pelvis", "abdomen", "headneck", "thorax"]
STAGE_DIRNAME = "stage2_t2wPred_to_ct"
DEFAULT_SYNTH_ROOT = Path(
    "/mimer/NOBACKUP/groups/naiss2023-6-336/azoboli/predictions/"
    "train_brats_multitask_sR_to_CT/Synth"
)


def compute_metrics(gt: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    gt_np = np.asarray(gt, dtype=np.float32).squeeze()
    pred_np = np.asarray(pred, dtype=np.float32).squeeze()
    var = float(np.var(gt_np))
    mse = float(np.mean((gt_np - pred_np) ** 2))
    nmse = float(mse / var) if var > 0 else float("inf")
    psnr = float(peak_signal_noise_ratio(gt_np, pred_np, data_range=1.0))
    ssim = float(structural_similarity(gt_np, pred_np, data_range=1.0))
    return {"psnr": psnr, "ssim": ssim, "nmse": nmse}


def normalize_ct(array: np.ndarray) -> np.ndarray:
    normalized = (array.astype(np.float32) - CT_WINDOW["a_min"]) / (
        CT_WINDOW["a_max"] - CT_WINDOW["a_min"]
    )
    if CT_WINDOW["clip"]:
        normalized = np.clip(normalized, CT_WINDOW["b_min"], CT_WINDOW["b_max"])
    return normalized


def load_nifti(path: Path) -> np.ndarray:
    return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float32)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def collect_case_metrics(stage_dir: Path, district: str) -> list[dict]:
    rows: list[dict] = []
    for case_dir in sorted(p for p in stage_dir.iterdir() if p.is_dir()):
        ct_path = case_dir / "ct.nii.gz"
        pred_path = case_dir / "pred.nii.gz"
        if not ct_path.exists() or not pred_path.exists():
            continue

        gt = normalize_ct(load_nifti(ct_path))
        pred = normalize_ct(load_nifti(pred_path))
        metrics = compute_metrics(gt, pred)
        rows.append(
            {
                "district": district,
                "case_id": case_dir.name,
                "ct_path": str(ct_path),
                "pred_path": str(pred_path),
                "psnr": metrics["psnr"],
                "ssim": metrics["ssim"],
                "nmse": metrics["nmse"],
            }
        )
    return rows


def summarize_metrics(rows: list[dict], district: str) -> dict:
    if not rows:
        return {
            "district": district,
            "num_cases": 0,
            "mean_psnr": float("nan"),
            "mean_ssim": float("nan"),
            "mean_nmse": float("nan"),
        }

    return {
        "district": district,
        "num_cases": len(rows),
        "mean_psnr": float(np.mean([float(r["psnr"]) for r in rows])),
        "mean_ssim": float(np.mean([float(r["ssim"]) for r in rows])),
        "mean_nmse": float(np.mean([float(r["nmse"]) for r in rows])),
    }


def main() -> None:
    synth_root = DEFAULT_SYNTH_ROOT
    if not synth_root.exists():
        raise FileNotFoundError(f"Synth root not found: {synth_root}")

    per_case_fields = ["district", "case_id", "ct_path", "pred_path", "psnr", "ssim", "nmse"]
    mean_fields = ["district", "num_cases", "mean_psnr", "mean_ssim", "mean_nmse"]

    for district in DISTRICTS:
        district_dir = synth_root / district
        stage_dir = district_dir / STAGE_DIRNAME
        if not stage_dir.exists():
            raise FileNotFoundError(f"Stage directory not found: {stage_dir}")

        rows = collect_case_metrics(stage_dir, district)
        summary = summarize_metrics(rows, district)

        per_case_csv = district_dir / f"{STAGE_DIRNAME}_metrics.csv"
        mean_csv = district_dir / f"{STAGE_DIRNAME}_metrics_mean.csv"

        write_csv(per_case_csv, rows, per_case_fields)
        write_csv(mean_csv, [summary], mean_fields)

        print(
            f"[{district}] saved {len(rows)} case metrics to {per_case_csv} "
            f"and mean metrics to {mean_csv}"
        )


if __name__ == "__main__":
    main()
