import os
import csv
import math
import time
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

try:
    from skimage.metrics import structural_similarity as ssim_fn
    HAS_SKIMAGE = True
except Exception:
    HAS_SKIMAGE = False

from baselines.residual_baseline.datasets.fastmri_knee import FastMRIKneeResidualDataset
from baselines.residual_baseline.models.unet_diffusion_small import UNetDiffusionSmall
from baselines.residual_baseline.utils.diffusion_utils import make_beta_schedule, sample_residual


# =========================
# config
# =========================
DATA_ROOT = "/mnt/SSD/wsy/projects/HFS-SDE-master/data"
MASK_PATH = "/mnt/SSD/wsy/projects/HFS-SDE-master/baselines/residual_baseline/masks/uniform_acc4_acs24.mat"

# 这里填你的 best checkpoint
CKPT_PATH = "/mnt/SSD/wsy/projects/HFS-SDE-master/baselines/residual_baseline/results/exp4_residual_diffusion/checkpoints/best_psnr.pth"

# 注意：这里不要带前导空格
SAVE_ROOT = "/mnt/SSD/wsy/projects/HFS-SDE-master/baselines/residual_baseline/results/exp4_residual_diffusion/sample_best"

VAL_BATCH_SIZE = 8
NUM_WORKERS_VAL = 4

T = 100
BETA_START = 1e-4
BETA_END = 2e-2

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_CUDA = DEVICE.startswith("cuda")

# False: 用和 val 一样的 skip_head=6，方便和 train_log 对齐
# True : 用 sample 全量切片 skip_head=0
USE_FULL_SAMPLE_SET = False

# 是否保存所有可视化
SAVE_ALL_VIS = True
MAX_SAVE_VIS = None  # None 表示不限制；或者改成 30


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def format_seconds(seconds: float) -> str:
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h:d}h {m:02d}m {s:02d}s"
    if m > 0:
        return f"{m:d}m {s:02d}s"
    return f"{s:d}s"


def to_device(x: torch.Tensor, device: str) -> torch.Tensor:
    return x.to(device, non_blocking=USE_CUDA)


def tensor_2ch_to_complex(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 4:
        return x[:, 0] + 1j * x[:, 1]
    if x.ndim == 3:
        return x[0] + 1j * x[1]
    raise ValueError(f"Unsupported tensor shape: {tuple(x.shape)}")


def complex_abs(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.real(x) ** 2 + torch.imag(x) ** 2)


def compute_metrics_batch(pred_2ch: torch.Tensor, gt_2ch: torch.Tensor) -> Dict[str, float]:
    pred_c = tensor_2ch_to_complex(pred_2ch)
    gt_c = tensor_2ch_to_complex(gt_2ch)

    pred_mag = complex_abs(pred_c).detach().cpu().numpy()
    gt_mag = complex_abs(gt_c).detach().cpu().numpy()

    psnr_list, ssim_list, nmse_list = [], [], []

    for i in range(pred_mag.shape[0]):
        p = pred_mag[i]
        g = gt_mag[i]

        mse = np.mean((p - g) ** 2)
        nmse = np.sum((p - g) ** 2) / (np.sum(g ** 2) + 1e-8)

        data_range = float(g.max() - g.min())
        data_range = max(data_range, 1e-8)

        psnr = 99.0 if mse < 1e-12 else 20.0 * math.log10(data_range / math.sqrt(mse))

        if HAS_SKIMAGE:
            try:
                ssim_val = ssim_fn(g, p, data_range=data_range)
            except Exception:
                ssim_val = np.nan
        else:
            ssim_val = np.nan

        psnr_list.append(psnr)
        ssim_list.append(ssim_val)
        nmse_list.append(nmse)

    return {
        "psnr": float(np.nanmean(psnr_list)),
        "ssim": float(np.nanmean(ssim_list)),
        "nmse": float(np.nanmean(nmse_list)),
    }


def build_loader():
    skip_head = 0 if USE_FULL_SAMPLE_SET else 6

    ds = FastMRIKneeResidualDataset(
        config=None,
        mode="sample",
        data_root=DATA_ROOT,
        mask_path=MASK_PATH,
        crop_size=320,
        skip_head_slices=skip_head,
        return_kspace=False,
        keep_brain=False,
    )

    loader = DataLoader(
        ds,
        batch_size=VAL_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS_VAL,
        pin_memory=USE_CUDA,
        drop_last=False,
    )
    return loader


def save_compare_panel(x0: torch.Tensor, gt: torch.Tensor, pred: torch.Tensor, save_path: str, title: str = ""):
    x0_mag = complex_abs(tensor_2ch_to_complex(x0)).cpu().numpy()
    gt_mag = complex_abs(tensor_2ch_to_complex(gt)).cpu().numpy()
    pred_mag = complex_abs(tensor_2ch_to_complex(pred)).cpu().numpy()

    err_x0 = np.abs(gt_mag - x0_mag)
    err_pred = np.abs(gt_mag - pred_mag)

    def norm(img: np.ndarray) -> np.ndarray:
        img = img.astype(np.float32)
        mn, mx = img.min(), img.max()
        if mx - mn < 1e-8:
            return np.zeros_like(img)
        return (img - mn) / (mx - mn + 1e-8)

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    axes[0].imshow(norm(x0_mag), cmap="gray")
    axes[0].set_title("x0")
    axes[0].axis("off")

    axes[1].imshow(norm(gt_mag), cmap="gray")
    axes[1].set_title("GT")
    axes[1].axis("off")

    axes[2].imshow(norm(pred_mag), cmap="gray")
    axes[2].set_title("Prediction")
    axes[2].axis("off")

    im1 = axes[3].imshow(err_x0, cmap="hot")
    axes[3].set_title("|GT - x0|")
    axes[3].axis("off")
    plt.colorbar(im1, ax=axes[3], fraction=0.046, pad=0.04)

    im2 = axes[4].imshow(err_pred, cmap="hot")
    axes[4].set_title("|GT - Pred|")
    axes[4].axis("off")
    plt.colorbar(im2, ax=axes[4], fraction=0.046, pad=0.04)

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def run_sample():
    ensure_dir(SAVE_ROOT)
    vis_dir = os.path.join(SAVE_ROOT, "visuals")
    ensure_dir(vis_dir)

    loader = build_loader()
    print(f"[Info] DEVICE={DEVICE}")
    print(f"[Info] CKPT_PATH={CKPT_PATH}")
    print(f"[Info] SAVE_ROOT={SAVE_ROOT}")
    print(f"[Info] USE_FULL_SAMPLE_SET={USE_FULL_SAMPLE_SET}")
    print(f"[Info] num_samples={len(loader.dataset)}")
    print(f"[Info] num_batches={len(loader)}")

    model = UNetDiffusionSmall(in_ch=4, out_ch=2, base_ch=32, time_dim=128).to(DEVICE)

    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    print(f"[Info] loaded checkpoint epoch={ckpt.get('epoch', 'NA')}, best_psnr={ckpt.get('best_psnr', 'NA')}")

    betas, alphas, alpha_bars = make_beta_schedule(
        T=T,
        beta_start=BETA_START,
        beta_end=BETA_END,
        device=DEVICE,
    )

    rows: List[Dict] = []
    x0_psnr_all, x0_ssim_all, x0_nmse_all = [], [], []
    pred_psnr_all, pred_ssim_all, pred_nmse_all = [], [], []

    start_time = time.time()
    saved_vis = 0

    pbar = tqdm(enumerate(loader, start=1), total=len(loader), desc="Sample", ncols=160, leave=True, dynamic_ncols=True)

    for step, batch in pbar:
        x0 = to_device(batch["x0"], DEVICE)
        gt = to_device(batch["gt"], DEVICE)

        file_names = batch["file_name"]
        slice_idxs = batch["slice_idx"]

        batch_start = time.time()
        r_hat = sample_residual(model, x0, T, betas, alphas, alpha_bars)
        x_hat = x0 + r_hat
        batch_time = time.time() - batch_start

        x0_metrics = compute_metrics_batch(x0, gt)
        pred_metrics = compute_metrics_batch(x_hat, gt)

        x0_psnr_all.append(x0_metrics["psnr"])
        x0_ssim_all.append(x0_metrics["ssim"])
        x0_nmse_all.append(x0_metrics["nmse"])

        pred_psnr_all.append(pred_metrics["psnr"])
        pred_ssim_all.append(pred_metrics["ssim"])
        pred_nmse_all.append(pred_metrics["nmse"])

        pbar.set_postfix({
            "x0_psnr": f"{np.nanmean(x0_psnr_all):.4f}",
            "pred_psnr": f"{np.nanmean(pred_psnr_all):.4f}",
            "delta": f"{np.nanmean(pred_psnr_all) - np.nanmean(x0_psnr_all):+.4f}",
        })

        bsz = x0.shape[0]
        for i in range(bsz):
            fname = file_names[i]
            slice_idx = int(slice_idxs[i].item()) if torch.is_tensor(slice_idxs[i]) else int(slice_idxs[i])

            x0_i = x0[i:i+1]
            gt_i = gt[i:i+1]
            pred_i = x_hat[i:i+1]

            x0_m = compute_metrics_batch(x0_i, gt_i)
            pred_m = compute_metrics_batch(pred_i, gt_i)

            row = {
                "file_name": fname,
                "slice_idx": slice_idx,
                "x0_psnr": x0_m["psnr"],
                "x0_ssim": x0_m["ssim"],
                "x0_nmse": x0_m["nmse"],
                "pred_psnr": pred_m["psnr"],
                "pred_ssim": pred_m["ssim"],
                "pred_nmse": pred_m["nmse"],
                "delta_psnr": pred_m["psnr"] - x0_m["psnr"],
                "delta_ssim": pred_m["ssim"] - x0_m["ssim"],
                "delta_nmse": pred_m["nmse"] - x0_m["nmse"],
                "batch_sample_time_sec": batch_time,
            }
            rows.append(row)

            need_save = SAVE_ALL_VIS and (MAX_SAVE_VIS is None or saved_vis < MAX_SAVE_VIS)
            if need_save:
                save_path = os.path.join(vis_dir, f"{saved_vis:04d}_{fname}_slice{slice_idx:03d}.png")
                save_compare_panel(
                    x0_i[0].detach().cpu(),
                    gt_i[0].detach().cpu(),
                    pred_i[0].detach().cpu(),
                    save_path,
                    title=f"{fname} | slice={slice_idx} | ΔPSNR={row['delta_psnr']:+.4f}",
                )
                saved_vis += 1

    total_time = time.time() - start_time

    csv_path = os.path.join(SAVE_ROOT, "sample_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "num_samples": len(rows),
        "x0_psnr_mean": float(np.nanmean([r["x0_psnr"] for r in rows])),
        "x0_ssim_mean": float(np.nanmean([r["x0_ssim"] for r in rows])),
        "x0_nmse_mean": float(np.nanmean([r["x0_nmse"] for r in rows])),
        "pred_psnr_mean": float(np.nanmean([r["pred_psnr"] for r in rows])),
        "pred_ssim_mean": float(np.nanmean([r["pred_ssim"] for r in rows])),
        "pred_nmse_mean": float(np.nanmean([r["pred_nmse"] for r in rows])),
        "delta_psnr_mean": float(np.nanmean([r["delta_psnr"] for r in rows])),
        "delta_ssim_mean": float(np.nanmean([r["delta_ssim"] for r in rows])),
        "delta_nmse_mean": float(np.nanmean([r["delta_nmse"] for r in rows])),
        "total_time_sec": total_time,
        "avg_time_per_sample_sec": total_time / max(len(rows), 1),
    }

    txt_path = os.path.join(SAVE_ROOT, "summary.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")

    print("\n" + "=" * 100)
    print("Sample Finished")
    print("=" * 100)
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"csv saved to: {csv_path}")
    print(f"summary saved to: {txt_path}")
    print(f"visuals saved to: {vis_dir}")
    print("=" * 100 + "\n")


if __name__ == "__main__":
    run_sample()