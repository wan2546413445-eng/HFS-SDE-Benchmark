import os
import sys
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_THIS_DIR)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from baselines.residual_baseline.datasets.fastmri_knee import FastMRIKneeResidualDataset
from baselines.residual_baseline.utils.gaussian_refine_core import (
    load_frozen_det_model,
    build_unet,
    build_diffusion_schedule,
    forward_det,
    predict_clean_from_eps,
    q_sample,
    sample_correction,
)
from baselines.residual_baseline.utils.recon_metrics import compute_metrics_batch


# =========================
# config
# =========================
DATA_ROOT = "/mnt/SSD/wsy/projects/HFS-SDE-master/data"
MASK_PATH = "/mnt/SSD/wsy/projects/HFS-SDE-master/baselines/residual_baseline/masks/uniform_acc4_acs24.mat"

# 这里换成你 deterministic baseline 的 best checkpoint
DET_CKPT = "/mnt/SSD/wsy/projects/HFS-SDE-master/baselines/residual_baseline/results/exp_det_residual_baseline/checkpoints/best_psnr.pth"

OUT_DIR = "/mnt/SSD/wsy/projects/HFS-SDE-master/baselines/residual_baseline/results/exp_gaussian_refine"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_CUDA = DEVICE.startswith("cuda")

SEED = 42
TRAIN_BATCH_SIZE = 16
VAL_BATCH_SIZE = 8
NUM_WORKERS_TRAIN = 8
NUM_WORKERS_VAL = 4

EPOCHS = 20
LR = 1e-4

# 小步高斯 refine，不要再上 100 步
T = 8
BETA_START = 1e-4
BETA_END = 2e-2

# 训练时：eps loss + image refine loss
LAMBDA_IMG = 0.1

TRAIN_SKIP_HEAD_SLICES = 6
TEST_SKIP_HEAD_SLICES = 6
MAX_VAL_BATCHES = None     # 想快一点可设成 4


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_device(x):
    return x.to(DEVICE, non_blocking=USE_CUDA)


def build_loaders():
    train_set = FastMRIKneeResidualDataset(
        config=None,
        mode="training",
        data_root=DATA_ROOT,
        mask_path=MASK_PATH,
        crop_size=320,
        skip_head_slices=TRAIN_SKIP_HEAD_SLICES,
        return_kspace=False,
        keep_brain=False,
    )
    val_set = FastMRIKneeResidualDataset(
        config=None,
        mode="sample",
        data_root=DATA_ROOT,
        mask_path=MASK_PATH,
        crop_size=320,
        skip_head_slices=TEST_SKIP_HEAD_SLICES,
        return_kspace=False,
        keep_brain=False,
    )

    train_loader = DataLoader(
        train_set,
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS_TRAIN,
        pin_memory=USE_CUDA,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=VAL_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS_VAL,
        pin_memory=USE_CUDA,
        drop_last=False,
    )
    return train_loader, val_loader


def train_one_epoch(model_det, model_refine, loader, optimizer, mse_loss, l1_loss, alpha_bars):
    model_refine.train()
    running = 0.0
    seen = 0

    pbar = tqdm(loader, desc="Train", ncols=140)
    for batch in pbar:
        x0 = to_device(batch["x0"])
        gt = to_device(batch["gt"])

        with torch.no_grad():
            r_det = forward_det(model_det, x0)
            x_det = x0 + r_det
            d0 = gt - x_det    # correction residual

        t = torch.randint(0, T, (x0.size(0),), device=DEVICE).long()
        d_t, noise = q_sample(d0, t, alpha_bars)

        eps_pred = model_refine(d_t, t, x_det)
        d0_hat = predict_clean_from_eps(d_t, eps_pred, t, alpha_bars)
        x_hat = x_det + d0_hat

        loss_eps = mse_loss(eps_pred, noise)
        loss_img = l1_loss(x_hat, gt)
        loss = loss_eps + LAMBDA_IMG * loss_img

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        bs = x0.size(0)
        running += loss.item() * bs
        seen += bs
        pbar.set_postfix({
            "loss": f"{loss.item():.5f}",
            "avg": f"{running / max(seen,1):.5f}",
        })

    return running / max(seen, 1)


@torch.no_grad()
def validate(model_det, model_refine, loader, betas, alphas, alpha_bars):
    model_refine.eval()

    x0_psnr_all = []
    det_psnr_all = []
    final_psnr_all = []

    x0_ssim_all, det_ssim_all, final_ssim_all = [], [], []
    x0_nmse_all, det_nmse_all, final_nmse_all = [], [], []

    for step, batch in enumerate(loader, start=1):
        if MAX_VAL_BATCHES is not None and step > MAX_VAL_BATCHES:
            break

        x0 = to_device(batch["x0"])
        gt = to_device(batch["gt"])

        r_det = forward_det(model_det, x0)
        x_det = x0 + r_det

        d_hat = sample_correction(model_refine, x_det, T, betas, alphas, alpha_bars)
        x_final = x_det + d_hat

        m_x0 = compute_metrics_batch(x0, gt)
        m_det = compute_metrics_batch(x_det, gt)
        m_final = compute_metrics_batch(x_final, gt)

        x0_psnr_all.append(m_x0["psnr"])
        det_psnr_all.append(m_det["psnr"])
        final_psnr_all.append(m_final["psnr"])

        x0_ssim_all.append(m_x0["ssim"])
        det_ssim_all.append(m_det["ssim"])
        final_ssim_all.append(m_final["ssim"])

        x0_nmse_all.append(m_x0["nmse"])
        det_nmse_all.append(m_det["nmse"])
        final_nmse_all.append(m_final["nmse"])

    return {
        "x0_psnr": float(np.mean(x0_psnr_all)),
        "det_psnr": float(np.mean(det_psnr_all)),
        "final_psnr": float(np.mean(final_psnr_all)),
        "delta_vs_x0": float(np.mean(final_psnr_all) - np.mean(x0_psnr_all)),
        "delta_vs_det": float(np.mean(final_psnr_all) - np.mean(det_psnr_all)),

        "x0_ssim": float(np.mean(x0_ssim_all)),
        "det_ssim": float(np.mean(det_ssim_all)),
        "final_ssim": float(np.mean(final_ssim_all)),

        "x0_nmse": float(np.mean(x0_nmse_all)),
        "det_nmse": float(np.mean(det_nmse_all)),
        "final_nmse": float(np.mean(final_nmse_all)),
    }


def main():
    set_seed(SEED)
    ensure_dir(OUT_DIR)
    ckpt_dir = os.path.join(OUT_DIR, "checkpoints")
    ensure_dir(ckpt_dir)

    train_loader, val_loader = build_loaders()

    print("=" * 100)
    print("Gaussian Correction Refine")
    print("=" * 100)
    print(f"DET_CKPT      : {DET_CKPT}")
    print(f"T             : {T}")
    print(f"LAMBDA_IMG    : {LAMBDA_IMG}")
    print(f"TRAIN_SAMPLES : {len(train_loader.dataset)}")
    print(f"VAL_SAMPLES   : {len(val_loader.dataset)}")
    print("=" * 100)

    model_det = load_frozen_det_model(DET_CKPT, DEVICE)
    model_refine = build_unet(DEVICE)

    optimizer = torch.optim.Adam(model_refine.parameters(), lr=LR)
    mse_loss = nn.MSELoss()
    l1_loss = nn.L1Loss()

    betas, alphas, alpha_bars = build_diffusion_schedule(T, BETA_START, BETA_END, DEVICE)

    best_final_psnr = -1e9
    best_epoch = -1

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()

        train_loss = train_one_epoch(
            model_det=model_det,
            model_refine=model_refine,
            loader=train_loader,
            optimizer=optimizer,
            mse_loss=mse_loss,
            l1_loss=l1_loss,
            alpha_bars=alpha_bars,
        )

        stats = validate(
            model_det=model_det,
            model_refine=model_refine,
            loader=val_loader,
            betas=betas,
            alphas=alphas,
            alpha_bars=alpha_bars,
        )

        if stats["final_psnr"] > best_final_psnr:
            best_final_psnr = stats["final_psnr"]
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model_refine.state_dict(),
                    "best_final_psnr": best_final_psnr,
                },
                os.path.join(ckpt_dir, "best_refine.pth"),
            )

        print("\n" + "-" * 100)
        print(f"Epoch {epoch:03d}/{EPOCHS:03d}")
        print(f"train_loss   : {train_loss:.6f}")
        print(f"x0_psnr      : {stats['x0_psnr']:.4f}")
        print(f"det_psnr     : {stats['det_psnr']:.4f}")
        print(f"final_psnr   : {stats['final_psnr']:.4f}")
        print(f"delta_vs_x0  : {stats['delta_vs_x0']:+.4f}")
        print(f"delta_vs_det : {stats['delta_vs_det']:+.4f}")
        print(f"final_ssim   : {stats['final_ssim']:.4f}")
        print(f"final_nmse   : {stats['final_nmse']:.6f}")
        print(f"best_final   : {best_final_psnr:.4f} (epoch {best_epoch:03d})")
        print(f"time         : {time.time() - t0:.1f}s")
        print("-" * 100)

    print("\nDone.")
    print(f"Best final PSNR = {best_final_psnr:.4f} at epoch {best_epoch:03d}")


if __name__ == "__main__":
    main()