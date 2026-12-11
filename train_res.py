import os
import sys
import csv
import math
import time
import random
import shutil
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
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


_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_THIS_DIR)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from baselines.residual_baseline.datasets.fastmri_knee import FastMRIKneeResidualDataset
from baselines.residual_baseline.models.unet_diffusion_small import UNetDiffusionSmall
from baselines.residual_baseline.utils.diffusion_utils import make_beta_schedule, q_sample, sample_residual


# =========================
# settings
# =========================
EXP_NAME = "exp4_residual_diffusion"

DATA_ROOT = "/mnt/SSD/wsy/projects/HFS-SDE-master/data"
MASK_PATH = "/mnt/SSD/wsy/projects/HFS-SDE-master/baselines/residual_baseline/masks/uniform_acc4_acs24.mat"

TRAIN_BATCH_SIZE = 24
VAL_BATCH_SIZE = 8
NUM_WORKERS_TRAIN = 12
NUM_WORKERS_VAL = 4

EPOCHS = 200
LR = 1e-4
SEED = 42

T = 100
BETA_START = 1e-4
BETA_END = 2e-2
PRINT_FREQ = 40                    # 每多少个 batch 打印一次固定日志
MAX_VAL_SAMPLES = None                # 调试用；正式跑建议设为 None
SAVE_VIS_EVERY_EPOCH = False       # 是否每个 epoch 保存验证图
SAVE_FIRST_EPOCH_VIS = True        # 是否保存第 1 个 epoch 的验证图
EPOCH_VIS_COUNT = 3                # 常规 epoch 保存几张图
BEST_VIS_COUNT = 5                 # best epoch 保存几张图
GRAD_CLIP_NORM = None              # 例如可设为 1.0
TRAIN_SKIP_HEAD_SLICES = 6
TEST_SKIP_HEAD_SLICES = 6
SAMPLE_SKIP_HEAD_SLICES = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_CUDA = DEVICE.startswith("cuda")

OUT_DIR =" /mnt/SSD/wsy/projects/HFS-SDE-master/baselines/residual_baseline/results/exp4_residual_diffusion"


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def reset_dir(path: str):
    if os.path.isdir(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)


def set_seed(seed: int = 1234):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def save_image_panel(x0: torch.Tensor, gt: torch.Tensor, pred: torch.Tensor, save_path: str, title: str = ""):
    x0_mag = complex_abs(tensor_2ch_to_complex(x0)).cpu().numpy()
    gt_mag = complex_abs(tensor_2ch_to_complex(gt)).cpu().numpy()
    pred_mag = complex_abs(tensor_2ch_to_complex(pred)).cpu().numpy()
    err_mag = np.abs(gt_mag - pred_mag)

    def norm(img: np.ndarray) -> np.ndarray:
        img = img.astype(np.float32)
        mn, mx = img.min(), img.max()
        if mx - mn < 1e-8:
            return np.zeros_like(img)
        return (img - mn) / (mx - mn + 1e-8)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(norm(x0_mag), cmap="gray")
    axes[0].set_title("x0")
    axes[0].axis("off")

    axes[1].imshow(norm(gt_mag), cmap="gray")
    axes[1].set_title("GT")
    axes[1].axis("off")

    axes[2].imshow(norm(pred_mag), cmap="gray")
    axes[2].set_title("Prediction")
    axes[2].axis("off")

    im = axes[3].imshow(err_mag, cmap="hot")
    axes[3].set_title("|GT-Pred|")
    axes[3].axis("off")
    plt.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def dump_visual_records(visual_records: List[Dict], save_dir: str):
    ensure_dir(save_dir)
    for idx, rec in enumerate(visual_records):
        fname = rec["file_name"]
        slice_idx = rec["slice_idx"]
        save_path = os.path.join(save_dir, f"val_{idx:02d}_{fname}_slice{slice_idx:03d}.png")
        save_image_panel(
            rec["x0"],
            rec["gt"],
            rec["pred"],
            save_path,
            title=f"residual_diffusion | {fname} | slice={slice_idx}",
        )

def build_loaders():
    train_set = FastMRIKneeResidualDataset(
        config=None,
        mode="training",
        data_root=DATA_ROOT,
        mask_path=MASK_PATH,
        crop_size=320,
        skip_head_slices=TRAIN_SKIP_HEAD_SLICES,   # train 去掉前6张
        return_kspace=False,
        keep_brain=False,
    )

    test_set = FastMRIKneeResidualDataset(
        config=None,
        mode="sample",   # 你这个数据类当前脚本里一直是用 sample 做评估
        data_root=DATA_ROOT,
        mask_path=MASK_PATH,
        crop_size=320,
        skip_head_slices=TEST_SKIP_HEAD_SLICES,    # test/eval 去掉前6张
        return_kspace=False,
        keep_brain=False,
    )

    sample_set = FastMRIKneeResidualDataset(
        config=None,
        mode="sample",
        data_root=DATA_ROOT,
        mask_path=MASK_PATH,
        crop_size=320,
        skip_head_slices=SAMPLE_SKIP_HEAD_SLICES,  # sample 保留全部
        return_kspace=False,
        keep_brain=False,
    )

    pin_memory = USE_CUDA

    train_loader = DataLoader(
        train_set,
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS_TRAIN,
        pin_memory=pin_memory,
        drop_last=False,
    )

    test_loader = DataLoader(
        test_set,
        batch_size=VAL_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS_VAL,
        pin_memory=pin_memory,
        drop_last=False,
    )

    sample_loader = DataLoader(
        sample_set,
        batch_size=VAL_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS_VAL,
        pin_memory=pin_memory,
        drop_last=False,
    )

    return train_loader, test_loader, sample_loader

def log_with_tqdm(pbar: tqdm, text: str):
    if pbar is not None:
        pbar.write(text)
    else:
        print(text, flush=True)


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    alpha_bars,
    epoch,
    total_epochs,
):
    model.train()

    running_loss = 0.0
    seen_samples = 0
    epoch_start = time.time()
    total_steps = len(loader)

    print(f"\n[Train] Epoch {epoch:03d}/{total_epochs:03d} | total_batches={total_steps} | batch_size={loader.batch_size}", flush=True)

    pbar = tqdm(
        enumerate(loader, start=1),
        total=total_steps,
        desc=f"Train {epoch:03d}/{total_epochs:03d}",
        ncols=140,
        leave=True,
        dynamic_ncols=True,
    )

    for step, batch in pbar:
        x0 = to_device(batch["x0"], device)
        gt = to_device(batch["gt"], device)

        r0 = gt - x0
        t = torch.randint(0, T, (x0.size(0),), device=device).long()
        rt, noise = q_sample(r0, t, alpha_bars)

        optimizer.zero_grad(set_to_none=True)
        eps_pred = model(rt, t, x0)
        loss = criterion(eps_pred, noise)
        loss.backward()

        if GRAD_CLIP_NORM is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)

        optimizer.step()

        batch_size = x0.size(0)
        running_loss += loss.item() * batch_size
        seen_samples += batch_size
        avg_loss = running_loss / max(seen_samples, 1)

        pbar.set_postfix({
            "loss": f"{loss.item():.6f}",
            "avg": f"{avg_loss:.6f}",
            "seen": seen_samples,
        })

        if step == 1 or step % PRINT_FREQ == 0 or step == total_steps:
            elapsed = time.time() - epoch_start
            log_with_tqdm(
                pbar,
                f"[Train][Epoch {epoch:03d}/{total_epochs:03d}] "
                f"Batch {step:04d}/{total_steps:04d} | "
                f"batch_loss={loss.item():.6f} | avg_loss={avg_loss:.6f} | "
                f"seen={seen_samples} | elapsed={format_seconds(elapsed)}"
            )

    epoch_time = time.time() - epoch_start
    epoch_loss = running_loss / max(seen_samples, 1)
    return {
        "loss": epoch_loss,
        "time_sec": epoch_time,
        "num_samples": seen_samples,
        "num_batches": total_steps,
    }


@torch.no_grad()
def evaluate(
    model,
    loader,
    criterion,
    device,
    betas,
    alphas,
    alpha_bars,
    epoch,
    total_epochs,
    max_eval_samples: Optional[int] = None,
    collect_visuals: bool = False,
    max_vis: int = 0,
):
    model.eval()

    running_loss = 0.0
    used_samples = 0
    psnr_all, ssim_all, nmse_all = [], [], []
    visual_records: List[Dict] = []

    total_steps = len(loader) if max_eval_samples is None else min(len(loader), max_eval_samples)
    val_start = time.time()

    print(
        f"\n[Val]   Epoch {epoch:03d}/{total_epochs:03d} | eval_batches={total_steps}"
        f"{' (subset)' if max_eval_samples is not None else ''}",
        flush=True,
    )

    pbar = tqdm(
        enumerate(loader, start=1),
        total=total_steps,
        desc=f"Val   {epoch:03d}/{total_epochs:03d}",
        ncols=160,
        leave=True,
        dynamic_ncols=True,
    )

    for step, batch in pbar:
        if max_eval_samples is not None and step > max_eval_samples:
            break

        fname = batch["file_name"][0]
        slice_idx = int(batch["slice_idx"][0].item()) if torch.is_tensor(batch["slice_idx"]) else int(batch["slice_idx"][0])

        x0 = to_device(batch["x0"], device)
        gt = to_device(batch["gt"], device)

        # diffusion objective loss on validation batch
        r0 = gt - x0
        t = torch.randint(0, T, (x0.size(0),), device=device).long()
        rt, noise = q_sample(r0, t, alpha_bars)
        eps_pred = model(rt, t, x0)
        loss = criterion(eps_pred, noise)

        batch_size = x0.size(0)
        running_loss += loss.item() * batch_size
        used_samples += batch_size

        # sampling reconstruction (the expensive part)
        r_hat = sample_residual(model, x0, T, betas, alphas, alpha_bars)
        x_hat = x0 + r_hat

        metrics = compute_metrics_batch(x_hat, gt)
        psnr_all.append(metrics["psnr"])
        ssim_all.append(metrics["ssim"])
        nmse_all.append(metrics["nmse"])

        avg_loss = running_loss / max(used_samples, 1)
        avg_psnr = float(np.nanmean(psnr_all)) if psnr_all else np.nan
        avg_ssim = float(np.nanmean(ssim_all)) if ssim_all else np.nan
        avg_nmse = float(np.nanmean(nmse_all)) if nmse_all else np.nan

        pbar.set_postfix({
            "file": fname[:12],
            "slice": slice_idx,
            "loss": f"{avg_loss:.6f}",
            "psnr": f"{avg_psnr:.4f}",
            "ssim": f"{avg_ssim:.4f}",
            "nmse": f"{avg_nmse:.6f}",
        })

        if step == 1 or step % PRINT_FREQ == 0 or step == total_steps:
            elapsed = time.time() - val_start
            log_with_tqdm(
                pbar,
                f"[Val][Epoch {epoch:03d}/{total_epochs:03d}] "
                f"Batch {step:04d}/{total_steps:04d} | file={fname} | slice={slice_idx:03d} | "
                f"avg_loss={avg_loss:.6f} | avg_psnr={avg_psnr:.4f} | "
                f"avg_ssim={avg_ssim:.4f} | avg_nmse={avg_nmse:.6f} | elapsed={format_seconds(elapsed)}"
            )

        if collect_visuals and len(visual_records) < max_vis:
            visual_records.append({
                "file_name": fname,
                "slice_idx": slice_idx,
                "x0": x0[0].detach().cpu(),
                "gt": gt[0].detach().cpu(),
                "pred": x_hat[0].detach().cpu(),
            })

    val_time = time.time() - val_start
    return {
        "loss": running_loss / max(used_samples, 1),
        "psnr": float(np.nanmean(psnr_all)) if psnr_all else np.nan,
        "ssim": float(np.nanmean(ssim_all)) if ssim_all else np.nan,
        "nmse": float(np.nanmean(nmse_all)) if nmse_all else np.nan,
        "time_sec": val_time,
        "num_samples": used_samples,
        "num_batches": total_steps,
        "visual_records": visual_records,
    }


def save_log_csv(log_rows: List[Dict], save_path: str):
    if len(log_rows) == 0:
        return
    keys = list(log_rows[0].keys())
    with open(save_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(log_rows)


def plot_training_curves(log_rows: List[Dict], save_dir: str):
    epochs = [r["epoch"] for r in log_rows]
    train_loss = [r["train_loss"] for r in log_rows]
    val_loss = [r["val_loss"] for r in log_rows]
    val_psnr = [r["val_psnr"] for r in log_rows]
    val_ssim = [r["val_ssim"] for r in log_rows]
    val_nmse = [r["val_nmse"] for r in log_rows]

    plt.figure(figsize=(6, 4))
    plt.plot(epochs, train_loss, label="train_loss")
    plt.plot(epochs, val_loss, label="val_loss")
    plt.legend()
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "curve_loss.png"), dpi=200, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.plot(epochs, val_psnr)
    plt.xlabel("epoch")
    plt.ylabel("PSNR")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "curve_psnr.png"), dpi=200, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.plot(epochs, val_ssim)
    plt.xlabel("epoch")
    plt.ylabel("SSIM")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "curve_ssim.png"), dpi=200, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.plot(epochs, val_nmse)
    plt.xlabel("epoch")
    plt.ylabel("NMSE")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "curve_nmse.png"), dpi=200, bbox_inches="tight")
    plt.close()


def save_checkpoint(save_path: str, epoch: int, model, optimizer, best_psnr: float):
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_psnr": best_psnr,
        },
        save_path,
    )


def print_config(train_loader, test_loader):
    print("\n" + "=" * 100)
    print("Residual Diffusion Training Config")
    print("=" * 100)
    print(f"DEVICE            : {DEVICE}")
    print(f"DATA_ROOT         : {DATA_ROOT}")
    print(f"MASK_PATH         : {MASK_PATH}")
    print(f"OUT_DIR           : {OUT_DIR}")
    print(f"TRAIN_BATCH_SIZE  : {TRAIN_BATCH_SIZE}")
    print(f"VAL_BATCH_SIZE    : {VAL_BATCH_SIZE}")
    print(f"NUM_WORKERS_TRAIN : {NUM_WORKERS_TRAIN}")
    print(f"NUM_WORKERS_VAL   : {NUM_WORKERS_VAL}")
    print(f"EPOCHS            : {EPOCHS}")
    print(f"LR                : {LR}")
    print(f"T                 : {T}")
    print(f"PRINT_FREQ        : {PRINT_FREQ}")
    print(f"MAX_VAL_SAMPLES   : {MAX_VAL_SAMPLES}")
    print(f"TRAIN_SKIP_HEAD   : {TRAIN_SKIP_HEAD_SLICES}")
    print(f"TEST_SKIP_HEAD    : {TEST_SKIP_HEAD_SLICES}")
    print(f"SAMPLE_SKIP_HEAD  : {SAMPLE_SKIP_HEAD_SLICES}")
    print(f"TRAIN_SAMPLES     : {len(train_loader.dataset)}")
    print(f"TEST_SAMPLES      : {len(test_loader.dataset)}")
    print(f"TRAIN_BATCHES     : {len(train_loader)}")
    print(f"TEST_BATCHES      : {len(test_loader)}")
    print("=" * 100 + "\n")

def main():
    set_seed(SEED)
    ensure_dir(OUT_DIR)
    ckpt_dir = os.path.join(OUT_DIR, "checkpoints")
    epoch_vis_root = os.path.join(OUT_DIR, "val_visuals")
    best_vis_dir = os.path.join(OUT_DIR, "best_val_visuals")
    ensure_dir(ckpt_dir)
    ensure_dir(epoch_vis_root)
    ensure_dir(best_vis_dir)

    train_loader, test_loader, sample_loader = build_loaders()
    print_config(train_loader, test_loader)

    model = UNetDiffusionSmall(in_ch=4, out_ch=2, base_ch=32, time_dim=128).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    betas, alphas, alpha_bars = make_beta_schedule(
        T=T,
        beta_start=BETA_START,
        beta_end=BETA_END,
        device=DEVICE,
    )

    log_rows = []
    best_psnr = -1e9
    best_epoch = -1
    total_start = time.time()

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()
        print(f"\n{'#' * 110}")
        print(f"Start Epoch {epoch:03d}/{EPOCHS:03d}")
        print(f"{'#' * 110}")

        train_stats = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=DEVICE,
            alpha_bars=alpha_bars,
            epoch=epoch,
            total_epochs=EPOCHS,
        )

        need_epoch_vis = SAVE_VIS_EVERY_EPOCH or (SAVE_FIRST_EPOCH_VIS and epoch == 1)
        collect_vis_num = max(EPOCH_VIS_COUNT if need_epoch_vis else 0, BEST_VIS_COUNT)

        val_stats = evaluate(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=DEVICE,
            betas=betas,
            alphas=alphas,
            alpha_bars=alpha_bars,
            epoch=epoch,
            total_epochs=EPOCHS,
            max_eval_samples=MAX_VAL_SAMPLES,
            collect_visuals=(collect_vis_num > 0),
            max_vis=collect_vis_num,
        )

        if need_epoch_vis:
            epoch_vis_dir = os.path.join(epoch_vis_root, f"epoch_{epoch:03d}")
            reset_dir(epoch_vis_dir)
            dump_visual_records(val_stats["visual_records"][:EPOCH_VIS_COUNT], epoch_vis_dir)

        is_best = val_stats["psnr"] > best_psnr
        if is_best:
            best_psnr = val_stats["psnr"]
            best_epoch = epoch
            save_checkpoint(
                save_path=os.path.join(ckpt_dir, "best_psnr.pth"),
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                best_psnr=best_psnr,
            )
            reset_dir(best_vis_dir)
            dump_visual_records(val_stats["visual_records"][:BEST_VIS_COUNT], best_vis_dir)
            print(f"[Best] New best PSNR: {best_psnr:.4f} at epoch {best_epoch:03d}", flush=True)

        # latest checkpoint should store the updated best_psnr
        save_checkpoint(
            save_path=os.path.join(ckpt_dir, "latest.pth"),
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            best_psnr=best_psnr,
        )

        epoch_time = time.time() - epoch_start
        row = {
            "epoch": epoch,
            "train_loss": train_stats["loss"],
            "val_loss": val_stats["loss"],
            "val_psnr": val_stats["psnr"],
            "val_ssim": val_stats["ssim"],
            "val_nmse": val_stats["nmse"],
            "train_time_sec": round(train_stats["time_sec"], 4),
            "val_time_sec": round(val_stats["time_sec"], 4),
            "epoch_time_sec": round(epoch_time, 4),
            "is_best": int(is_best),
        }
        log_rows.append(row)

        save_log_csv(log_rows, os.path.join(OUT_DIR, "train_log.csv"))
        plot_training_curves(log_rows, OUT_DIR)

        print("\n" + "=" * 110)
        print(f"Epoch {epoch:03d}/{EPOCHS:03d} Finished")
        print("-" * 110)
        print(f"Train Loss   : {train_stats['loss']:.6f}")
        print(f"val Loss     : {val_stats['loss']:.6f}")
        print(f"val PSNR     : {val_stats['psnr']:.4f}")
        print(f"Val SSIM     : {val_stats['ssim']:.4f}")
        print(f"Val NMSE     : {val_stats['nmse']:.6f}")
        print(f"Train Time   : {format_seconds(train_stats['time_sec'])}")
        print(f"Val Time     : {format_seconds(val_stats['time_sec'])}")
        print(f"Epoch Time   : {format_seconds(epoch_time)}")
        print(f"Best PSNR    : {best_psnr:.4f} (epoch {best_epoch:03d})")
        print("=" * 110 + "\n")

    total_time = time.time() - total_start
    print("\n" + "=" * 110)
    print("Residual Diffusion Finished")
    print("=" * 110)
    print(f"best_psnr    = {best_psnr:.4f}")
    print(f"best_epoch   = {best_epoch}")
    print(f"total_time   = {format_seconds(total_time)}")
    print(f"results      = {OUT_DIR}")
    print("=" * 110 + "\n")


if __name__ == "__main__":
    main()

