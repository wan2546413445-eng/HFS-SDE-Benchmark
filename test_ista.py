# test_ista.py
import scipy.io as scio

import os
import csv
import numpy as np
import torch
from torchmetrics import StructuralSimilarityIndexMeasure

from configs.hfssde.ddpm_continuous import get_config
from utils.dataset_ista import get_ista_dataset
from utils.utils import normalize
from baselines.ista_knee.model_ista import ISTANetPlus


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def complex_to_mag(x: torch.Tensor) -> torch.Tensor:
    """
    x: [B, 2, H, W]
    return: [B, 1, H, W]
    """
    mag = torch.sqrt(x[:, 0:1] ** 2 + x[:, 1:2] ** 2 + 1e-12)
    return mag


def compute_metrics_per_sample(pred: torch.Tensor, gt: torch.Tensor):
    """
    pred, gt: [B, 2, H, W]
    return:
        pred_mag_norm: [B, 1, H, W]
        gt_mag_norm:   [B, 1, H, W]
        psnr_list: list[float]
        ssim_list: list[float]
    """
    pred_mag = complex_to_mag(pred)   # [B,1,H,W]
    gt_mag = complex_to_mag(gt)       # [B,1,H,W]

    # 按 HFS 风格：先转 magnitude，再逐张 min-max normalize 到 [0,1]
    pred_mag_norm_list = []
    gt_mag_norm_list = []
    psnr_list = []
    ssim_list = []

    ssim_metric = StructuralSimilarityIndexMeasure().to(pred.device)

    for i in range(pred_mag.shape[0]):
        pm = pred_mag[i:i+1].clone()  # [1,1,H,W]
        gm = gt_mag[i:i+1].clone()

        pm = normalize(pm)
        gm = normalize(gm)

        mse = torch.mean((pm - gm) ** 2)
        psnr = 10 * torch.log10(1.0 / (mse + 1e-12))
        ssim = ssim_metric(pm, gm)

        pred_mag_norm_list.append(pm)
        gt_mag_norm_list.append(gm)
        psnr_list.append(psnr.item())
        ssim_list.append(ssim.item())

    pred_mag_norm = torch.cat(pred_mag_norm_list, dim=0)  # [B,1,H,W]
    gt_mag_norm = torch.cat(gt_mag_norm_list, dim=0)      # [B,1,H,W]

    return pred_mag_norm, gt_mag_norm, psnr_list, ssim_list


def main():
    config = get_config()

    # 测试 batch size 可按需改
    config.sampling.batch_size = 2

    test_loader = get_ista_dataset(config, "test")

    model = ISTANetPlus(layer_num=9).to(device)

    ckpt_path = "/mnt/SSD/wsy/projects/HFS-SDE-master/baselines/ista_knee/ista_knee_ckpt/best.pth"
    ckpt = torch.load(ckpt_path, map_location=device)

    # 兼容 train_ista.py 的保存格式
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"])
        print(f"Loaded checkpoint epoch: {ckpt.get('epoch', 'unknown')}")
        print(f"Best val PSNR in ckpt: {ckpt.get('best_psnr', 'unknown')}")
    else:
        model.load_state_dict(ckpt)

    model.eval()
    print(f"Model device: {next(model.parameters()).device}")

    save_dir = "/mnt/SSD/wsy/projects/HFS-SDE-master/baselines/ista_knee/ista_knee_test_results"
    os.makedirs(save_dir, exist_ok=True)

    csv_path = os.path.join(save_dir, "metrics.csv")

    total_psnr = 0.0
    total_ssim = 0.0
    total_count = 0

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file_name", "slice_idx", "psnr", "ssim"])

        with torch.no_grad():
            for batch_idx, batch in enumerate(test_loader):
                x0 = batch["x0"].to(device)
                gt = batch["gt"].to(device)
                mask = batch["mask"].to(device)

                file_names = batch["file_name"]
                slice_indices = batch["slice_idx"]

                pred, _ = model(x0, mask)

                pred_mag, gt_mag, psnr_list, ssim_list = compute_metrics_per_sample(pred, gt)

                pred_np = pred_mag.squeeze(1).cpu().numpy()   # [B,H,W]
                gt_np = gt_mag.squeeze(1).cpu().numpy()

                for i in range(pred_np.shape[0]):
                    fname = str(file_names[i]).replace(".h5", "")
                    sidx = int(slice_indices[i])

                    psnr = psnr_list[i]
                    ssim = ssim_list[i]

                    total_psnr += psnr
                    total_ssim += ssim
                    total_count += 1

                    scio.savemat(
                        os.path.join(save_dir, f"{fname}_slice{sidx:03d}_recon.mat"),
                        {"recon": pred_np[i]}
                    )
                    scio.savemat(
                        os.path.join(save_dir, f"{fname}_slice{sidx:03d}_gt.mat"),
                        {"gt": gt_np[i]}
                    )
                    writer.writerow([fname, sidx, f"{psnr:.6f}", f"{ssim:.6f}"])

                    print(
                        f"[{total_count:03d}] {fname}_slice{sidx:03d} | "
                        f"PSNR: {psnr:.2f}, SSIM: {ssim:.4f}"
                    )

    avg_psnr = total_psnr / max(total_count, 1)
    avg_ssim = total_ssim / max(total_count, 1)

    print("\n" + "=" * 60)
    print(f"Test slices: {total_count}")
    print(f"Average PSNR: {avg_psnr:.2f}")
    print(f"Average SSIM: {avg_ssim:.4f}")
    print(f"Metrics saved to: {csv_path}")
    print(f"Recon/GT saved to: {save_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
