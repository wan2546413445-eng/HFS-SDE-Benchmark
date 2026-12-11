import argparse
import os
import csv
import torch
import torch.nn as nn
from torchmetrics.image import StructuralSimilarityIndexMeasure


from configs.hfssde.ddpm_continuous import get_config
from utils.dataset_ista import get_ista_dataset
from baselines.ista_knee.model_ista_2 import ISTANetPlus



parser = argparse.ArgumentParser(description='ISTA Knee MRI Training')
parser.add_argument('--start_epoch', type=int, default=0, help='epoch number of start training')
parser.add_argument('--end_epoch', type=int, default=200, help='epoch number of end training')
parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
parser.add_argument('--layer_num', type=int, default=9, help='ISTANet layer number')
parser.add_argument('--gamma', type=float, default=0.01, help='Constraint loss weight')
parser.add_argument('--save_every', type=int, default=5, help='Validate/save every N epochs')
parser.add_argument('--train_batch', type=int, default=8, help='Train batch size')
parser.add_argument('--test_batch', type=int, default=2, help='Test batch size')
args = parser.parse_args()


start_epoch = args.start_epoch
end_epoch = args.end_epoch
lr = args.lr
layer_num = args.layer_num
gamma = args.gamma
save_every = args.save_every
train_batch = args.train_batch
test_batch = args.test_batch



# =========================
# 正式训练参数
# =========================






device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def complex_to_mag(x):
    # x: [B, 2, H, W]
    return torch.sqrt(x[:, 0] ** 2 + x[:, 1] ** 2 + 1e-12)


def compute_metrics(pred, gt):
    pred_mag = torch.sqrt(pred[:, 0] ** 2 + pred[:, 1] ** 2 + 1e-12)
    gt_mag = torch.sqrt(gt[:, 0] ** 2 + gt[:, 1] ** 2 + 1e-12)

    psnr_total = 0.0
    ssim_total = 0.0
    B = pred_mag.shape[0]

    ssim_metric = StructuralSimilarityIndexMeasure().to(pred.device)

    for i in range(B):
        pm = pred_mag[i:i+1].unsqueeze(1)
        gm = gt_mag[i:i+1].unsqueeze(1)

        pm = (pm - pm.min()) / (pm.max() - pm.min() + 1e-8)
        gm = (gm - gm.min()) / (gm.max() - gm.min() + 1e-8)

        mse = torch.mean((pm - gm) ** 2)
        psnr = 10 * torch.log10(1.0 / (mse + 1e-12))
        ssim = ssim_metric(pm, gm)

        psnr_total += psnr.item()
        ssim_total += ssim.item()

    return psnr_total / B, ssim_total / B

def save_checkpoint(path, model, optimizer, epoch, best_psnr):
    state = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_psnr": best_psnr,
    }
    torch.save(state, path)


def validate(model, loader, criterion):
    model.eval()

    val_loss = 0.0
    val_psnr = 0.0
    val_ssim = 0.0
    count = 0

    with torch.no_grad():
        for batch in loader:
            x0 = batch["x0"].to(device)
            gt = batch["gt"].to(device)
            mask = batch["mask"].to(device)
            csm = batch["csm"].to(device)
            pred, sym_losses = model(x0, csm, mask)

            loss_discrepancy = criterion(pred, gt)
            loss_constraint = sum(torch.mean(sym ** 2) for sym in sym_losses)
            loss = loss_discrepancy + gamma * loss_constraint

            val_loss += loss.item()

            psnr, ssim = compute_metrics(pred, gt)
            val_psnr += psnr
            val_ssim += ssim
            count += 1

    val_loss /= max(count, 1)
    val_psnr /= max(count, 1)
    val_ssim /= max(count, 1)

    return val_loss, val_psnr, val_ssim


def main():
    config = get_config()

    # 显式覆盖 batch size
    config.training.batch_size = train_batch
    config.sampling.batch_size = test_batch

    train_loader = get_ista_dataset(config, "training")
    test_loader = get_ista_dataset(config, "test")

    # 新增：获取训练集总batch数，用于进度显示
    total_train_batches = len(train_loader)

    model = ISTANetPlus(layer_num=layer_num).to(device)
    # 可选优化：开启torch.compile提速（PyTorch 2.0+）
    print(f"Model device: {next(model.parameters()).device}")
    # model = torch.compile(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    save_dir = "/mnt/SSD/wsy/projects/HFS-SDE-master/baselines/ista_knee/ista_knee_ckpt_2"
    os.makedirs(save_dir, exist_ok=True)

    log_csv = os.path.join(save_dir, "train_log.csv")
    if not os.path.exists(log_csv):
        with open(log_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "val_loss", "val_psnr", "val_ssim"])

    best_psnr = -1.0

    for epoch in range(start_epoch+1, end_epoch + 1):
        model.train()
        train_loss = 0.0
        num_batches = 0

        # 新增：记录每个epoch的训练集psnr/ssim（可选）
        epoch_train_psnr = 0.0
        epoch_train_ssim = 0.0

        print(f"\n========== Epoch {epoch}/{end_epoch} ==========")
        for batch_idx, batch in enumerate(train_loader):
            x0 = batch["x0"].to(device)
            gt = batch["gt"].to(device)
            mask = batch["mask"].to(device)
            csm = batch["csm"].to(device)

            if epoch == 1 and batch_idx == 0:
                print("x0 shape:", x0.shape)
                print("gt shape:", gt.shape)
                print("mask shape:", mask.shape)
                print("csm shape:", batch["csm"].shape)
                print("x0 range:", x0.min().item(), x0.max().item())
                print("gt range:", gt.min().item(), gt.max().item())
                print("x0 mag range:", complex_to_mag(x0).min().item(), complex_to_mag(x0).max().item())
                print("gt mag range:", complex_to_mag(gt).min().item(), complex_to_mag(gt).max().item())

            pred, sym_losses = model(x0, csm, mask)

            loss_discrepancy = criterion(pred, gt)
            loss_constraint = sum(torch.mean(sym ** 2) for sym in sym_losses)
            loss = loss_discrepancy + gamma * loss_constraint

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # --------------------------
            # 核心修改：每个batch输出实时结果
            # --------------------------
            batch_loss = loss.item()
            train_loss += batch_loss
            num_batches += 1

            # 可选：计算当前batch的PSNR/SSIM（训练过程实时监控）
            batch_psnr, batch_ssim = compute_metrics(pred, gt)
            epoch_train_psnr += batch_psnr
            epoch_train_ssim += batch_ssim

            # 打印batch级实时进度（带百分比）
            progress = (batch_idx + 1) / total_train_batches * 100
            print(
                f"[Epoch {epoch:03d} | Batch {batch_idx + 1:04d}/{total_train_batches:04d} ({progress:.1f}%)] "
                f"Batch Loss: {batch_loss:.6f} | "
                f"Batch PSNR: {batch_psnr:.2f} | "
                f"Batch SSIM: {batch_ssim:.4f}",
                flush=True  # 强制刷新输出，避免日志卡顿
            )

        # 计算epoch级平均训练指标
        avg_train_loss = train_loss / max(num_batches, 1)
        avg_train_psnr = epoch_train_psnr / max(num_batches, 1)
        avg_train_ssim = epoch_train_ssim / max(num_batches, 1)

        # 打印epoch级汇总结果
        print(f"\n[Epoch {epoch:03d} Summary] "
              f"Avg Train Loss: {avg_train_loss:.6f} | "
              f"Avg Train PSNR: {avg_train_psnr:.2f} | "
              f"Avg Train SSIM: {avg_train_ssim:.4f}")

        if epoch % save_every == 0:
            val_loss, val_psnr, val_ssim = validate(model, test_loader, criterion)

            print(
                f"\n[Val {epoch:03d}] "
                f"Loss: {val_loss:.6f}, "
                f"PSNR: {val_psnr:.2f}, "
                f"SSIM: {val_ssim:.4f}"
            )

            with open(log_csv, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    epoch,
                    f"{avg_train_loss:.6f}",
                    f"{val_loss:.6f}",
                    f"{val_psnr:.4f}",
                    f"{val_ssim:.6f}",
                ])

            # 保存 latest
            latest_path = os.path.join(save_dir, "latest.pth")
            save_checkpoint(latest_path, model, optimizer, epoch, best_psnr)

            # 保存每个验证点的 checkpoint
            epoch_path = os.path.join(save_dir, f"epoch_{epoch}.pth")
            save_checkpoint(epoch_path, model, optimizer, epoch, best_psnr)

            # 按 val PSNR 保存 best
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                best_path = os.path.join(save_dir, "best.pth")
                save_checkpoint(best_path, model, optimizer, epoch, best_psnr)
                print(f"New best model saved to: {best_path} (PSNR={best_psnr:.2f})")

    print("\n" + "=" * 60)
    print("Training finished.")
    print(f"Best Val PSNR: {best_psnr:.2f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
