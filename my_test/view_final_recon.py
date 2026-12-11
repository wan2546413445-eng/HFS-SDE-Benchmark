import scipy.io as sio
import matplotlib.pyplot as plt
import numpy as np

# 1. 重建结果路径（无需修改，保持你的路径）
recon_path = "/mnt/SSD/wsy/projects/HFS-SDE-master/results/2023_10_07T20_39_52_ddpm_hfssde_low_frequency_16_std_20.0_N_1000/10_24_uniform_ckpt_190_euler_maruyama_noequal_photom_nofft_0.16_predictor_mse_2.5_corrector_mse_0.1_False__photom_seed_1000/recon_1.mat"

# 2. 读取.mat文件
mat_data = sio.loadmat(recon_path)

# 3. 查看文件中的所有变量
print("重建结果文件中的变量名：", list(mat_data.keys()))

# 4. 提取并可视化重建图像
for key in mat_data.keys():
    # 跳过系统默认变量
    if key.startswith("__"):
        continue
    # 获取图像数据并压缩多余维度
    recon_img = mat_data[key].squeeze()
    print(f"原始重建图像维度：{recon_img.shape}")
    print(f"原始重建图像数据类型：{recon_img.dtype}")  # 会输出 complex64
    
    # ========== 关键修改：提取复数的幅度（模），转换为实数 ==========
    recon_img_real = np.abs(recon_img)  # 取模，得到实数图像（MRI可视化的标准操作）
    # 可选：归一化到0-1区间，让图像对比度更友好
    recon_img_real = (recon_img_real - np.min(recon_img_real)) / (np.max(recon_img_real) - np.min(recon_img_real))
    print(f"转换后实数图像维度：{recon_img_real.shape}")
    
    # 5. 可视化并保存为普通图片
    plt.figure(figsize=(8, 8))
    plt.imshow(recon_img_real, cmap="gray")  # 此时是实数，可正常显示
    plt.title("最终重建的幻影MRI图像（幅度）", fontsize=12)
    plt.axis("off")
    # 保存为PNG图片（保存在项目根目录）
    plt.savefig("final_phantom_recon.png", dpi=300, bbox_inches="tight")
    plt.show()
    
    print("✅ 重建图像已保存为：final_phantom_recon.png")
    break
