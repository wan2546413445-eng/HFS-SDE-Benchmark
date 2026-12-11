import h5py
import numpy as np
import matplotlib.pyplot as plt
# 替换为你的maps目录下的h5文件路径
smaps_path = "/home/wanshiyu/PycharmProjects/HFS-SDE-master/data/multicoil_brain/maps/file_brain_AXFLAIR_200_6002527.h5"


# 读取数据（已验证有效）
with h5py.File(smaps_path, 'r') as f:
    smaps = f['s_maps'][:].astype(np.complex64)
num_slices, num_coils, h, w = smaps.shape
print(f"灵敏度图参数：{num_slices}切片、{num_coils}线圈、{h}x{w}尺寸（已验证有效）")

# ===================== 2. 核心处理：让边缘变黑（和学姐图一致） =====================
slice_idx = 0  # 选第0个切片展示（可按需改）
csm = smaps[slice_idx]  # 当前切片的所有线圈灵敏度图 (16, 640, 320)

# 步骤1：幅值阈值截断（把边缘弱信号/噪声设为0→变黑）
csm_amp = np.abs(csm)  # 取所有线圈的幅值
signal_threshold = np.max(csm_amp) * 0.05  # 阈值设为最大幅值的5%（可调）
csm_amp_black = np.copy(csm_amp)
csm_amp_black[csm_amp_black < signal_threshold] = 0  # 低于阈值的像素设为0

# 步骤2：（可选）裁剪有效区域（只保留脑部，进一步强化黑边）
# 若阈值截断已满足，可注释这部分；若边缘仍有杂色，调整裁剪坐标
roi = [50, 590, 20, 300]  # 脑部大致区域 [h_start, h_end, w_start, w_end]
h_start, h_end, w_start, w_end = roi
csm_amp_final = csm_amp_black[:, h_start:h_end, w_start:w_end]  # 裁剪后 (16, 540, 280)

# ===================== 3. 可视化：16个线圈+黑边缘+学姐风格 =====================
fig, axes = plt.subplots(4, 4, figsize=(16, 16))
fig.suptitle(f'Coil Maps (Slice {slice_idx}) - Black Edge Style', fontsize=20)

# 遍历16个线圈，逐个绘制
for coil_idx in range(num_coils):
    ax = axes[coil_idx//4, coil_idx%4]
    # 绘制灰度图（和学姐图的视觉风格一致）
    im = ax.imshow(csm_amp_final[coil_idx], cmap='gray', vmin=0, vmax=np.max(csm_amp_final))
    ax.set_title(f'Coil {coil_idx+1}', fontsize=12)
    ax.axis('off')  # 关闭坐标轴，简洁化

# 添加统一颜色条（体现幅值尺度）
fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, pad=0.02)

# 保存+展示
plt.tight_layout()
plt.savefig('coil_maps_black_edge.png', dpi=150, bbox_inches='tight')
plt.show()