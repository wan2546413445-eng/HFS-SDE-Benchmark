import h5py
import numpy as np
import scipy.linalg as la
from scipy.fft import fft2, ifft2, fftshift, ifftshift
import os

def load_fastmri_data(h5_path):
    """加载fastMRI多线圈k空间数据"""
    with h5py.File(h5_path, 'r') as f:
        kspace = f['kspace'][:]
        kspace = kspace.astype(np.complex64)  # 转为复数格式
    return kspace

def espirit_calib(kspace, acs_size=24, kernel_size=6, crop=0.95, eig_thresh=0.01):
    """
    纯Python手动实现ESPIRiT，生成灵敏度图
    参数：
        kspace: 3维多线圈k空间 (coils, H, W)
        acs_size: ACS中心区域大小（和原BART一致）
        kernel_size: ESPIRiT核大小（经典6x6）
    返回：
        sens_maps: 灵敏度图 (coils, H, W)
    """
    coils, H, W = kspace.shape
    print(f"k空间信息：线圈数{coils}，尺寸{H}x{W}")

    # 1. 提取k空间中心ACS区域
    center_h, center_w = H // 2, W // 2
    acs_h_start = center_h - acs_size // 2
    acs_h_end = center_h + acs_size // 2
    acs_w_start = center_w - acs_size // 2
    acs_w_end = center_w + acs_size // 2
    acs_kspace = kspace[:, acs_h_start:acs_h_end, acs_w_start:acs_w_end]

    # 2. ACS区域逆FFT到图像域
    acs_img = ifftshift(ifft2(fftshift(acs_kspace, axes=(1,2)), axes=(1,2)), axes=(1,2))

    # 3. 构建数据矩阵Y（提取局部邻域）
    pad_size = kernel_size // 2
    acs_img_padded = np.pad(acs_img, ((0,0), (pad_size, pad_size), (pad_size, pad_size)), mode='constant')
    Y_list = []
    for i in range(acs_size):
        for j in range(acs_size):
            patch = acs_img_padded[:, i:i+kernel_size, j:j+kernel_size]
            Y_list.append(patch.reshape(coils, -1).T)
    Y = np.array(Y_list).reshape(-1, coils)

    # 4. 协方差矩阵SVD分解
    YYH = Y.conj().T @ Y / Y.shape[0]
    U, S, VH = la.svd(YYH)

    # 5. 裁剪特征向量
    n_crop = int(crop * coils)
    U = U[:, :n_crop]

    # 6. 生成全尺寸灵敏度图
    sens_maps = np.zeros((coils, H, W), dtype=np.complex64)
    for i in range(H):
        for j in range(W):
            # 边界像素插值
            if (i < pad_size) or (i >= H - pad_size) or (j < pad_size) or (j >= W - pad_size):
                ni = max(pad_size, min(i, H - pad_size - 1))
                nj = max(pad_size, min(j, W - pad_size - 1))
                sens_maps[:, i, j] = sens_maps[:, ni, nj]
                continue
            # 内部像素计算
            patch = acs_img_padded[:, i-i%acs_size:i-i%acs_size+kernel_size, j-j%acs_size:j-j%acs_size+kernel_size]
            vec = patch.reshape(coils, -1).T @ U
            vec = vec @ U.conj().T
            sens_maps[:, i, j] = vec.mean(axis=0)

    # 7. 归一化
    sens_maps = sens_maps / np.linalg.norm(sens_maps, axis=0, keepdims=True)
    # 8. 去噪声
    eig_max = S.max()
    sens_maps = sens_maps * (eig_max > eig_thresh)

    return sens_maps

def save_sens_maps(sens_maps, save_path):
    """保存灵敏度图（兼容HFS-SDE）"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with h5py.File(save_path, 'w') as f:
        f.create_dataset('sens_maps', data=sens_maps)
    print(f"灵敏度图已保存：{save_path}")

def main():
    # ====================== 仅需修改这2处路径 ======================
    INPUT_KSPACE_PATH = "/mnt/SSD/wsy/projects/HFS-SDE-master/data/multicoil_test/kspace/file1000082.h5"  # 你的k空间数据
    OUTPUT_SENS_PATH = "/mnt/SSD/wsy/projects/HFS-SDE-master/data/multicoil_test/maps/file1000082_sens.h5"  # 保存路径
    ACS_SIZE = 24  # 无需修改，和原BART一致
    # ==============================================================

    # 加载数据
    kspace_raw = load_fastmri_data(INPUT_KSPACE_PATH)
    print(f"原始k空间shape：{kspace_raw.shape}")

    # 处理维度（4维→3维，取第0张切片）
    if len(kspace_raw.shape) == 4:
        kspace = kspace_raw[0]  # 取第0张切片，可修改slice_idx调整
        print(f"取第0张切片，处理后shape：{kspace.shape}")
    else:
        kspace = kspace_raw
        print(f"3维数据，直接处理：{kspace.shape}")

    # 生成灵敏度图
    print("开始生成灵敏度图...")
    sens_maps = espirit_calib(kspace, acs_size=ACS_SIZE)
    print(f"灵敏度图shape：{sens_maps.shape}")

    # 保存
    save_sens_maps(sens_maps, OUTPUT_SENS_PATH)
    print("===================== 流程结束 =====================")

if __name__ == "__main__":
    main()
