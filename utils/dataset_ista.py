import os
import pickle
import h5py
import numpy as np
import scipy.io as scio
import torch
from torch.utils.data import Dataset, DataLoader

from utils.utils import (
    get_all_files,
    crop,
    IFFT2c,
    FFT2c,
    Emat_xyt_complex,
)


def complex_to_2ch(x: torch.Tensor) -> torch.Tensor:
    """
    x: complex torch tensor
       shape [1, 1, H, W] or [1, H, W]
    return: float tensor, shape [2, H, W]
    """
    if x.ndim == 4:
        x = x.squeeze(0)  # [1, H, W]
    if x.ndim == 3:
        x = x.squeeze(0)  # [H, W]
    out = torch.stack([torch.real(x), torch.imag(x)], dim=0)
    return out.float()


def get_project_root():
    """
    当前文件在: HFS-SDE-master/utils/dataset_ista.py
    项目根目录是: HFS-SDE-master
    """
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_mask_cpu(config, caller="sample"):
    """
    仿照 utils.get_mask，但不放到 GPU，避免 DataLoader worker 出问题。
    返回 shape [1, 1, H, W] 的 complex torch tensor (CPU).
    """
    if caller == "sde":
        if config.training.mask_type == "low_frequency":
            mask_rel = (
                "mask/"
                + config.training.mask_type
                + "_acs"
                + config.training.acs
                + ".mat"
            )
        elif config.training.mask_type == "center":
            mask_rel = (
                "mask/"
                + config.training.mask_type
                + "_length"
                + config.training.acs
                + ".mat"
            )
        else:
            mask_rel = (
                "mask/"
                + config.training.mask_type
                + "_acc"
                + config.training.acc
                + "_acs"
                + config.training.acs
                + ".mat"
            )
    elif caller == "sample":
        mask_rel = (
            "mask/"
            + config.sampling.mask_type
            + "_acc"
            + config.sampling.acc
            + "_acs"
            + config.sampling.acs
            + ".mat"
        )
    else:
        raise ValueError(f"Unsupported caller: {caller}")

    mask_file = os.path.join(get_project_root(), mask_rel)

    if not os.path.exists(mask_file):
        raise FileNotFoundError(f"Mask file not found: {mask_file}")

    # 兼容 HFS 项目里的两种可能字段名
    mat = scio.loadmat(mask_file)
    if "mask" in mat:
        mask = mat["mask"]
    elif "mask_matrix" in mat:
        mask = mat["mask_matrix"]
    else:
        raise KeyError(f"No 'mask' or 'mask_matrix' key found in {mask_file}")

    mask = mask.astype(np.complex64)
    mask = np.expand_dims(mask, axis=0)  # [1, H, W]
    mask = np.expand_dims(mask, axis=0)  # [1, 1, H, W]
    mask = torch.from_numpy(mask)

    print(f"[ISTA] load mask from: {mask_file}")
    return mask


class FastMRIKneeISTADataset(Dataset):
    def __init__(self, config, mode):
        super(FastMRIKneeISTADataset, self).__init__()
        self.config = config
        self.mode = mode

        # 这里继续沿用你当前 HFS 的 pkl 路径
        input_pkl = "/mnt/SSD/wsy/projects/HFS-SDE-master/data/data_slice.pkl"

        if mode in ["train", "training"]:
            self.kspace_dir = "/mnt/SSD/wsy/projects/HFS-SDE-master/data/multicoil_train_knee/kspace/"
            self.maps_dir = "/mnt/SSD/wsy/projects/HFS-SDE-master/data/multicoil_train_knee/maps/"
        elif mode in ["test", "sample"]:
            self.kspace_dir = "/mnt/SSD/wsy/projects/HFS-SDE-master/data/multicoil_test/kspace/"
            self.maps_dir = "/mnt/SSD/wsy/projects/HFS-SDE-master/data/multicoil_test/maps/"
        else:
            raise NotImplementedError(f"Unsupported mode: {mode}")

        self.file_list = get_all_files(self.kspace_dir)

        # 只保留 knee
        self.file_list = [
            f for f in self.file_list
            if "brain" not in os.path.basename(f).lower()
        ]

        print(f"[ISTA] mode={self.mode}, num files={len(self.file_list)}")

        with open(input_pkl, "rb") as pkl_file:
            data_dict = pickle.load(pkl_file)

        self.num_slices = np.zeros(len(self.file_list), dtype=int)

        for idx, file in enumerate(self.file_list):
            fname = os.path.basename(file)
            raw_slices = int(data_dict[fname])

            # training/test: 跳过前6张
            # sample: 保留全部
            if self.mode in ["train", "training", "test"]:
                self.num_slices[idx] = max(raw_slices - 6, 1)
            else:  # sample 或其他
                self.num_slices[idx] = raw_slices

        self.slice_mapper = np.cumsum(self.num_slices) - 1

        print(f"[ISTA] mode={self.mode}, total slices={int(np.sum(self.num_slices))}")

        # 为了和你已有 HFS 测试口径对齐，这里统一用 sample 的 mask 配置
        # 例如 uniform_acc10_acs24
        self.mask = load_mask_cpu(config, caller="sample")
        mask_real = self.mask.real.float()  # [1,1,H,W]
        self.mask_1ch = mask_real.squeeze(0)  # [1,H,W]

    def __len__(self):
        return int(np.sum(self.num_slices))

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        scan_idx = int(np.where((self.slice_mapper - idx) >= 0)[0][0])
        slice_idx = (
            int(idx)
            if scan_idx == 0
            else int(idx - self.slice_mapper[scan_idx] + self.num_slices[scan_idx] - 1)
        )

        fname = os.path.basename(self.file_list[scan_idx])
        offset = 0 if self.mode == "sample" else 6

        # ---- load maps ----
        maps_file = os.path.join(self.maps_dir, fname)
        with h5py.File(maps_file, "r") as data:
            maps_idx = data["s_maps"][slice_idx+offset]      # [coil, H, W], complex
            maps_idx = np.expand_dims(maps_idx, 0)    # [1, coil, H, W]
            maps_idx = crop(maps_idx, cropx=320, cropy=320)
            maps_idx = np.squeeze(maps_idx, 0)        # [coil, 320, 320]
            maps = np.asarray(maps_idx)

        # ---- load kspace ----
        raw_file = os.path.join(self.kspace_dir, fname)

        with h5py.File(raw_file, "r") as data:
            ksp_idx = data["kspace"][slice_idx+offset]       # [coil, H, W], complex
            ksp_idx = np.expand_dims(ksp_idx, 0)      # [1, coil, H, W]
            ksp_idx = crop(IFFT2c(ksp_idx), cropx=320, cropy=320)
            ksp_idx = FFT2c(ksp_idx)
            ksp_idx = np.squeeze(ksp_idx, 0)          # [coil, 320, 320]

            # 沿用你 HFS 当前数据归一化逻辑
            if self.config.data.normalize_type == "minmax":
                # 先 full-kspace -> full-image，归一化，再投回 kspace
                img_idx = Emat_xyt_complex(
                    torch.from_numpy(ksp_idx).unsqueeze(0),
                    True,
                    torch.from_numpy(maps).unsqueeze(0),
                    1,
                ).numpy()
                abs_max = np.max(np.abs(img_idx)) + 1e-8
                img_idx = self.config.data.normalize_coeff * (img_idx / abs_max)
                ksp_idx = Emat_xyt_complex(
                    torch.from_numpy(img_idx),
                    False,
                    torch.from_numpy(maps).unsqueeze(0),
                    1,
                ).numpy().squeeze(0)

            elif self.config.data.normalize_type == "std":
                minv = np.std(ksp_idx) + 1e-8
                ksp_idx = ksp_idx / (self.config.data.normalize_coeff * minv)

            elif self.config.data.normalize_type == "img_std":
                ksp_tmp = np.expand_dims(ksp_idx, 0)
                ksp_tmp = IFFT2c(ksp_tmp)
                minv = np.std(ksp_tmp) + 1e-8
                ksp_tmp = ksp_tmp / minv
                ksp_idx = FFT2c(ksp_tmp).squeeze(0)

            kspace = np.asarray(ksp_idx)

        # ---- numpy -> torch complex ----
        # shape:
        #   kspace_t: [1, coil, 320, 320]
        #   maps_t:   [1, coil, 320, 320]
        kspace_t = torch.from_numpy(kspace).unsqueeze(0).to(torch.complex64)
        maps_t = torch.from_numpy(maps).unsqueeze(0).to(torch.complex64)
        mask_t = self.mask.to(torch.complex64)  # [1, 1, 320, 320]

        # ---- GT: fully-sampled image ----
        gt = Emat_xyt_complex(kspace_t, True, maps_t, 1)

        # ---- undersampled kspace ----
        y = kspace_t * mask_t

        # ---- zero-filled / E^H y ----
        x0 = Emat_xyt_complex(y, True, maps_t, mask_t)

        # ---- per-sample normalization using GT magnitude ----
        gt_mag = torch.abs(gt)
        scale = torch.max(gt_mag) + 1e-8

        x0 = x0 / scale
        gt = gt / scale

        # ---- complex -> 2-channel real ----
        x0 = complex_to_2ch(x0)  # [2, H, W]
        gt = complex_to_2ch(gt)  # [2, H, W]

        # ---- csm: complex -> real-imag channel stack ----
        # maps_t: [1, coil, H, W] complex
        # 变成 [2*coil, H, W]，前半是实部，后半是虚部
        csm = torch.cat([maps_t.real, maps_t.imag], dim=1).squeeze(0).float()

        return {
            "x0": x0,
            "gt": gt,
            "mask": self.mask_1ch,  # [1, H, W]
            "csm": csm,  # [2*coil, H, W]
            "file_name": fname,
            "slice_idx": slice_idx,
        }

def get_ista_dataset(config, mode):
    dataset = FastMRIKneeISTADataset(config, mode)

    if mode in ["train", "training"]:
        data = DataLoader(
            dataset,
            batch_size=config.training.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=False,
        )
    else:
        data = DataLoader(
            dataset,
            batch_size=config.sampling.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
        )

    print(f"[ISTA] {mode} data loaded")
    return data
