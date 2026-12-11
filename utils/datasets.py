import os
import sys
import torch
import h5py
from torch.utils.data import Dataset, DataLoader
import numpy as np
from utils.utils import *
import pickle


class FastMRIKneeDataSet(Dataset):
    def __init__(self, config, mode):
        super(FastMRIKneeDataSet, self).__init__()
        self.config = config
        input_pkl = "/mnt/SSD/wsy/projects/HFS-SDE-master/data/data_slice.pkl"
        if mode in ["train", "training"]:
            self.kspace_dir = "/mnt/SSD/wsy/projects/HFS-SDE-master/data/multicoil_train_knee/kspace/"
            self.maps_dir = "/mnt/SSD/wsy/projects/HFS-SDE-master/data/multicoil_train_knee/maps/"

        elif mode == "test":
            self.kspace_dir = (
                "/mnt/SSD/wsy/projects/HFS-SDE-master/data/multicoil_test/kspace/"
            )
            self.maps_dir = "/mnt/SSD/wsy/projects/HFS-SDE-master/data/multicoil_test/maps/"

        elif mode == "sample":
            self.kspace_dir = (
                "/mnt/SSD/wsy/projects/HFS-SDE-master/data/multicoil_test/kspace/"
            )
            self.maps_dir = "/mnt/SSD/wsy/projects/HFS-SDE-master/data/multicoil_test/maps/"
        elif mode == "photom":
            self.kspace_dir = "data/photom/kspace/"
            self.maps_dir = "data/photom/map/"
        elif mode == "datashift":
            self.kspace_dir = (
                "/mnt/SSD/wsy/projects/HFS-SDE-master/data/multicoil_brain/kspace/"
            )
            self.maps_dir = (
                "/mnt/SSD/wsy/projects/HFS-SDE-master/data/multicoil_brain/maps/"
            )
        else:
            raise NotImplementedError
        self.mode = mode
        self.file_list = get_all_files(self.kspace_dir)
        print(len(self.file_list))

        self.num_slices = np.zeros(
            (
                len(
                    self.file_list,
                )
            ),
            dtype=int,
        )

        with open(input_pkl, "rb") as pkl_file:
            data_dict = pickle.load(pkl_file)

        for idx, file in enumerate(self.file_list):
            temp_path = os.path.join(self.kspace_dir, os.path.basename(file))
            print("Input file:", temp_path)
            # Exclude the first 6 frames
            if self.mode != "sample" and self.mode != "photom":
                self.num_slices[idx] = int(
                    max(data_dict[os.path.basename(file)] - 6, 1)
                )
            else:
                self.num_slices[idx] = int(data_dict[os.path.basename(file)])

        # Create cumulative index for mapping
        self.slice_mapper = np.cumsum(self.num_slices) - 1  # Counts from '0'

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        scan_idx = int(np.where((self.slice_mapper - idx) >= 0)[0][0])
        slice_idx = (
            int(idx)
            if scan_idx == 0
            else int(idx - self.slice_mapper[scan_idx] + self.num_slices[scan_idx] - 1)
        )

        maps_file = os.path.join(
            self.maps_dir, os.path.basename(self.file_list[scan_idx])
        )
        with h5py.File(maps_file, "r") as data:
            maps_idx = data["s_maps"][slice_idx]
            maps_idx = np.expand_dims(maps_idx, 0)
            maps_idx = crop(maps_idx, cropx=320, cropy=320)
            maps_idx = np.squeeze(maps_idx, 0)
            maps = np.asarray(maps_idx)

        raw_file = os.path.join(
            self.kspace_dir, os.path.basename(self.file_list[scan_idx])
        )
        with h5py.File(raw_file, "r") as data:
            ksp_idx = data["kspace"][slice_idx]
            ksp_idx = np.expand_dims(ksp_idx, 0)
            ksp_idx = crop(IFFT2c(ksp_idx), cropx=320, cropy=320)
            ksp_idx = FFT2c(ksp_idx)
            ksp_idx = np.squeeze(ksp_idx, 0)

            if self.config.data.normalize_type == "minmax":
                img_idx = Emat_xyt_complex(ksp_idx, True, maps, 1)
                img_idx = self.config.data.normalize_coeff * normalize_complex(img_idx)
                ksp_idx = Emat_xyt_complex(img_idx, False, maps, 1)
            elif self.config.data.normalize_type == "std":
                minv = np.std(ksp_idx)
                ksp_idx = ksp_idx / (self.config.data.normalize_coeff * minv)
            elif self.config.data.normalize_type == "img_std":
                ksp_idx = np.expand_dims(ksp_idx, 0)
                ksp_idx = IFFT2c(ksp_idx)
                ksp_idx = normalize_l2(ksp_idx)
                ksp_idx = FFT2c(ksp_idx)
                ksp_idx = np.squeeze(ksp_idx, 0)

            kspace = np.asarray(ksp_idx)

        

        return kspace, maps
    def __len__(self):
        # Total number of slices from all scans
        return int(np.sum(self.num_slices))

def get_dataset(config, mode):
    print("Dataset name:", config.data.dataset_name)
    if config.data.dataset_name == "fastMRI_knee": # 原有的分支
        dataset = FastMRIKneeDataSet(config, mode) # 这里的 mode 是传入的 'training', 'test' 等
        # ... (后续的 DataLoader 创建逻辑保持不变 for fastMRI_knee) ...
        # 加载数据集后立即加


    # --- 添加新分支 ---
    elif config.data.dataset_name == "phantom": # 添加这个分支
        # 当 dataset_name 是 "phantom" 时，内部调用 FastMRIKneeDataSet 并传入 "photom" 模式
        dataset = FastMRIKneeDataSet(config, "photom")
        # ... (后续的 DataLoader 创建逻辑，对于 training 模式应该与 fastMRI_knee 相同) ...
        if mode == "training": # 假设 training 模式需要 shuffle
            data = DataLoader(
                dataset,
                batch_size=config.training.batch_size,
                shuffle=True,
                num_workers=8,
                pin_memory=False,
            )
        else: # 假设其他模式（如采样）不需要 shuffle
            from utils.utils import worker_init_fn
            data = DataLoader(
                dataset,
                batch_size=config.sampling.batch_size,
                shuffle=False,
                pin_memory=False,
                worker_init_fn=worker_init_fn,
                num_workers=0,
            )
        print(mode, "data loaded for phantom")
        return data
    # --- 结束添加 ---
    else:
        # 如果 dataset_name 不是已知的任何一种，则抛出错误
        raise ValueError(f"Dataset {config.data.dataset_name} is not supported.")

    # --- 原有的 fastMRI_knee DataLoader 逻辑 ---
    if mode == "training":
        data = DataLoader(
            dataset,
            batch_size=config.training.batch_size,
            shuffle=True,
            num_workers=8,
            pin_memory=False,
        )
        # data = DataLoader(dataset, batch_size=config.training.batch_size, shuffle=True, pin_memory=True)
    else:
        from utils.utils import worker_init_fn
        data = DataLoader(
            dataset,
            batch_size=config.sampling.batch_size,
            shuffle=False,
            pin_memory=False,
        worker_init_fn=worker_init_fn,
        num_workers=0,
    )
    print(mode, "data loaded")
    return data # 这是原来的 return
