import h5py
import numpy as np

# 替换为你的灵敏度图文件路径
smaps_path = "/home/wanshiyu/PycharmProjects/HFS-SDE-master/data/multicoil_test/maps/file1002576.h5"

with h5py.File(smaps_path, 'r') as f:
    smaps = f['s_maps'][:]
    print("✅ 你的灵敏度图最终尺寸：", smaps.shape)  # 必须输出 (16, 16, 320, 320)
    print("✅ 数据类型：", smaps.dtype)              # 必须输出 complex64
    print("✅ 幅值范围（正常0~1）：", np.min(np.abs(smaps)), "~", np.max(np.abs(smaps)))
