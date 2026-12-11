import sys
sys.path.append('.')
import torch
import h5py
import scipy.io as sio
import numpy as np

print("Testing basic imports...")

# 测试数据加载
print("\n1. Testing phantom data loading...")
try:
    with h5py.File('data/multicoil_test/kspace/file1002576.h5', 'r') as f:
        kspace = f['kspace'][:]
        print(f"  kspace shape: {kspace.shape}")
        print(f"  kspace dtype: {kspace.dtype}")
except Exception as e:
    print(f"  Error: {e}")

# 测试 mask 加载
print("\n2. Testing mask loading...")
try:
    mask = sio.loadmat('mask/low_frequency_acs24.mat')
    print(f"  Mask keys: {list(mask.keys())}")
    for key in mask:
        if not key.startswith('__'):
            print(f"    {key}: {type(mask[key])}")
except Exception as e:
    print(f"  Error: {e}")

# 测试模型加载
print("\n3. Testing model checkpoint loading...")
try:
    checkpoint = torch.load('/home/wanshiyu/PycharmProjects/HFS-SDE-master/checkpoints/hfssde/checkpoint_190.pth', map_location='cpu')
    print(f"  Checkpoint type: {type(checkpoint)}")
    if isinstance(checkpoint, dict):
        print(f"  Checkpoint keys: {list(checkpoint.keys())}")
    else:
        print(f"  Checkpoint has {len(checkpoint)} parameters")
except Exception as e:
    print(f"  Error: {e}")

print("\nDone!")
