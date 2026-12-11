import pickle

# 替换为你的data_slice.pkl实际路径
pkl_path = "/mnt/SSD/wsy/projects/HFS-SDE-master/data/data_slice.pkl"
with open(pkl_path, "rb") as f:
    data_dict = pickle.load(f)

# 打印所有键（文件名）+ 顺序
print("data_slice.pkl中的文件列表（含顺序）：")
for idx, file_name in enumerate(data_dict.keys()):
    print(f"第{idx+1}个：{file_name}")

# 检查是否包含目标文件
target_file = "file1002535.h5"
if target_file in data_dict:
    print(f"\n✅ 找到目标文件：{target_file}")
else:
    print(f"\n❌ 未找到目标文件：{target_file}，当前pkl里的文件是：{list(data_dict.keys())}")
