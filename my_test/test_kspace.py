import os
import numpy as np
import h5py
import warnings

warnings.filterwarnings('ignore')

# ===================== 配置项（替换为你的实际路径） =====================
# 你的kspace文件路径
YOUR_KSPACE_PATH = "/home/wanshiyu/PycharmProjects/HFS-SDE-master/data/multicoil_test/kspace/file1002576.h5"
# 作者的kspace文件路径（若有）/ 作者的Mask文件路径（核心用于匹配验证）
AUTHOR_REF_PATH = "/home/wanshiyu/PycharmProjects/HFS-SDE-master/data/photom/kspace/1.h5"  # 作者kspace/Mask路径
# 作者Mask在H5文件中的数据集名称（通常是'mask'/'mask_und'/'sampling_mask'）
AUTHOR_MASK_KEY = "mask"
# 你的kspace在H5中的数据集名称（通常是'kspace'）
YOUR_KSPACE_KEY = "kspace"


# ===================== 核心检测函数 =====================
def check_kspace_consistency(your_kspace_path, author_ref_path, mask_key="mask", your_kspace_key="kspace"):
    """
    检测你的kspace与作者数据的一致性，重点验证Mask匹配性
    :param your_kspace_path: 你的kspace文件路径
    :param author_ref_path: 作者kspace/Mask文件路径
    :param mask_key: 作者Mask的数据集名称
    :param your_kspace_key: 你的kspace数据集名称
    :return: 详细对比报告
    """
    report = []
    report.append("=" * 60)
    report.append("          KSPACE & Mask 一致性检测报告          ")
    report.append("=" * 60)

    # -------------------- 步骤1：加载你的kspace --------------------
    try:
        with h5py.File(your_kspace_path, "r") as f:
            your_kspace = f[your_kspace_key][:]
            your_shape = your_kspace.shape
            your_dtype = str(your_kspace.dtype)
            # 提取核心维度（切片数、线圈数、高度、宽度）
            if len(your_shape) == 4:
                your_num_slices, your_num_coils, your_h, your_w = your_shape
            else:
                report.append(f"❌ 你的kspace维度数异常：{len(your_shape)}（作者应为4维：切片数×线圈数×高×宽）")
                return "\n".join(report)

        report.append(f"\n【你的kspace核心信息】")
        report.append(f"  文件路径：{your_kspace_path}")
        report.append(
            f"  完整Shape：{your_shape} → (切片数:{your_num_slices}, 线圈数:{your_num_coils}, 高度:{your_h}, 宽度:{your_w})")
        report.append(f"  数据类型：{your_dtype}")
        report.append(f"  幅值范围：{np.min(np.abs(your_kspace)):.8f} ~ {np.max(np.abs(your_kspace)):.8f}")
        report.append(f"  非零值占比：{(np.abs(your_kspace) > 1e-8).sum() / your_kspace.size * 100:.2f}%")

    except Exception as e:
        report.append(f"❌ 加载你的kspace失败：{str(e)}")
        return "\n".join(report)

    # -------------------- 步骤2：加载作者参考数据（kspace/Mask） --------------------
    try:
        with h5py.File(author_ref_path, "r") as f:
            # 优先检测作者Mask（核心匹配项）
            if mask_key in f.keys():
                author_mask = f[mask_key][:]
                author_mask_shape = author_mask.shape
                report.append(f"\n【作者Mask核心信息】")
                report.append(f"  文件路径：{author_ref_path}")
                report.append(f"  Mask Shape：{author_mask_shape}")
                # 验证Mask与你的kspace尺寸匹配（关键！）
                if len(author_mask_shape) == 2:
                    author_mask_h, author_mask_w = author_mask_shape
                    # 对比高度/宽度
                    h_match = author_mask_h == your_h
                    w_match = author_mask_w == your_w
                    report.append(f"  Mask尺寸 vs 你的kspace尺寸：")
                    report.append(
                        f"    高度：作者{author_mask_h} vs 你的{your_h} → {'✅ 匹配' if h_match else '❌ 不匹配'}")
                    report.append(
                        f"    宽度：作者{author_mask_w} vs 你的{your_w} → {'✅ 匹配' if w_match else '❌ 不匹配'}")
                    if not (h_match and w_match):
                        report.append(
                            f"    ⚠️  Mask尺寸不匹配！作者Mask是{author_mask_h}×{author_mask_w}，你的kspace是{your_h}×{your_w}")

            # 若有作者kspace，直接全维度对比
            if "kspace" in f.keys():
                author_kspace = f["kspace"][:]
                author_shape = author_kspace.shape
                author_dtype = str(author_kspace.dtype)
                report.append(f"\n【作者kspace核心信息】")
                report.append(f"  完整Shape：{author_shape}")
                if len(author_shape) == 4:
                    author_num_slices, author_num_coils, author_h, author_w = author_shape
                    report.append(
                        f"  维度拆解：(切片数:{author_num_slices}, 线圈数:{author_num_coils}, 高度:{author_h}, 宽度:{author_w})")
                    # 逐项对比维度
                    report.append(f"  维度对比：")
                    report.append(
                        f"    切片数：作者{author_num_slices} vs 你的{your_num_slices} → {'✅ 匹配' if author_num_slices == your_num_slices else '❌ 不匹配'}")
                    report.append(
                        f"    线圈数：作者{author_num_coils} vs 你的{your_num_coils} → {'✅ 匹配' if author_num_coils == your_num_coils else '❌ 不匹配'}")
                    report.append(
                        f"    高度：作者{author_h} vs 你的{your_h} → {'✅ 匹配' if author_h == your_h else '❌ 不匹配'}")
                    report.append(
                        f"    宽度：作者{author_w} vs 你的{your_w} → {'✅ 匹配' if author_w == your_w else '❌ 不匹配'}")
                report.append(
                    f"  数据类型：{author_dtype} → {'✅ 匹配' if author_dtype == your_dtype else f'❌ 不匹配（你的：{your_dtype}）'}")
                report.append(f"  幅值范围：{np.min(np.abs(author_kspace)):.8f} ~ {np.max(np.abs(author_kspace)):.8f}")

    except Exception as e:
        report.append(f"\n❌ 加载作者参考数据失败：{str(e)}")
        return "\n".join(report)

    # -------------------- 步骤3：关键匹配性总结 --------------------
    report.append("\n" + "=" * 60)
    report.append("                核心匹配性总结                ")
    report.append("=" * 60)
    # 核心判断：Mask的高/宽是否与你的kspace高/宽一致（Mask匹配的关键）
    if 'author_mask_h' in locals() and 'author_mask_w' in locals():
        if author_mask_h == your_h and author_mask_w == your_w:
            report.append(f"✅ Mask尺寸完全匹配！可直接使用作者Mask")
        else:
            report.append(
                f"❌ Mask尺寸不匹配！需将你的kspace裁剪/填充至{author_mask_h}×{author_mask_w}，或调整作者Mask尺寸")
    # 若有作者kspace，补充全维度总结
    if 'author_shape' in locals() and len(author_shape) == 4 and len(your_shape) == 4:
        full_match = (author_shape[2:] == your_shape[2:])  # 高/宽是Mask匹配的核心，切片数/线圈数不影响Mask
        if full_match:
            report.append(f"✅ 你的kspace高/宽与作者一致，Mask可正常匹配")
        else:
            report.append(f"❌ 你的kspace高/宽与作者不一致，Mask无法匹配")

    return "\n".join(report)


# ===================== 执行检测并输出报告 =====================
if __name__ == "__main__":
    # 执行检测
    detection_report = check_kspace_consistency(
        your_kspace_path=YOUR_KSPACE_PATH,
        author_ref_path=AUTHOR_REF_PATH,
        mask_key=AUTHOR_MASK_KEY,
        your_kspace_key=YOUR_KSPACE_KEY
    )
    # 打印报告
    print(detection_report)
    # 保存报告到文件（方便核对）
    with open("kspace_mask_consistency_report.txt", "w", encoding="utf-8") as f:
        f.write(detection_report)
    print(f"\n📄 检测报告已保存到：{os.path.abspath('kspace_mask_consistency_report.txt')}")
