# coding=utf-8
# Copyright 2020 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Lint as: python3
"""Training DDPM with VP SDE."""
from configs.default_fastMRI_configs import get_default_configs

def get_config():
    config = get_default_configs()
    # training
    training = config.training
    training.sde = "hfssde"
    training.continuous = True
    training.reduce_mean = True
    training.mask_type = "low_frequency"  # 可选：用于训练的掩码类型
    training.acc = "None"                # 可选：如前所述，仅 ACS
    training.acs = "16"                  # 可选：ACS 大小
    training.mean_equal = "noequal"      # 可选

    # sampling (训练阶段不需要，但保留原样或清空)
    sampling = config.sampling
    # 可以保留原样，因为训练时 main.py 可能不会用到 sampling 部分
    # 或者可以清空或设置为占位符
    # sampling.folder = "" # 或保留原样，训练时通常不用
    # sampling.ckpt = 0
    # sampling.mask_type = "uniform" # 仅采样用
    # ... 保持原样即可，因为训练模式下 main.py 会忽略或覆盖

    # data - 这是关键修改点
    data = config.data
    data.dataset_name = "phantom" # 修改：明确指定为 phantom 数据集
    data.image_size = 320         # 确保与你的 phantom 数据尺寸一致
    data.normalize_type = "std"   # 确保归一化方式适合 phantom
    data.normalize_coeff = 1.5    # 确保归一化系数适合 phantom
    # data.centered = False # 保持与原文件一致

    # model - 保持与原文件一致
    model = config.model
    model.name = "ddpm"
    model.scale_by_sigma = False
    model.ema_rate = 0.9999
    model.normalization = "GroupNorm"
    model.nonlinearity = "swish"
    model.nf = 128
    model.ch_mult = (1, 2, 2, 2)
    model.num_res_blocks = 2
    model.attn_resolutions = (16,)
    model.resamp_with_conv = True
    model.conditional = True

    # optimization - 保持与原文件一致或根据需要调整
    # optim = config.optim
    # optim.lr = 2e-4 # 可以调整学习率

    return config