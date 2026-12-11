
import torch
import torch.nn as nn
import torch.nn.functional as F

# 简化的FusedLeakyReLU
class FusedLeakyReLU(nn.Module):
    def __init__(self, channel, bias=True, negative_slope=0.2, scale=2**0.5):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(channel)) if bias else None
        self.negative_slope = negative_slope
        self.scale = scale
    
    def forward(self, x):
        if self.bias is not None:
            bias = self.bias.view(1, -1, 1, 1)
            x = x + bias
        return F.leaky_relu(x, self.negative_slope) * self.scale

def fused_leaky_relu(x, bias=None, negative_slope=0.2, scale=2**0.5):
    if bias is not None:
        bias = bias.view(1, -1, 1, 1)
        x = x + bias
    return F.leaky_relu(x, negative_slope) * scale

def upfirdn2d(x, kernel, up=1, down=1, pad=(0, 0)):
    """简化的上采样/下采样"""
    if up != 1 or down != 1:
        return F.interpolate(x, scale_factor=up/down, mode='bilinear', align_corners=True)
    return x
