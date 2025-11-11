import torch
import math

def fourier_encode(x, num_bands=2, max_freq=5.0):   #output dim = 2*2*num_bands
    """
    x: [N, 2], [lon, lat] in degree
    返回: [N, 4 * num_bands]
    """
    # 归一化到 [-1, 1]，可选但常用
    x_norm = x / torch.tensor([180.0, 90.0], device=x.device)

    # 频率带：从 1 到 max_freq 的 logspace
    freq_bands = torch.logspace(0., math.log10(max_freq), num_bands, device=x.device)

    # [N, 2] -> [N, 2, num_bands]
    x_expanded = x_norm.unsqueeze(-1) * freq_bands
    x_expanded = 2 * math.pi * x_expanded

    sin_enc = torch.sin(x_expanded)
    cos_enc = torch.cos(x_expanded)

    enc = torch.cat([sin_enc, cos_enc], dim=-1)  # [N, 2, 2*num_bands]
    return enc.view(x.shape[0], -1)