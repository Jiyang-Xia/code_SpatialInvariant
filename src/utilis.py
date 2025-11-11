import random
import torch
import numpy as np
import warnings
import pandas as pd
warnings.filterwarnings("ignore")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def denormalize_tensor(tensor, min_vals, max_vals, eps=1e-6):
    """
    逆标准化张量，将归一化后的数据还原到原始尺度。
    
    参数:
        tensor: 已归一化的张量 (例如模型输出)
        min_vals: 用于标准化的最小值张量
        max_vals: 用于标准化的最大值张量
        eps: 防止除零的微小常数 (与 normalize_tensor 中保持一致)
    返回:
        原始尺度下的张量
    """
    return tensor * (max_vals - min_vals + eps) + min_vals

