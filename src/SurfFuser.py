import torch
import torch.nn.functional as F
import xarray as xr
import numpy as np

def _to_tensor(x, device=None, dtype=torch.float32):
    """
    把 xarray.DataArray / numpy array / python 标量
    统一转成 torch.Tensor，方便在前处理函数里用。
    """
    if isinstance(x, xr.DataArray):
        arr = x.values
    elif isinstance(x, np.ndarray):
        arr = x
    else:
        # 标量 / list 之类，直接用 as_tensor
        return torch.as_tensor(x, dtype=dtype, device=device)
    return torch.as_tensor(arr, dtype=dtype, device=device)

def effective_radiation( SW_down, LW_down,
                         alpha_roof, alpha_perv, alpha_imperv, alpha_wall,
                         eps_roof,   eps_perv,   eps_imperv,   eps_wall,
                         roof_frac, perv_frac, H_over_W,
                         alpha_ref=0.15, eps_ref=0.95,
                         c_w=0.3, w_max=0.4, eps=1e-6):
    '''
    k_Q = Q_phys / Q_ref
    '''
    
    
    # weights
    roof_frac = roof_frac * (1- perv_frac) #将屋顶比例转换为单元格中的比例
    imperv_frac = torch.clamp(1 - roof_frac - perv_frac, 0, 1) #不透水路面面积
    w_wall = torch.clamp(c_w * H_over_W, 0, w_max) #墙面参与辐射的权重
    w_floor = (perv_frac + imperv_frac) * (1 - w_wall) 
    w_roof  = roof_frac * (1 - w_wall)
    w_sum = (w_roof + w_floor + w_wall).clamp_min(eps)
    w_roof, w_floor, w_wall = w_roof/w_sum, w_floor/w_sum, w_wall/w_sum

    # split floor weights by perv/imperv composition
    floor_perv_share = perv_frac / (perv_frac + imperv_frac + eps)
    floor_imperv_share = 1 - floor_perv_share
    
    #基于Surf字段的“有效城市反照率 / 辐射率”
    alpha_eff = (w_roof*alpha_roof
                + w_floor*(floor_perv_share*alpha_perv + floor_imperv_share*alpha_imperv)
                + w_wall*alpha_wall)
    eps_eff   = (w_roof*eps_roof
                + w_floor*(floor_perv_share*eps_perv + floor_imperv_share*eps_imperv)
                + w_wall*eps_wall)

    Q_ref  = (1 - alpha_ref) * SW_down + eps_ref * LW_down  #构建一个共享的独立陆面（城市）单元
    Q_phys = (1 - alpha_eff) * SW_down + eps_eff * LW_down
    k_Q    = torch.clamp(Q_phys / (Q_ref.abs() + eps), 0.0, 5.0)
    return Q_ref, Q_phys, k_Q

def storage_share_from_inertia(k_roof, C_roof, k_perv, C_perv, k_imperv, C_imperv, k_wall, C_wall,
                               roof_frac, perv_frac, H_over_W, hour_sin,
                               J_scale=1200.0, a0=0.1, a1=0.6, a2=0.2):
    
    '''
    k_G = Q_G / Q_phys
    1 - k_G = Q_avail
    '''
    
    roof_frac = roof_frac * (1- perv_frac) #将屋顶比例转换为单元格中的比例
    imperv_frac = torch.clamp(1 - roof_frac - perv_frac, 0, 1) #不透水路面面积
    w_wall = torch.clamp(0.3 * H_over_W, 0, 0.4)               #墙面参与热惯性的权重
    w_floor = (perv_frac + imperv_frac) * (1 - w_wall)
    w_roof  = roof_frac * (1 - w_wall)
    w_sum = (w_roof + w_floor + w_wall).clamp_min(1e-6)
    w_roof, w_floor, w_wall = w_roof/w_sum, w_floor/w_sum, w_wall/w_sum
    
    # split floor weights by perv/imperv composition
    floor_perv_share = perv_frac / (perv_frac + imperv_frac + 1e-6)
    floor_imperv_share = 1 - floor_perv_share

    #构造thermal admittance热惯性/热惰性，sqrt(k·C) 大的材料，响应慢、能存更多热、日间吸热+夜间释热更强
    J_roof = torch.sqrt(torch.clamp(k_roof,1e-6) * torch.clamp(C_roof,1e-6))
    J_perv = torch.sqrt(torch.clamp(k_perv,1e-6) * torch.clamp(C_perv,1e-6))
    J_impr = torch.sqrt(torch.clamp(k_imperv,1e-6) * torch.clamp(C_imperv,1e-6))
    J_wall = torch.sqrt(torch.clamp(k_wall,1e-6) * torch.clamp(C_wall,1e-6))
    J_floor = floor_perv_share*J_perv + floor_imperv_share*J_impr
    J_eff  = w_roof*J_roof + w_floor*J_floor + w_wall*J_wall

    # Jn = (J_eff - J_eff.mean())/(J_eff.std()+1e-6)  # 归一化
    Jn = J_eff/J_scale
    if hour_sin is None:
        hour_sin = torch.zeros_like(Jn)
    k_G = torch.clamp(a0 + a1*torch.sigmoid(Jn) + a2*hour_sin, 0.0, 1.0)
    return k_G  # 储热占比的近似

def neutral_resistances(Va, zref, d, z0m, kappa=0.4, eps=1e-6):
    # 中性层近似：rah_N = ln((z-d)/z0h)/(kappa*u*_N)，用 z0h≈z0m/7 近似
    z0h = torch.clamp(z0m/7.0, 1e-4, None)
    ustar_N = kappa * Va / (torch.log((zref - d).clamp_min(1.0)/z0m + eps))
    rah_N = torch.log((zref - d).clamp_min(1.0)/z0h + eps) / (kappa * (ustar_N + eps))
    raw_N = rah_N  # 简化近似：水汽同量级
    return rah_N, raw_N

def resistance_multipliers(Va, zref, d, z0m):  # 简化：用中性近似的微扰得到 rah/raw，再给 κ≈1（先可用1，或给个风稳修正）
    # 简化：用中性近似的微扰得到 rah/raw，再给 κ≈1（先可用1，或给个风稳修正）
    rah_N, raw_N = neutral_resistances(Va, zref, d, z0m)
    kappa_h = torch.ones_like(rah_N)   # 起步：κ=1；若引入完整MO，改为 rah/rah_N
    kappa_w = torch.ones_like(raw_N)
    return rah_N, raw_N, kappa_h, kappa_w

def spatial_invariant_features(era5, surf, device=None):
    const = {
    "rho":       1.2,        # kg m-3 空气密度 ρ
    "Cp":        1004.0,     # J kg-1 K-1 空气定压比热 Cₚ
    "Lv":        2.5e6,      # J kg-1 水汽汽化潜热 Lᵥ
    "alpha_ref": 0.15,       # 无量纲 共享陆面的反射率
    "eps_ref":   0.95,       # 无量纲 共享陆面的发射率
    "T_base":    298.15,     # K (≈25°C)  或者 25.0 若你所有温度都用 °C ， 冷负荷基准温度
    "eta_AH":    3.0,        # W m-2 K-1  (人为热强度系数)
    "kappa":     0.4,        # 卡门常数
    "z_canyon":  20.0,       # m，峡谷风参考高度(举例)
}
    
    # 1) 统一把用到的变量从 xarray → torch
    u10   = _to_tensor(era5['u10'],   device=device)
    v10   = _to_tensor(era5['v10'],   device=device)
    t2m   = _to_tensor(era5['t2m'],   device=device)
    ssrd_hourly    = _to_tensor(era5['ssrd_hourly'],    device=device)
    strd_hourly    = _to_tensor(era5['strd_hourly'],    device=device)
    hour_sin = _to_tensor(era5.get('hour_sin', 0.0*era5['t2m']), device=device)  # 若没提供, 用0

    HT_ROOF    = _to_tensor(surf['HT_ROOF'],     device=device)
    WTLUNIT_ROOF = _to_tensor(surf['WTLUNIT_ROOF'], device=device)
    WTROAD_PERV = _to_tensor(surf['WTROAD_PERV'], device=device)
    CANYON_HWR  = _to_tensor(surf['CANYON_HWR'],  device=device)
    WIND_HGT_CANYON = _to_tensor(surf['WIND_HGT_CANYON'],  device=device)
    
    ALB_ROOF   = _to_tensor(surf['ALB_ROOF'],   device=device)
    ALB_PERROAD = _to_tensor(surf['ALB_PERROAD'], device=device)
    ALB_IMPROAD = _to_tensor(surf['ALB_IMPROAD'], device=device)
    ALB_WALL   = _to_tensor(surf['ALB_WALL'],   device=device)

    EM_ROOF   = _to_tensor(surf['EM_ROOF'],   device=device)
    EM_PERROAD = _to_tensor(surf['EM_PERROAD'], device=device)
    EM_IMPROAD = _to_tensor(surf['EM_IMPROAD'], device=device)
    EM_WALL   = _to_tensor(surf['EM_WALL'],   device=device)

    TK_ROOF   = _to_tensor(surf['TK_ROOF'],   device=device)
    CV_ROOF   = _to_tensor(surf['CV_ROOF'],   device=device)
    TK_IMPROAD = _to_tensor(surf['TK_IMPROAD'], device=device)
    CV_IMPROAD = _to_tensor(surf['CV_IMPROAD'], device=device)
    TK_WALL   = _to_tensor(surf['TK_WALL'],   device=device)
    CV_WALL   = _to_tensor(surf['CV_WALL'],   device=device)

    P_AC = _to_tensor(surf['P_AC'], device=device)

    # 2) 后面所有逻辑就可以直接用 torch 版变量了
    #    例如 effective_radiation / neutral_resistances_from_minimal / storage_share_from_inertia 等
    #    这里示意一下：

    # 2.1 合成 ERA5 dict (已经是tensor)
    ERA5= {
        'u10': u10, 'v10': v10,
        't2m': t2m,
        'ssrd_hourly': ssrd_hourly,   'strd_hourly': strd_hourly,
        'hour_sin': hour_sin,
    }

    S = {
        'HT_ROOF': HT_ROOF,
        'WTLUNIT_ROOF': WTLUNIT_ROOF,
        'WTROAD_PERV': WTROAD_PERV,
        'CANYON_HWR': CANYON_HWR,
        'WIND_HGT_CANYON': WIND_HGT_CANYON,
        'ALB_ROOF': ALB_ROOF,
        'ALB_PERROAD': ALB_PERROAD,
        'ALB_IMPROAD': ALB_IMPROAD,
        'ALB_WALL': ALB_WALL,
        'EM_ROOF': EM_ROOF,
        'EM_PERROAD': EM_PERROAD,
        'EM_IMPROAD': EM_IMPROAD,
        'EM_WALL': EM_WALL,
        'TK_ROOF': TK_ROOF, 'CV_ROOF': CV_ROOF,
        'TK_IMPROAD': TK_IMPROAD, 'CV_IMPROAD': CV_IMPROAD,
        'TK_WALL': TK_WALL, 'CV_WALL': CV_WALL,
        'P_AC': P_AC,
    }
    
    
    
    # 1) 有效辐射与 k_Q
    Q_ref, Q_phys, k_Q = effective_radiation(
        ERA5['ssrd_hourly'], ERA5['strd_hourly'],
        S['ALB_ROOF'], S['ALB_PERROAD'], S['ALB_IMPROAD'], S['ALB_WALL'],
        S['EM_ROOF'],   S['EM_PERROAD'],   S['EM_IMPROAD'],   S['EM_WALL'],
        S['WTLUNIT_ROOF'], S['WTROAD_PERV'], S['CANYON_HWR']
    )
    # 2) 储热占比 k_G（或替换为逐时G版本）  城市模式没有绿地所以将k_perv, C_perv等于k_imperv, C_imperv
    k_G = storage_share_from_inertia(
        S['TK_ROOF'], S['CV_ROOF'], S['TK_IMPROAD'], S['CV_IMPROAD'],
        S['TK_IMPROAD'], S['CV_IMPROAD'], S['TK_WALL'], S['CV_WALL'],
        S['WTLUNIT_ROOF'], S['WTROAD_PERV'], S['CANYON_HWR'],
        hour_sin=ERA5.get('hour_sin', None)
    )
    Q_avail = Q_phys * (1 - k_G)

    # 3) 人为热（AC）
    CDD = torch.clamp(ERA5['t2m'] - const['T_base'], min=0.0) #设定的“舒适基准温度”，比如 24°C 或 26°C。低于这个温度认为不需要制冷。
    Q_AH = const['eta_AH'] * S['P_AC'] * CDD #比例系数，把“CDD × 采用率”转成真实的单位面积人为显热通量（W/m²）。它隐含了建筑能耗效率、机组 COP、单位人口/面积的负荷等。
    Q_avail = Q_avail + Q_AH

    # 4) 阻力倍率 κ 与中性阻力
    Va = torch.sqrt(ERA5['u10']**2 + ERA5['v10']**2)
    lambda_p = torch.clamp(S['WTLUNIT_ROOF'], 0.0, 0.6)
    zref = S['WIND_HGT_CANYON']                                # 峡谷风高度
    d   = 0.67 * S['HT_ROOF']
    z0m = 0.1  * S['HT_ROOF'] * torch.sqrt(torch.clamp(lambda_p, 1e-3))
    rah_N, raw_N, kappa_h, kappa_w = resistance_multipliers(Va, zref, d, z0m)

    # 5) 标准化驱动，把“能量池 Q_avail”通过这些阻力转写成两个标准化梯度
    rho, Cp, Lv = const['rho'], const['Cp'], const['Lv']
    dtheta_star = (Q_avail / (rho*Cp)) * rah_N       #等效显热  
    dq_star     = (Q_avail / Lv)       * raw_N       #等效潜热

    #r0、T_scale、q_scale 可以根据物理经验/训练集的大致量
    r0_ref      = 10    # s/m
    T_ref = 5    # K
    q_ref = 0.01   # kg/kg
    rah_N_scale = rah_N / r0_ref
    raw_N_scale = rah_N_scale
    d_star_scale = dtheta_star/ T_ref
    q_star_scale = dq_star / q_ref
    
    
    # 拼接空间不变输入
    X = torch.stack([
        k_Q, k_G, rah_N_scale, raw_N_scale, d_star_scale, q_star_scale
    ], dim=-1)
    aux = {'rah_N': rah_N, 'raw_N': raw_N, 'kappa_h': kappa_h, 'kappa_w': kappa_w,
           'Q_ref': Q_ref, 'Q_phys': Q_phys, 'Q_avail': Q_avail, 'Q_AH': Q_AH}
    return X, aux
