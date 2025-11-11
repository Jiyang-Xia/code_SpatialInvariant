import numpy as np
import xarray as xr
import torch
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from SurfFuser import spatial_invariant_features
from fourier_encode import fourier_encode

@staticmethod
def compute_min_max(tensor):
    min_vals = tensor.amin(dim=(0))
    max_vals = tensor.amax(dim=(0))
    return min_vals, max_vals

@staticmethod
def normalize_tensor(tensor, min_vals, max_vals, eps=1e-6):
    return (tensor - min_vals) / (max_vals - min_vals + eps)

def get_data_tensor(train_list: list, test_list: list, mappinglistpath, meshpath, era5path, surfpath):
    mappinglist = pd.read_csv(mappinglistpath)
    era5 = xr.open_dataset(era5path)
    mesh = xr.load_dataset(meshpath)
    u_surf = xr.open_dataset(surfpath)
    #对齐
    target_lat, target_lon = mesh["lat"], mesh["lon"]
    era5 = era5.sortby(["latitude", "longitude"]).rename({"latitude": "lat", "longitude": "lon"})
    era5_on_wrf = era5.interp(lat=target_lat, lon=target_lon, method="linear")
    era2d_hr = era5_on_wrf.isel(x=slice(10, 74), y=slice(68, 132))

    u_surf_mcr = u_surf.assign_coords(
        lon=((u_surf.lon + 180) % 360) - 180
    )
    u_surf_mcr = u_surf_mcr.sortby(["lat", "lon"])
    u_surf_on_wrf = u_surf_mcr.interp(lat=target_lat, lon=target_lon, method="linear")
    u_surf_on_wrf = u_surf_on_wrf.isel(x=slice(10, 74), y=slice(68, 132))
    
    train_tensor = torch.tensor([])
    test_tensor = torch.tensor([])
    
    for tra in train_list:
        df = pd.read_csv(f'/home/jiyang/P5_SpatialInvariant/data/adjusted_sensor_data/{tra}.csv')
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        start = pd.Timestamp('2022-07-15')
        end = pd.Timestamp('2022-07-20 23:00:00')
        df_sel = df[(df['timestamp'] >= start) & (df['timestamp'] <= end)]
        j = mappinglist.loc[mappinglist['name'] == tra, 'j'].values[0]
        i = mappinglist.loc[mappinglist['name'] == tra, 'i'].values[0]
        #meterology info
        target = df_sel['temp_hourly_avg_corrected'] + 273.15 - era2d_hr['t2m'][:, j, i] # 144
        era5_sel = era2d_hr.isel(y=j, x=i)    # 144
        #surf info
        surf_sel = u_surf_on_wrf.isel(y=j, x=i) # 1
        # static info
        lat = era5_sel['lat'].values.item() # 1
        lon = era5_sel['lon'].values.item() # 1
        hours = era5_sel.coords['valid_time'].dt.hour.astype("float32")  # [time]  注意这里是utc时间，在其他城市时需要转换为local time
        localt = 2 * np.pi * (hours / 24.0)
        hour_sin = np.sin(localt)
        hour_cos = np.cos(localt)
        era5_sel['hour_sin'] = hour_sin
        # repeat and concat
        lat_train = torch.tensor(lat, dtype=torch.float32).view(-1,1) # shape [lens, dim]
        lon_train = torch.tensor(lon, dtype=torch.float32).view(-1,1) # shape [lens, dim]
        # surf_tf = torch.tensor(surf_sel.to_array().values, dtype=torch.float32).unsqueeze(0)   #shape [lens, dim] [14, 1]
        lat_train = lat_train.repeat(144, 1)   # shape [lens, dim] [144, 1]
        lon_train = lon_train.repeat(144, 1)  # shape [lens, dim] [144, 1]
        # surf_tf = surf_tf.repeat(144, 1)     # shape [lens, dim] [144, 14]
        surf_invariant, _ = spatial_invariant_features(era5_sel, surf_sel)
        hour_sin_tf = torch.tensor(hour_sin.values, dtype=torch.float32).view(144, -1)  # shape [lens, dim] [144, 1]
        hour_cos_tf = torch.tensor(hour_cos.values, dtype=torch.float32).view(144, -1) 
        era5_tf = torch.tensor(era5_sel.to_array().values, dtype=torch.float32).view(144, -1)  # shape [lens, dim] [144, 8]
        target_train = torch.tensor(target.values, dtype=torch.float32).view(144, -1)    # shape [lens, dim] [144, 1]
        train_tf = torch.cat([lat_train, lon_train, hour_sin_tf, hour_cos_tf, surf_invariant, era5_tf, target_train], dim=1)
        train_tensor = torch.cat([train_tensor, train_tf], dim=0)   # # shape [lens, dim] [1296, 25]
        
        
    for tes in test_list:
        df_tes = pd.read_csv(f'/home/jiyang/P5_SpatialInvariant/data/adjusted_sensor_data/{tes}.csv')
        df_tes['timestamp'] = pd.to_datetime(df_tes['timestamp'])
        start = pd.Timestamp('2022-07-15')
        end = pd.Timestamp('2022-07-20 23:00:00')
        df_tes_sel = df_tes[(df_tes['timestamp'] >= start) & (df_tes['timestamp'] <= end)]
        j = mappinglist.loc[mappinglist['name'] == tes, 'j'].values[0]
        i = mappinglist.loc[mappinglist['name'] == tes, 'i'].values[0]
        #meterology info
        target = df_tes_sel['temp_hourly_avg_corrected'] + 273.15 - era2d_hr['t2m'][:, j, i] # 144
        era5_sel = era2d_hr.isel(y=j, x=i)    # 144
        #surf info
        surf_sel = u_surf_on_wrf.isel(y=j, x=i) # 1
        # static info
        lat = era5_sel['lat'].values.item() # 1
        lon = era5_sel['lon'].values.item() # 1
        hours = era5_sel.coords['valid_time'].dt.hour.astype("float32")  # [time]
        localt = 2 * np.pi * (hours / 24.0)
        hour_sin = np.sin(localt)
        hour_cos = np.cos(localt)
        era5_sel['hour_sin'] = hour_sin
        # repeat and concat
        lat_test = torch.tensor(lat, dtype=torch.float32).view(-1,1) # shape [lens, dim]
        lon_test = torch.tensor(lon, dtype=torch.float32).view(-1,1) # shape [lens, dim]
        # surf_tf = torch.tensor(surf_sel.to_array().values, dtype=torch.float32).unsqueeze(0)   #shape [lens, dim] [14, 1]
        lat_test = lat_test.repeat(144, 1)   # shape [lens, dim] [144, 1]
        lon_test = lon_test.repeat(144, 1)  # shape [lens, dim] [144, 1]
        # surf_tf = surf_tf.repeat(144, 1)     # shape [lens, dim] [144, 14]
        surf_invariant, _ = spatial_invariant_features(era5_sel, surf_sel)
        hour_sin_tf = torch.tensor(hour_sin.values, dtype=torch.float32).view(144, -1)  # shape [lens, dim] [144, 1]
        hour_cos_tf = torch.tensor(hour_cos.values, dtype=torch.float32).view(144, -1) 
        era5_tf = torch.tensor(era5_sel.to_array().values, dtype=torch.float32).view(144, -1)  # shape [lens, dim] [144, 8]
        target_test = torch.tensor(target.values, dtype=torch.float32).view(144, -1)    # shape [lens, dim] [144, 1]
        test_tf = torch.cat([lat_test, lon_test, hour_sin_tf, hour_cos_tf, surf_invariant, era5_tf, target_test], dim=1)
        test_tensor = torch.cat([test_tensor, test_tf], dim=0)   # # shape [lens, dim] [1296, 25]
        
    return train_tensor, test_tensor


def get_dataloader(train_list: list, test_list: list, mappinglistpath, meshpath, era5path, surfpath, bs: int):
    train_tensor, test_tensor = get_data_tensor(train_list, test_list, mappinglistpath, meshpath, era5path, surfpath)
    # 傅立叶编码
    train_spatial_info = fourier_encode(train_tensor[:, 0:2], num_bands=1, max_freq=5.0)  # [N, D]
    train_spatial = train_spatial_info.reshape(-1,4,train_spatial_info.shape[1])
    train_temporal_info = train_tensor[:, 2:4]
    train_temporal = train_temporal_info.reshape(-1,4,train_temporal_info.shape[1])
    train_surf_info = train_tensor[:, 4:10]
    train_mete_info = train_tensor[:, 10:-2]
    train_target_info = train_tensor[:, -1:]

    test_spatial_info = fourier_encode(test_tensor[:, 0:2], num_bands=1, max_freq=5.0)  # [N, D]
    test_spatial = test_spatial_info.reshape(-1,4,train_spatial_info.shape[1])
    test_temporal_info = test_tensor[:, 2:4]
    test_temporal = test_temporal_info.reshape(-1,4,train_temporal_info.shape[1])
    test_surf_info = test_tensor[:, 4:10]
    test_mete_info = test_tensor[:, 10:-2]
    test_target_info = test_tensor[:, -1:]
    
    min_surf_train, max_surf_train = compute_min_max(train_surf_info)
    min_mete_train, max_mete_train = compute_min_max(train_mete_info)
    min_target_train, max_target_train = compute_min_max(train_target_info)

    surf_train = normalize_tensor(train_surf_info, min_surf_train, max_surf_train).reshape(-1,4,train_surf_info.shape[1])  #[1296, 6]
    surf_test = normalize_tensor(test_surf_info, min_surf_train, max_surf_train).reshape(-1,4,test_surf_info.shape[1]) 
    mete_train = normalize_tensor(train_mete_info, min_mete_train, max_mete_train).reshape(-1,4,train_mete_info.shape[1]) 
    mete_test = normalize_tensor(test_mete_info, min_mete_train, max_mete_train).reshape(-1,4,test_mete_info.shape[1]) 
    target_train = normalize_tensor(train_target_info, min_target_train, max_target_train).reshape(-1,4,train_target_info.shape[1])
    target_test = normalize_tensor(test_target_info, min_target_train, max_target_train).reshape(-1,4,test_target_info.shape[1])
    
    train_dataset = TensorDataset(train_spatial, train_temporal, surf_train, mete_train, target_train) #dim=4（空间）+2（时间）+6（表面）+8（气象）+1（目标）
    test_dataset = TensorDataset(test_spatial, test_temporal, surf_test, mete_test, target_test)

    train_loader = DataLoader(train_dataset, batch_size=bs, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=bs, shuffle=False)
    
    return train_loader, test_loader, min_target_train, max_target_train