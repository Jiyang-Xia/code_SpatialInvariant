from UCformer import TransformerClimateModel
from Dataloader import get_dataloader
from utilis import set_seed, denormalize_tensor
import torch
import torch.optim as optim
from torch import nn
import torch.nn.init as init
import torch.nn.functional as F
from torch.utils.data.sampler import SubsetRandomSampler
import time

save_path = "/home/jiyang/P5_SpatialInvariant/checkpoint/ucformer_spinvariant.pth"


train_list = ['MOD-PM-00348', 'MOD-PM-00426', 'MOD-PM-00429', 'MOD-PM-00433','MOD-PM-00458', 'MOD-PM-00460', 'MOD-PM-00464', 'MOD-PM-00435', 'MOD-PM-00457']
# validation_list = []
test_list = ['MOD-00039', 'MOD-PM-00432', 'MOD-PM-00434']

mappinglistpath = '/home/jiyang/P5_SpatialInvariant/data/ProcessData/lcs_wrf_mappinglist.csv'
era5path = '/home/jiyang/P5_SpatialInvariant/data/era2d_LR_merged.nc'
meshpath = '/home/jiyang/P5_SpatialInvariant/data/mcr_target_grid.nc'
surfpath = '/home/jiyang/P5_SpatialInvariant/data/U-surf_GM_fillna.nc'

# model hyperparameters
q_dim = 8
kv_dim = 12
heads = 3
dim_head = 32
d_model = heads * dim_head
dropout = 0.1
ffn_hidden = 512
num_layers = 5
output_dim = 1
lr = 0.001
bs = 1
num_epochs = 100
set_seed(41)


train_loader, test_loader, min_target_train, max_target_train = get_dataloader(train_list, test_list, mappinglistpath, meshpath, era5path, surfpath, bs)
model = TransformerClimateModel(q_dim, kv_dim, output_dim, d_model, heads, dim_head, num_layers, ffn_hidden, dropout)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=lr)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.9, patience=10)
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
model.to(device)
best_val_loss = float("inf")

epoch_losses_tr = []
epoch_losses_val = []

min_target_train = min_target_train.to(device)
max_target_train = max_target_train.to(device)
for epoch in range(num_epochs):
    # ====== Train ======
    model.train()
    running_loss = 0.0
    target_loss = 0.0

    for spatial, temporal, surf, mete, target in train_loader:
        targets = target.to(device)
        mete_inputs = mete.to(device)
        # print(spatial.shape)
        # print(temporal.shape)
        
        # print(surf.shape)
        # print(mete.shape)
        # break
        surfst_inputs = torch.cat([surf, spatial, temporal], dim=-1).to(device)

        optimizer.zero_grad()

        tsa = model(mete_inputs, surfst_inputs)

        loss = criterion(tsa, targets)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        bs = targets.size(0)
        running_loss += loss.item() * bs


    epoch_loss_tr = running_loss / len(train_loader.dataset)
    epoch_losses_tr.append(epoch_loss_tr)

    print(f"Epoch [{epoch+1}/{num_epochs}] Train Total: {epoch_loss_tr:.4f}")

    # ====== Validate ======
    model.eval()
    val_running_loss = 0.0
    val_TSA_loss = 0.0

    with torch.no_grad():
        for spatial, temporal, surf, mete, target in test_loader:
            targets = target.to(device)
            mete_inputs = mete.to(device)
            surfst_inputs = torch.cat([surf, spatial, temporal], dim=-1).to(device)

            tsa = model(mete_inputs, surfst_inputs)
            tsa_tf = tsa.view(-1, 1)
            targets_tf = targets.view(-1, 1)
            
            t2m_re = denormalize_tensor(tsa_tf, min_target_train, max_target_train)
            target_re = denormalize_tensor(targets_tf, min_target_train, max_target_train)
            
            vloss = criterion(t2m_re, target_re)

            bs = targets.size(0)
            val_running_loss += vloss.item() * bs

    epoch_loss_val = val_running_loss / len(test_loader.dataset)
    epoch_losses_val.append(epoch_loss_val)

    print(f"Epoch [{epoch+1}/{num_epochs}] Valid Total: {epoch_loss_val:.4f}")


    if hasattr(scheduler, "step") and scheduler.__class__.__name__.lower().startswith("reducelronplateau"):
        scheduler.step(epoch_loss_val)
    else:
        scheduler.step()

    # ====== Save best on validation ======
    if epoch_loss_val < best_val_loss:
        best_val_loss = epoch_loss_val
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_loss': best_val_loss
        }, save_path) 
        print(f"✓ New best model saved at epoch {epoch+1} with val_loss {best_val_loss:.4f}")

# # ====== Save last model ======
# torch.save({
#     'epoch': num_epochs,
#     'model_state_dict': model.state_dict(),
#     'optimizer_state_dict': optimizer.state_dict(),
#     'best_val_loss': best_val_loss
# }, save_path)  # 例如: args.save_dir/last_model.pt

print(f"***** Training finished. Best checkpoints saved. ***** with val_loss {best_val_loss:.4f}")