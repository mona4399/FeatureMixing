import random
import torch

# Feature Mixing for 1D feature
num_mixing = 512
dim = 2048

v_emd = torch.rand(16, dim)
f_emd = torch.rand(16, dim)

dims_f1 = random.sample(range(dim), num_mixing)
dims_f2 = random.sample(range(dim), num_mixing)

v_swapped = v_emd.clone()
f_swapped = f_emd.clone()

v_swapped[:, dims_f1], f_swapped[:, dims_f2] = f_emd[:, dims_f2], v_emd[:, dims_f1]
feat_ood = torch.cat([v_swapped, f_swapped], dim=1)

print(feat_ood.shape)

# Feature Mixing for 2D feature
num_mixing = 16
dim = 32

camera_feat = torch.rand(4, dim, 256, 512)
lidar_feat = torch.rand(4, dim, 256, 512)

dims_f1 = random.sample(range(camera_feat.shape[1]), num_mixing)
dims_f2 = random.sample(range(lidar_feat.shape[1]), num_mixing)

camera_swapped = camera_feat.clone()
lidar_swapped = lidar_feat.clone()

camera_swapped[:, dims_f1, :, :], lidar_swapped[:, dims_f2, :, :] = lidar_feat[:, dims_f2, :, :], camera_feat[:, dims_f1, :, :]
feat_ood = torch.cat([camera_swapped, lidar_swapped], dim=1)

print(feat_ood.shape)