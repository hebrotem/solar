import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import copy
import math
import numpy as np
from typing import Optional, Dict, Tuple, Union, List, Type
from termcolor import cprint
from einops import rearrange
from pytorch3d.ops import sample_farthest_points, knn_points
from pytorch3d.transforms import quaternion_apply, quaternion_invert, quaternion_multiply, matrix_to_quaternion
from diffusion_policy.model.vision.contrastive_canonical_utils.vec_pointnet import VecPointNet, VN_Regressor
from diffusion_policy.model.vision.contrastive_canonical_utils.agg_encoder import AggEncoder
from diffusion_policy.model.vision.contrastive_canonical_utils.utils import construct_rotation_matrix, extract_z_rotation
from lightly.loss import NTXentLoss
from diffusion_policy.model.vision.contrastive_canonical_utils.utils import InHandEncoder


def pointcloud_augment(
    x: torch.Tensor,
    jitter_std: float = 0.05,
    drop_ratio: float = 0.1,
    insert_ratio: float = 0.1,
    crop_ratio: float = 0.1
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply SO(2) (z-axis) rotation, Gaussian jitter, dropout, insert, and optional spatial cropping to point cloud.

    Args:
        x: [B, N, 3] torch.Tensor, point cloud (z-up)
        jitter_std: std dev of Gaussian noise
        drop_ratio: ratio of points to randomly drop (zero-out)
        insert_ratio: ratio of points to randomly duplicate
        crop_ratio: ratio of spatial region to crop and set to 0 (e.g., 0.3)

    Returns:
        x_aug: [B, N, 3], augmented point cloud
        R: [B, 3, 3], applied SO(2) rotation matrix
    """
    B, N, _ = x.shape
    device = x.device

    # SO(2) rotation around z-axis
    angles = torch.rand(B, device=device) * np.pi  # Random angles in [0, pi/4]
    cos, sin = torch.cos(angles), torch.sin(angles)
    R = torch.stack([
        torch.stack([cos, -sin, torch.zeros_like(cos)], dim=-1),
        torch.stack([sin,  cos, torch.zeros_like(cos)], dim=-1),
        torch.stack([torch.zeros_like(cos), torch.zeros_like(cos), torch.ones_like(cos)], dim=-1)
    ], dim=-2)  # [B, 3, 3]
    x_rot = torch.bmm(x, R.transpose(1, 2))  # [B, N, 3]

    # Gaussian jitter
    x_jittered = x_rot + torch.randn_like(x_rot) * jitter_std

    # Random dropout
    keep_mask = (torch.rand(B, N, device=device) > drop_ratio).unsqueeze(-1).float()
    x_dropped = x_jittered * keep_mask

    # Spatial cropping
    if crop_ratio > 0.0:
        xyz_min, xyz_max = x_dropped.amin(dim=1, keepdim=True), x_dropped.amax(dim=1, keepdim=True)
        crop_center = xyz_min + (torch.rand_like(xyz_min) - 0.5) * (xyz_max - xyz_min)
        crop_size = (xyz_max - xyz_min) * crop_ratio
        lower, upper = crop_center - crop_size / 2, crop_center + crop_size / 2
        crop_mask = ~( (x_dropped >= lower) & (x_dropped <= upper) ).all(dim=-1).unsqueeze(-1)
        crop_mask = crop_mask.float()
        x_dropped *= crop_mask

    # Random insert
    insert_n = int(insert_ratio * N)
    insert_idx = torch.randint(0, N, (B, insert_n), device=device)
    inserted_points = torch.gather(x_dropped, 1, insert_idx.unsqueeze(-1).expand(-1, -1, 3))

    # Concatenate and crop back to N
    x_aug = torch.cat([x_dropped, inserted_points], dim=1)
    idx = torch.rand(B, x_aug.shape[1], device=device).argsort(dim=1)[:, :N].unsqueeze(-1).expand(-1, -1, 3)
    x_aug = torch.gather(x_aug, 1, idx)

    return x_aug, R

class Group(nn.Module):
    def __init__(self, num_group, group_size):
        super().__init__()
        self.num_group = num_group
        self.group_size = group_size

    def forward(self, points):  # xyz: [B, N, 3]
        B, N, _ = points.shape
        # 1. 采样 G 个中心点
        center, _ = sample_farthest_points(points, K=self.num_group)  # center: [B, G, 6]

        # 2. 用 knn 查找每个中心点的 K 个邻居
        idx = knn_points(center, points, K=self.group_size, return_nn=False).idx  # [B, G, K]

        # Index points
        idx_base = torch.arange(0, B, device=points.device).view(-1, 1, 1) * N # [B, 1, 1]
        idx = idx + idx_base
        idx = idx.view(-1)
        neighborhood = points.view(B * N, -1)[idx, :]
        neighborhood = neighborhood.view(B, self.num_group, self.group_size, 3).contiguous()    # [B, G, K, 3]

        neighborhood = neighborhood - center.unsqueeze(2)

        # grouped = center + neighborhood.mean(dim=2)

        return neighborhood, center

def create_mlp(
        input_dim: int,
        output_dim: int,
        net_arch: List[int],
        activation_fn: Type[nn.Module] = nn.ReLU,
        squash_output: bool = False,
) -> List[nn.Module]:
    """
    Create a multi layer perceptron (MLP), which is
    a collection of fully-connected layers each followed by an activation function.
    :param input_dim: Dimension of the input vector
    :param output_dim:
    :param net_arch: Architecture of the neural net
        It represents the number of units per layer.
        The length of this list is the number of layers.
    :param activation_fn: The activation function
        to use after each layer.
    :param squash_output: Whether to squash the output using a Tanh
        activation function
    :return:
    """

    if len(net_arch) > 0:
        modules = [nn.Linear(input_dim, net_arch[0]), activation_fn()]
    else:
        modules = []

    for idx in range(len(net_arch) - 1):
        modules.append(nn.Linear(net_arch[idx], net_arch[idx + 1]))
        modules.append(activation_fn())

    if output_dim > 0:
        last_layer_dim = net_arch[-1] if len(net_arch) > 0 else input_dim
        modules.append(nn.Linear(last_layer_dim, output_dim))
    if squash_output:
        modules.append(nn.Tanh())
    return modules

class ContrastiveCanonicalEncoder(nn.Module):
    def __init__(self, 
                 observation_space: Dict,
                 canonical_encoder_cfg: Optional[Dict],
                 out_channel=256,
                 state_mlp_size=(64, 64),
                 state_mlp_activation_fn=nn.ReLU,
                 use_pc_color=False,
                 pointnet_type='cp_so2',
                 state_keys=['robot_eef_pos', 'robot_eef_quat'],
                 point_cloud_key='point_cloud_0',
                 rgb_image_key='usb_image',
                 ):
        super().__init__()
        self.state_keys = state_keys
        self.point_cloud_key = point_cloud_key
        self.rgb_image_key = rgb_image_key

        self.point_cloud_shape = observation_space[self.point_cloud_key]
        self.state_size = sum([observation_space[key][0] for key in self.state_keys])

        cprint(f"[CanonicalEncoder] point cloud shape: {self.point_cloud_shape}", "yellow")
        cprint(f"[CanonicalEncoder] state shape: {self.state_size}", "yellow")

        self.use_pc_color = use_pc_color
        self.pointnet_type = pointnet_type
        self.obs_dim = out_channel

        self.num_points = canonical_encoder_cfg.num_points
        self.k = canonical_encoder_cfg.neighbor_num
        self.rot_hidden_dim = canonical_encoder_cfg.rot_hidden_dim
        self.rot_layers = canonical_encoder_cfg.rot_layers

        self.ntxent_loss = NTXentLoss(temperature=0.1)

        self.num_group = 256
        self.group_size = 8
        self.obs_dim = 64

        if pointnet_type == "cp_so2" or pointnet_type == "cp_so3":
            self.group_divider = Group(self.num_group, self.group_size)
            self.enhancer = nn.Sequential(
                nn.Linear(3, 64),
                nn.LayerNorm(64),
                nn.ReLU(),
                nn.Linear(64, 1),
            )
            self.xyz_extractor = AggEncoder(in_channels=3, hidden_dim=self.obs_dim, k=self.k)
            self.equiv_extractor = VecPointNet(h_dim=self.rot_hidden_dim, c_dim=self.rot_hidden_dim, num_layers=self.rot_layers, knn=self.k)
            self.rot_predictor = VN_Regressor(pc_feat_dim=self.rot_hidden_dim)
            self.rgb_encoder = InHandEncoder(out_size=self.obs_dim)
        else:
            raise NotImplementedError(f"pointnet_type: {pointnet_type}")

        if len(state_mlp_size) == 0:
            raise RuntimeError(f"State mlp size is empty")
        elif len(state_mlp_size) == 1:
            net_arch = []
        else:
            net_arch = state_mlp_size[:-1]
        state_dim = state_mlp_size[-1]

        self.n_output_channels = state_dim
        self.n_output_channels += self.obs_dim
        if self.rgb_image_key:
            self.n_output_channels += self.obs_dim

        self.state_mlp = nn.Sequential(*create_mlp(self.state_size, state_dim, net_arch, state_mlp_activation_fn))

        cprint(f"[CanonicalEncoder] output dim: {self.n_output_channels}", "red")

    def forward(self, observations: Dict) -> torch.Tensor:
        # extract state
        state_pos = observations[self.state_keys[0]]  # [BTo, 3]
        state_quat = observations[self.state_keys[1]]  # [BTo, 4]  ijkw
        state_quat = state_quat[:, [3, 0, 1, 2]]  # [BTo, 4]  wijk

        # extract pointcloud
        points = observations[self.point_cloud_key]  # [B*To, N, 6]
        points_xyz = points[..., :3]    # [BTo, N, 3]
        points_center_1 = torch.mean(points_xyz, dim=1, keepdim=True)  # [BTo, 1, 3]
        input_pcl = points_xyz - points_center_1  # [BTo, N, 3]

        neighborhood, center = self.group_divider(input_pcl)  # [BTo, G, K, 6]  xyzrgb
        weights = self.enhancer(neighborhood)  # [BTo, G, K, 1]
        weights = F.softmax(weights, dim=2)
        input_pcl_enhanced = center + (neighborhood * weights).mean(dim=2)  # [BTo, G, 6]  xyzrgb

        points_center_2 = torch.mean(input_pcl_enhanced, dim=1, keepdim=True)  # [BTo, 1, 3]
        input_pcl_enhanced = input_pcl_enhanced - points_center_2  # [BTo, N, 3]

        points_center = points_center_1 + points_center_2  # [BTo, 1, 3]

        # 2. Using SO3-equivariant Network to predict rotation
        equiv_feat = self.equiv_extractor(input_pcl_enhanced)  # [B, D, 3], [B, D, 3, N]
        v1, v2 = self.rot_predictor(equiv_feat)
        rot_mat = construct_rotation_matrix(v1, v2)  # [B, 3, 3]  SO3

        if self.pointnet_type == "cp_so2":
            est_rot = extract_z_rotation(rot_mat)  # [BTo, 3, 3]  SO2
        elif self.pointnet_type == "cp_so3":
            est_rot = rot_mat  # [BTo, 3, 3]  SO3
        else:   
            raise NotImplementedError(f"pointnet_type: {self.pointnet_type}")
        
        # Use quaternion to represent the rotation
        est_quat = matrix_to_quaternion(est_rot)    # [BTo, 4]  wijk
        est_quat_inv = quaternion_invert(est_quat)      # [BTo, 4]  wijk

        # 3. SE3-inverse for state
        state_pos = state_pos - points_center.squeeze(1)  # [BTo, 3]
        state_pos = quaternion_apply(est_quat_inv, state_pos)   # [BTo, 3]
        state_quat = quaternion_multiply(est_quat_inv, state_quat)  # [BTo, 4]  wijk

        # 4. SO3-inverse for point cloud
        rot_input_pcl_enhanced = torch.matmul(input_pcl_enhanced, est_rot)

        # 5. Extract features for observations
        state = torch.cat([state_pos, state_quat], dim=-1)   # [BTo, Ds]
        state_feat = self.state_mlp(state)  # [BTo, state_dim]

        xyz_feat = self.xyz_extractor(rot_input_pcl_enhanced)  # [BTo, obs_dim]

        if self.rgb_image_key:
            img = observations[self.rgb_image_key]  # [BTo, 3, H, W]
            img_resized = F.interpolate(img, size=(224, 224), mode='bilinear', align_corners=False)
            img_feat = self.rgb_encoder(img_resized)

            final_feat = torch.cat([xyz_feat, img_feat, state_feat], dim=-1)  # [BTo, self.n_output_channels]
        else:
            final_feat = torch.cat([xyz_feat, state_feat], dim=-1)

        ret = {}
        ret['final_feat'] = final_feat
        ret['points_center'] = points_center
        ret['est_quat'] = est_quat

        pcl_aug, R_aug = pointcloud_augment(input_pcl_enhanced, jitter_std=0.05, drop_ratio=0.1, insert_ratio=0.1, crop_ratio=0.1)  # [BTo, N, 3], [BTo, 3, 3]

        equiv_feat_aug = self.equiv_extractor(pcl_aug)
        equiv_feat_rot = torch.matmul(equiv_feat, R_aug.transpose(1, 2))  # [BTo, 32, 3], [BTo, 64]

        inv_feat_aug = equiv_feat_aug.norm(dim=-1)  # [BTo, 64]
        inv_feat_rot = equiv_feat_rot.norm(dim=-1)
        inv_feat_aug = F.normalize(inv_feat_aug, dim=-1)
        inv_feat_rot = F.normalize(inv_feat_rot, dim=-1)
        ret['contrastive_loss'] = self.ntxent_loss(inv_feat_aug, inv_feat_rot)  # [BTo]

        return ret

    def output_shape(self):
        return self.n_output_channels