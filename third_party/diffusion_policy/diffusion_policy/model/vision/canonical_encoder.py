import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import copy
import math
from typing import Optional, Dict, Tuple, Union, List, Type
from termcolor import cprint
from einops import rearrange
from pytorch3d.transforms import quaternion_apply, quaternion_invert, quaternion_multiply
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_quaternion, quaternion_to_matrix, so3_exp_map
from diffusion_policy.model.vision.vec_pointnet import VecPointNet, VN_Regressor
from diffusion_policy.model.common.rotation_transformer import RotationTransformer
from diffusion_policy.model.vision.pointMLP import PointMLPEncoder
from pytorch3d.transforms import random_rotations, random_quaternions
from pytorch3d.ops import sample_farthest_points, knn_gather, knn_points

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

class PointNetEncoderXYZRGB(nn.Module):
    """Encoder for Pointcloud
    """

    def __init__(self,
                 in_channels: int,
                 out_channels: int=1024,
                 use_layernorm: bool=False,
                 final_norm: str='none',
                 use_projection: bool=True,
                 **kwargs
                 ):
        """_summary_
        Args:
            in_channels (int): feature size of input (3 or 6)
            input_transform (bool, optional): whether to use transformation for coordinates. Defaults to True.
            feature_transform (bool, optional): whether to use transformation for features. Defaults to True.
            is_seg (bool, optional): for segmentation or classification. Defaults to False.
        """
        super().__init__()
        block_channel = [64, 128, 256, 512]
        cprint("pointnet use_layernorm: {}".format(use_layernorm), 'cyan')
        cprint("pointnet use_final_norm: {}".format(final_norm), 'cyan')


        self.mlp = nn.Sequential(
            nn.Linear(in_channels, block_channel[0]),
            nn.LayerNorm(block_channel[0]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(block_channel[0], block_channel[1]),
            nn.LayerNorm(block_channel[1]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(block_channel[1], block_channel[2]),
            nn.LayerNorm(block_channel[2]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(block_channel[2], block_channel[3]),
        )

        if final_norm == 'layernorm':
            self.final_projection = nn.Sequential(
                nn.Linear(block_channel[-1], out_channels),
                nn.LayerNorm(out_channels)
            )
        elif final_norm == 'none':
            self.final_projection = nn.Linear(block_channel[-1], out_channels)
        else:
            raise NotImplementedError(f"final_norm: {final_norm}")
    

    def forward(self, x):

        x = self.mlp(x)  # [B, N, 512]

        x = torch.max(x, 1)[0]  # [B, 64]

        x = self.final_projection(x)  # [B, 64]

        return x

class CanonicalEncoder(nn.Module):
    def __init__(self, 
                 observation_space: Dict, 
                 out_channel=64,
                 state_mlp_size=(64, 64),
                 state_mlp_activation_fn=nn.ReLU,
                 state_size=7,
                 num_points=512
                 ):
        super().__init__()
        self.point_cloud_key = 'point_cloud_0'
        self.n_output_channels = out_channel

        self.point_cloud_shape = observation_space[self.point_cloud_key]
        self.state_size = state_size

        cprint(f"[DP3Encoder] point cloud shape: {self.point_cloud_shape}", "yellow")
        cprint(f"[DP3Encoder] state shape: {self.state_size}", "yellow")

        self.num_points = num_points
        self.hidden_dim = 64
        self.k=10

        self.extractor = PointMLPEncoder(points=self.num_points, hidden_dim=self.hidden_dim, k=self.k)
        self.rot_extractor = VecPointNet(h_dim=48, c_dim=48, num_layers=4, knn=self.k)
        self.rot_predictor = VN_Regressor(pc_feat_dim=48)

        if len(state_mlp_size) == 0:
            raise RuntimeError(f"State mlp size is empty")
        elif len(state_mlp_size) == 1:
            net_arch = []
        else:
            net_arch = state_mlp_size[:-1]
        output_dim = state_mlp_size[-1]

        self.n_output_channels += output_dim
        self.state_mlp = nn.Sequential(*create_mlp(self.state_size, output_dim, net_arch, state_mlp_activation_fn))

        cprint(f"[DP3Encoder] output dim: {self.n_output_channels}", "red")
    
    def construct_rotation_matrix(self, v1, v2):
        # Step 1: Normalize the first vector
        v1_norm = torch.nn.functional.normalize(v1, dim=-1)  # [BTo, 3]

        # Step 2: Orthogonalize and normalize the second vector
        v2_proj = torch.sum(v2 * v1_norm, dim=-1, keepdim=True) * v1_norm  # 投影到 v1 的分量
        v2_orthogonal = v2 - v2_proj  # 去掉投影部分
        v2_norm = torch.nn.functional.normalize(v2_orthogonal, dim=-1)  # 归一化 [BTo, 3]

        # Step 3: Compute the third vector using cross product
        v3 = torch.cross(v1_norm, v2_norm, dim=-1)  # [BTo, 3]

        # Step 4: Stack vectors to form the rotation matrix
        R = torch.stack([v1_norm, v2_norm, v3], dim=-1)  # [BTo, 3, 3], left, col

        return R
    
    def extract_z_rotation_batch(self, R_batch):
        """
        从批量 3D 旋转矩阵中提取 Z 轴旋转分量并构造新的旋转矩阵 R_z
        :param R_batch: (B, 3, 3) 旋转矩阵 batch (PyTorch Tensor)
        :return: (B, 3, 3) 仅包含 Z 轴旋转的旋转矩阵 batch
        """
        # 提取 Z 轴旋转角度 (yaw)，使用批量计算
        theta = torch.atan2(R_batch[:, 1, 0], R_batch[:, 0, 0])  # (B,)

        # 计算 cos 和 sin
        cos_theta = torch.cos(theta)
        sin_theta = torch.sin(theta)

        # 构造新的 Z 轴旋转矩阵 (B, 3, 3)
        R_z = torch.zeros_like(R_batch)
        R_z[:, 0, 0] = cos_theta
        R_z[:, 0, 1] = -sin_theta
        R_z[:, 1, 0] = sin_theta
        R_z[:, 1, 1] = cos_theta
        R_z[:, 2, 2] = 1

        return R_z

    def forward(self, observations: Dict):
        points = observations[self.point_cloud_key]  # [B*To, N, 3]
        # sampling
        points, sampled_indices = sample_farthest_points(points, K=self.num_points)  # [BTo, num_samples, 6]
        points_xyz = points[..., :3]
        BTo, N = points.shape[:2]
        device = points.device
        To=2

        # extract state
        state_pos = observations['robot_eef_pos']  # [BTo, 3]
        state_quat = observations['robot_eef_quat']  # [BTo, 4]  ijkw
        state_quat = state_quat / (torch.norm(state_quat, dim=-1, keepdim=True) + 1e-9)
        state_quat = state_quat[:, [3, 0, 1, 2]]  # [BTo, 4]  wijk

        points_center = torch.mean(points_xyz, dim=1, keepdim=True)  # [BTo, 1, 3]
        input_pcl = points_xyz - points_center  # [BTo, N, 3]

        equiv_feat, _ = self.rot_extractor(input_pcl.transpose(1, 2))  # [B, 32, 3], [B, 32, 3, N]
        v1, v2 = self.rot_predictor(equiv_feat)  # [BTo, 2, 3]
        est_rot = self.construct_rotation_matrix(v1, v2)  # [B, 3, 3]
        est_rot_z = self.extract_z_rotation_batch(est_rot)
        est_quat = matrix_to_quaternion(est_rot_z)  # [B, 4]
        est_quat_inv = quaternion_invert(est_quat)

        # se3-inverse point cloud
        input_pcl_flat = input_pcl.reshape(-1, 3)
        rot_input_pcl = quaternion_apply(est_quat_inv.repeat_interleave(N, dim=0), input_pcl_flat)
        rot_input_pcl = rot_input_pcl.reshape(BTo, N, 3)

        # se3-inverse state
        state_pos = state_pos - points_center.squeeze(1)  # [BTo, 3]
        state_pos = quaternion_apply(est_quat_inv, state_pos)
        state_quat = quaternion_multiply(est_quat_inv, state_quat)

        # compute feature
        state = torch.cat([state_pos, state_quat], dim=-1)
        state_feat = self.state_mlp(state)  # [BTo, 64]

        pn_feat = self.extractor(rot_input_pcl)  # [BTo, N, 512]

        final_feat = torch.cat([pn_feat, state_feat], dim=-1)  # [BTo, out_channels]


        ret = {}
        ret['final_feat'] = final_feat
        ret['est_quat'] = est_quat

        return ret


    def output_shape(self):
        return 64 + self.hidden_dim