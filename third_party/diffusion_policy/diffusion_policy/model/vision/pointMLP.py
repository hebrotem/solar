import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import einsum
from einops import rearrange, repeat
from pytorch3d.ops import sample_farthest_points

def get_activation(activation):
    if activation.lower() == 'gelu':
        return nn.GELU()
    elif activation.lower() == 'rrelu':
        return nn.RReLU(inplace=True)
    elif activation.lower() == 'selu':
        return nn.SELU(inplace=True)
    elif activation.lower() == 'silu':
        return nn.SiLU(inplace=True)
    elif activation.lower() == 'hardswish':
        return nn.Hardswish(inplace=True)
    elif activation.lower() == 'leakyrelu':
        return nn.LeakyReLU(inplace=True)
    elif activation.lower() == 'leakyrelu0.2':
        return nn.LeakyReLU(negative_slope=0.2, inplace=True)
    else:
        return nn.ReLU(inplace=True)

class LinearLNReLU1D(nn.Module):
    def __init__(self, in_channels, out_channels, bias=True, activation='relu'):
        super(LinearLNReLU1D, self).__init__()
        self.act = get_activation(activation)
        self.net = nn.Sequential(
            nn.Linear(in_channels, out_channels, bias=bias),
            nn.LayerNorm(out_channels),
            self.act
        )

    def forward(self, x):
        """
        x: [B, N, C]
        """
        x = self.net(x)
        return x  # [B, N, C]

class LinearLNReLURes1D(nn.Module):
    def __init__(self, channel, res_expansion=1.0, bias=True, activation='relu'):
        super(LinearLNReLURes1D, self).__init__()
        self.act = get_activation(activation)
        expanded_channel = int(channel * res_expansion)
        self.net = nn.Sequential(
            nn.Linear(channel, expanded_channel, bias=bias),
            nn.LayerNorm(expanded_channel),
            self.act,
            nn.Linear(expanded_channel, channel, bias=bias),
            nn.LayerNorm(channel)
        )

    def forward(self, x):
        """
        x: [B, N, C]
        """
        return self.act(self.net(x) + x)

class PreExtraction(nn.Module):
    def __init__(self, channels, out_channels, blocks=1, res_expansion=1, bias=True, activation='relu', use_xyz=True):
        """
        input: [B, G, k, d]: output: [B, d, G]
        """
        super(PreExtraction, self).__init__()
        in_channels = 3 + 2 * channels if use_xyz else 2 * channels
        self.transfer = LinearLNReLU1D(in_channels, out_channels, bias=bias, activation=activation)
        self.operation = nn.Sequential(*[
            LinearLNReLURes1D(out_channels, res_expansion=res_expansion, bias=bias, activation=activation)
            for _ in range(blocks)
        ])

    def forward(self, x):
        """
        x: [B, N, k, d]
        """
        b, n, k, d = x.size()  # [B, G, k, d]
        x = x.reshape(-1, k, d)  # [B*G, k, d]
        x = self.transfer(x)  # [B*G, k, d]
        batch_size, _, _ = x.size()
        x = self.operation(x)  # [B*G, k, d]
        x = x.transpose(1, 2)  # [B*G, d, k]
        x = F.adaptive_max_pool1d(x, 1).view(batch_size, -1)  # [B*G, d]
        x = x.view(b, n, -1)  # [B, G, d]
        return x

class PosExtraction(nn.Module):
    def __init__(self, channels, blocks=1, res_expansion=1, bias=True, activation='relu'):
        """
        input [B, N, d]; output [B, N, d]
        """
        super(PosExtraction, self).__init__()
        self.operation = nn.Sequential(*[
            LinearLNReLURes1D(channels, res_expansion=res_expansion, bias=bias, activation=activation)
            for _ in range(blocks)
        ])

    def forward(self, x):  # [B, G, d]
        return self.operation(x)
    
def square_distance(src, dst):
    """
    Calculate Euclid distance between each two points.
    src^T * dst = xn * xm + yn * ym + zn * zm;
    sum(src^2, dim=-1) = xn*xn + yn*yn + zn*zn;
    sum(dst^2, dim=-1) = xm*xm + ym*ym + zm*zm;
    dist = (xn - xm)^2 + (yn - ym)^2 + (zn - zm)^2
         = sum(src**2,dim=-1)+sum(dst**2,dim=-1)-2*src^T*dst
    Input:
        src: source points, [B, N, C]
        dst: target points, [B, M, C]
    Output:
        dist: per-point square distance, [B, N, M]
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist

def index_points(points, idx):
    """
    Input:
        points: input points data, [B, N, C]
        idx: sample index data, [B, S]
    Return:
        new_points:, indexed points data, [B, S, C]
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points

class PointNetFeaturePropagation(nn.Module):
    def __init__(self, in_channel, out_channel, blocks=1, res_expansion=1.0, bias=True, activation='relu'):
        super(PointNetFeaturePropagation, self).__init__()
        self.fuse = LinearLNReLU1D(in_channel, out_channel, bias=bias, activation=activation)
        self.extraction = PosExtraction(out_channel, blocks, res_expansion=res_expansion, bias=bias, activation=activation)

    def forward(self, xyz1, xyz2, points1, points2):
        points2 = points2
        B, N, C = xyz1.shape
        _, S, _ = xyz2.shape

        if S == 1:
            interpolated_points = points2.repeat(1, N, 1)
        else:
            dists = square_distance(xyz1, xyz2)
            dists, idx = dists.sort(dim=-1)
            dists, idx = dists[:, :, :3], idx[:, :, :3]  # [B, N, 3]

            dist_recip = 1.0 / (dists + 1e-8)
            norm = torch.sum(dist_recip, dim=2, keepdim=True)
            weight = dist_recip / norm
            interpolated_points = torch.sum(index_points(points2, idx) * weight.view(B, N, 3, 1), dim=2)

        if points1 is not None:
            new_points = torch.cat([points1, interpolated_points], dim=-1)
        else:
            new_points = interpolated_points

        new_points = self.fuse(new_points)
        new_points = self.extraction(new_points)
        return new_points
    

def farthest_point_sample(xyz, npoint):
    """
    Input:
        xyz: pointcloud data, [B, N, 3]
        npoint: number of samples
    Return:
        centroids: sampled pointcloud index, [B, npoint]
    """
    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    batch_indices = torch.arange(B, dtype=torch.long).to(device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        distance = torch.min(distance, dist)
        farthest = torch.max(distance, -1)[1]
    return centroids

def knn_point(nsample, xyz, new_xyz):
    """
    Input:
        nsample: max sample number in local region
        xyz: all points, [B, N, C]
        new_xyz: query points, [B, S, C]
    Return:
        group_idx: grouped points index, [B, S, nsample]
    """
    sqrdists = square_distance(new_xyz, xyz)
    _, group_idx = torch.topk(sqrdists, nsample, dim=-1, largest=False, sorted=False)
    return group_idx

    
class LocalGrouper(nn.Module):
    def __init__(self, channel, groups, kneighbors, use_xyz=True, normalize="anchor", **kwargs):
        """
        Give xyz[b,p,3] and fea[b,p,d], return new_xyz[b,g,3] and new_fea[b,g,k,d]
        :param groups: groups number
        :param kneighbors: k-nerighbors
        :param kwargs: others
        """
        super(LocalGrouper, self).__init__()
        self.groups = groups
        self.kneighbors = kneighbors
        self.use_xyz = use_xyz
        self.normalize = normalize

        if self.normalize is not None:
            add_channel=3 if self.use_xyz else 0
            self.affine_alpha = nn.Parameter(torch.ones([1, 1, 1, channel + add_channel]))
            self.affine_beta = nn.Parameter(torch.zeros([1, 1, 1, channel + add_channel]))

    def forward(self, xyz, points):
        B, N, C = xyz.shape
        S = self.groups
        xyz = xyz.contiguous()  # xyz [B, N, 3]

        fps_idx = farthest_point_sample(xyz, self.groups).long()  # [B, npoint]
        new_xyz = index_points(xyz, fps_idx)  # [B, npoint, 3]
        new_points = index_points(points, fps_idx)  # [B, npoint, d]

        idx = knn_point(self.kneighbors, xyz, new_xyz)
        grouped_xyz = index_points(xyz, idx)  # [B, npoint, k, 3]
        grouped_points = index_points(points, idx)  # [B, npoint, k, d]
        if self.use_xyz:
            grouped_points = torch.cat([grouped_points, grouped_xyz],dim=-1)  # [B, npoint, k, d+3]
        if self.normalize is not None:
            if self.normalize =="center":
                mean = torch.mean(grouped_points, dim=2, keepdim=True)
            if self.normalize =="anchor":
                mean = torch.cat([new_points, new_xyz],dim=-1) if self.use_xyz else new_points
                mean = mean.unsqueeze(dim=-2)  # [B, npoint, 1, d+3]	
            std = torch.std((grouped_points - mean).reshape(B, -1), dim=-1, keepdim=True).unsqueeze(dim=-1).unsqueeze(dim=-1)
            grouped_points = (grouped_points - mean)/(std + 1e-5)
            grouped_points = self.affine_alpha * grouped_points + self.affine_beta

        new_points = torch.cat([grouped_points, new_points.view(B, S, 1, -1).repeat(1, 1, self.kneighbors, 1)], dim=-1)
        return new_xyz, new_points  # [B, num, 3]  [B, num, k, 2 * d]

class PointMLP(nn.Module):
    def __init__(self, points=1024, embed_dim=64, res_expansion=2.0,
                 activation="relu", bias=True, use_xyz=False, normalize="center",
                 dim_expansion=[2, 2], pre_blocks=[2, 2], pos_blocks=[2, 2],
                 k_neighbors=[6, 6], reducers=[2, 2]):
        super(PointMLP, self).__init__()
        self.stages = len(pre_blocks)
        self.points = points
        self.embedding = LinearLNReLU1D(3, embed_dim, bias=bias, activation=activation)
        assert len(pre_blocks) == len(k_neighbors) == len(reducers) == len(pos_blocks) == len(dim_expansion), \
            "Please check stage number consistent for pre_blocks, pos_blocks k_neighbors, reducers."
        self.local_grouper_list = nn.ModuleList()
        self.pre_blocks_list = nn.ModuleList()
        self.pos_blocks_list = nn.ModuleList()
        last_channel = embed_dim
        anchor_points = self.points
        en_dims = [last_channel]

        ### Building Encoder #####
        for i in range(len(pre_blocks)):
            out_channel = last_channel * dim_expansion[i]
            pre_block_num = pre_blocks[i]
            pos_block_num = pos_blocks[i]
            kneighbor = k_neighbors[i]
            reduce = reducers[i]
            anchor_points = anchor_points // reduce
            # append local_grouper_list
            local_grouper = LocalGrouper(last_channel, anchor_points, kneighbor, use_xyz, normalize)
            self.local_grouper_list.append(local_grouper)
            # append pre_block_list
            pre_block_module = PreExtraction(last_channel, out_channel, pre_block_num,
                                             res_expansion=res_expansion,
                                             bias=bias, activation=activation, use_xyz=use_xyz)
            self.pre_blocks_list.append(pre_block_module)
            # append pos_block_list
            pos_block_module = PosExtraction(out_channel, pos_block_num, res_expansion=res_expansion,
                                             bias=bias, activation=activation)
            self.pos_blocks_list.append(pos_block_module)

            last_channel = out_channel

        self.final_projection = nn.Sequential(
            nn.Linear(4 * embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )


    def forward(self, x):
        """
        x: [B, N, 3]
        norm_plt: [B, 3, N]
        """
        xyz = x  # [B, N, 3]
        x = self.embedding(x)  # [B, N, d]

        # here is the encoder
        for i in range(self.stages):
            xyz, x = self.local_grouper_list[i](xyz, x)  # {[B, N//2, 3], [B, N//2, k, d*2]}, {[B, N//4, 3], [B, N//4, k, d*4]}, {[B, N//8, 3], [B, N//8, k, d*8]}
            x = self.pre_blocks_list[i](x)  # {[b, N//2, d*2]}, {[b, N//4, d*4]}, {[b, N//8, d*8]}
            x = self.pos_blocks_list[i](x)  # {[b, N//2, d*2]}, {[b, N//4, d*4]}, {[b, N//8, d*8]}

        x = torch.max(x, dim=1)[0]

        x = self.final_projection(x)
        
        return x


class FeatureAggregation(nn.Module):
    def __init__(self, channel, groups, kneighbors, normalize="anchor"):
        """
        Give xyz[b,p,3] and fea[b,p,d], return new_xyz[b,g,3] and new_fea[b,g,k,d]
        :param groups: groups number
        :param kneighbors: k-nerighbors
        :param kwargs: others
        """
        super(FeatureAggregation, self).__init__()
        self.groups = groups
        self.kneighbors = kneighbors
        self.normalize = normalize

        self.affine_alpha = nn.Parameter(torch.ones([1, 1, 1, channel]))
        self.affine_beta = nn.Parameter(torch.zeros([1, 1, 1, channel]))

    def forward(self, xyz, points):
        B, N, C = xyz.shape
        S = self.groups

        idx = knn_point(self.kneighbors, xyz, xyz)
        grouped_points = index_points(points, idx)  # [B, npoint, k, d]
        if self.normalize =="center":
            mean = torch.mean(grouped_points, dim=2, keepdim=True)  # [B, npoint, 1, d+3]
        if self.normalize =="anchor":
            mean = points
            mean = mean.unsqueeze(dim=-2)  # [B, npoint, 1, d]
        std = torch.std((grouped_points - mean).reshape(B, -1), dim=-1, keepdim=True).unsqueeze(dim=-1).unsqueeze(dim=-1)
        grouped_points = (grouped_points - mean) / (std + 1e-5)
        grouped_points = self.affine_alpha * grouped_points + self.affine_beta

        new_points = torch.cat([grouped_points, points.view(B, S, 1, -1).repeat(1, 1, self.kneighbors, 1)], dim=-1)
        return xyz, new_points  # [B, num, 3]  [B, num, k, 2]


class PointMLPEncoder(nn.Module):
    def __init__(self, points=512, hidden_dim=64, k=10):
        super(PointMLPEncoder, self).__init__()
        self.points = points
        self.act = 'relu'
        self.act_fun = get_activation(self.act)
        self.k = k
        
        self.embedding = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        self.local_grouper = FeatureAggregation(channel=hidden_dim,
                groups=self.points,
                kneighbors=self.k,
                normalize='anchor')

        self.pre_1 = nn.Sequential(
            nn.Linear(2 * hidden_dim, 4 * hidden_dim),
            nn.LayerNorm(4 * hidden_dim),
        )

        self.pre_res_1 = nn.Sequential(
            nn.Linear(4 * hidden_dim, 8* hidden_dim),
            nn.LayerNorm(8 * hidden_dim),
            nn.ReLU(),
            nn.Linear(8 * hidden_dim, 4 * hidden_dim),
            nn.LayerNorm(4 * hidden_dim),
        )
        
        self.pos_1 = nn.Sequential(
            nn.Linear(4 * hidden_dim, 4 * hidden_dim),
            nn.LayerNorm(4 * hidden_dim),
        )

        self.pos_res_1 = nn.Sequential(
            nn.Linear(4 * hidden_dim, 8 * hidden_dim),
            nn.LayerNorm(8 * hidden_dim),
            nn.ReLU(),
            nn.Linear(8 * hidden_dim, 4 * hidden_dim),
            nn.LayerNorm(4 * hidden_dim),
        )

        self.final_projection = nn.Sequential(
            nn.Linear(4 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        self.relu = nn.ReLU()


    def forward(self, x):
        """
        x: [B, N, 3]
        norm_plt: [B, 3, N]
        """
        B, N = x.shape[:2]

        xyz = x.clone()  # [B, N, 3]

        x = self.embedding(x)  # [B, N, 64]

        xyz, x = self.local_grouper(xyz, x)  # [B, N, 3], [B, N, k, 128]
        x = rearrange(x, 'b n k d -> (b n) k d')

        x = self.pre_1(x)  # [B*N, k, 128]
        x_res = self.pre_res_1(x)  # [B*N, k, 128]
        x = self.relu(x + x_res)  # [B*N, k, 128]

        x = x.transpose(1, 2)  # [B, 256, k]
        x = F.adaptive_max_pool1d(x, 1).reshape(B, N, -1)

        x = self.pos_1(x)  # [B*N//2, k, 128]
        x_res = self.pos_res_1(x)  # [B*N//2, k, 128]
        x = self.relu(x + x_res)  # [B*N//2, k, 128]

        x = torch.max(x, dim=1)[0]  # [B, k, 256]

        x = self.final_projection(x)
        
        return x