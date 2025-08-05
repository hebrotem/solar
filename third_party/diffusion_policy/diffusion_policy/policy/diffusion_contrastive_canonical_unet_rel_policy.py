from typing import Dict
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from termcolor import cprint
import copy
import time
import pytorch3d.ops as torch3d_ops
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.model.diffusion.contrastive_canonical_conditional_unet1d import ContrastiveCanonicalConditionalUnet1D
from diffusion_policy.model.diffusion.mask_generator import LowdimMaskGenerator
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.model.vision.contrastive_canonical_extractor import ContrastiveCanonicalEncoder
from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.model.common.rotation_transformer import RotationTransformer
import einops
from pytorch3d.transforms import axis_angle_to_quaternion, quaternion_to_axis_angle, quaternion_to_matrix, matrix_to_quaternion

import torch
from typing import Tuple

class DiffusionContrastiveCanonicalUNetRelPolicy(BaseImagePolicy):
    def __init__(self, 
            shape_meta: dict,
            noise_scheduler: DDPMScheduler,
            horizon, 
            n_action_steps, 
            n_obs_steps,
            num_inference_steps=None,
            obs_as_global_cond=True,
            diffusion_step_embed_dim=256,
            down_dims=(256,512,1024),
            kernel_size=5,
            n_groups=8,
            encoder_output_dim=256,
            use_pc_color=False,
            pointnet_type="cp_so2",
            canonical_encoder_cfg=None,
            cond_predict_scale=True,
            rgb_image_key=None,
            # parameters passed to step
            **kwargs):
        super().__init__()

        # parse shape_meta
        action_shape = shape_meta['action']['shape']
        assert len(action_shape) == 1
        action_dim = 3+6+1
            
        obs_shape_meta = shape_meta['obs']
        obs_dict = dict_apply(obs_shape_meta, lambda x: x['shape'])

        obs_encoder = ContrastiveCanonicalEncoder(observation_space=obs_dict,
                                        out_channel=encoder_output_dim,
                                        canonical_encoder_cfg=canonical_encoder_cfg,
                                        use_pc_color=use_pc_color,
                                        pointnet_type=pointnet_type,
                                        rgb_image_key=rgb_image_key,)

        # create diffusion model
        obs_feature_dim = obs_encoder.output_shape()
        input_dim = action_dim + obs_feature_dim
        global_cond_dim = None
        if obs_as_global_cond:
            input_dim = action_dim
            global_cond_dim = obs_feature_dim * n_obs_steps
        
        self.use_pc_color = use_pc_color
        self.pointnet_type = pointnet_type
        
        cprint(f"[DiffusionUnetCanonicalPolicy] pointnet_type: {self.pointnet_type}", "yellow")

        model = ContrastiveCanonicalConditionalUnet1D(
                    input_dim=input_dim,
                    n_obs_steps=n_obs_steps,
                    local_cond_dim=None,
                    global_cond_dim=global_cond_dim,
                    diffusion_step_embed_dim=diffusion_step_embed_dim,
                    down_dims=down_dims,
                    kernel_size=kernel_size,
                    n_groups=n_groups,
                    cond_predict_scale=cond_predict_scale
        )

        self.obs_encoder = obs_encoder
        self.model = model
        self.noise_scheduler = noise_scheduler
        
        self.noise_scheduler_pc = copy.deepcopy(noise_scheduler)
        self.mask_generator = LowdimMaskGenerator(
            action_dim=action_dim,
            obs_dim=0 if obs_as_global_cond else obs_feature_dim,
            max_n_obs_steps=n_obs_steps,
            fix_obs_steps=True,
            action_visible=False
        )
        
        self.normalizer = LinearNormalizer()
        self.horizon = horizon
        self.obs_feature_dim = obs_feature_dim
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.obs_as_global_cond = obs_as_global_cond
        self.kwargs = kwargs

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps

        self.contrastive_weight = 0.3  # 可调权重

        # print_params(self)
        self.quaternion_to_sixd = RotationTransformer('quaternion', 'rotation_6d')
        self.sixd_to_quaternion = RotationTransformer('rotation_6d', 'quaternion')

    def getQuat(self, vector):
        return self.sixd_to_quaternion.forward(vector)  # wijk

    def get6DRotation(self, quat):
        return self.quaternion_to_sixd.forward(quat)  # wijk
        
    # ========= inference  ============
    def conditional_sample(self, 
            condition_data,
            condition_mask,
            condition_data_pc=None,
            condition_mask_pc=None,
            local_cond=None,
            global_cond=None,
            generator=None,
            # keyword arguments to scheduler.step
            **kwargs
            ):
        scheduler = self.noise_scheduler

        trajectory = torch.randn(
            size=condition_data.shape, 
            dtype=condition_data.dtype,
            device=condition_data.device)

        # set step values
        scheduler.set_timesteps(self.num_inference_steps)

        for t in scheduler.timesteps:
            # 1. apply conditioning
            trajectory[condition_mask] = condition_data[condition_mask]

            model_output = self.model(sample=trajectory,
                                timestep=t, 
                                local_cond=local_cond,
                                global_cond=global_cond)
            
            # 3. compute previous image: x_t -> x_t-1
            trajectory = scheduler.step(
                model_output, t, trajectory, ).prev_sample
                           
        # finally make sure conditioning is enforced
        trajectory[condition_mask] = condition_data[condition_mask]   

        return trajectory


    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        obs_dict: must include "obs" key
        result: must include "action" key
        """
        assert 'past_action' not in obs_dict # not implemented yet
        # normalize input
        nobs = self.normalizer.normalize(obs_dict)
        nobs['robot_eef_quat'] = obs_dict['robot_eef_quat']

        value = next(iter(nobs.values()))
        B, To = value.shape[:2]
        T = self.horizon
        Da = self.action_dim
        Do = self.obs_feature_dim
        To = self.n_obs_steps

        # build input
        device = self.device
        dtype = self.dtype

        # handle different ways of passing observation
        local_cond = None
        global_cond = None

        # condition through global feature
        this_nobs = dict_apply(nobs, lambda x: x[:,:To,...].reshape(-1,*x.shape[2:]))
        ret = self.obs_encoder(this_nobs)

        est_quat = ret['est_quat'].reshape(B, self.n_obs_steps, 4)[:, [-1]].repeat(1, T, 1).reshape(B*T, -1)  # [BT, 4] wijk
        est_rot = quaternion_to_matrix(est_quat)  # [BT, 3, 3]

        # reshape back to B, Do
        global_cond = ret['final_feat'].reshape(B, -1)
        # global_cond = nobs_features
        # empty data for action
        cond_data = torch.zeros(size=(B, T, Da), device=device, dtype=dtype)
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)

        # run sampling
        nsample = self.conditional_sample(
            cond_data, 
            cond_mask,
            local_cond=local_cond,
            global_cond=global_cond,
            **self.kwargs)

        # Reshape sample and extract components
        nsample = einops.rearrange(nsample, "b t c -> (b t) c")
        nsample_pos, nsample_sixd, nsample_gripper = nsample[:, :3], nsample[:, 3:9], nsample[:, [-1]]  # [BT, 3], [BT, 6], [BT, 1]
        nsample_quat = self.getQuat(nsample_sixd)  # [BT, 4] wxyz
        nsample_rot = quaternion_to_matrix(nsample_quat)  # [BT, 3, 3]

        # SE3 forward transformation for absolute action
        nsample_pos = (est_rot @ nsample_pos.unsqueeze(-1)).squeeze(-1)
        nsample_rot = est_rot @ nsample_rot @ est_rot.transpose(1, 2)
        nsample_quat = matrix_to_quaternion(nsample_rot)  # [BT, 4] wxyz

        # Convert back to six-dimensional rotation and concatenate
        nsample_sixd = self.get6DRotation(nsample_quat)
        nsample = torch.cat((nsample_pos, nsample_sixd, nsample_gripper), dim=-1)
        nsample = einops.rearrange(nsample, "(b t) c -> b t c", b=B, t=T)
        # unnormalize prediction
        nsample = nsample[..., :Da]

        sixd = nsample[..., 3:9]
        quat = self.getQuat(sixd)
        rotvec = quaternion_to_axis_angle(quat)
        naction_pred = torch.cat([nsample[..., :3], rotvec, nsample[..., [-1]]], dim=-1)

        action_pred = self.normalizer['action'].unnormalize(naction_pred)

        # get action
        start = To - 1
        end = start + self.n_action_steps
        action = action_pred[:, start:end]
        
        # get prediction
        result = {
            'action': action,
            'action_pred': action_pred,
        }
        
        return result

    # ========= training  ============
    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def compute_loss(self, batch):
        assert 'valid_mask' not in batch
        # normalize input
        nobs = self.normalizer.normalize(batch['obs'])
        nobs['robot_eef_quat'] = batch['obs']['robot_eef_quat']
        nactions = self.normalizer['action'].normalize(batch['action'])

        batch_size = nactions.shape[0]
        horizon = nactions.shape[1]

        axisangle = nactions[:, :, 3:6]
        quat = axis_angle_to_quaternion(axisangle)
        sixd = self.get6DRotation(quat)
        nactions = torch.cat([nactions[..., :3], sixd, nactions[..., [-1]]], dim=-1)

        # handle different ways of passing observation
        local_cond = None
        global_cond = None
        
        # reshape B, T, ... to B*T
        this_nobs = dict_apply(nobs, lambda x: x[:,:self.n_obs_steps,...].reshape(-1,*x.shape[2:]))
        ret = self.obs_encoder(this_nobs)

        est_quat = ret['est_quat'].reshape(batch_size, self.n_obs_steps, 4)[:, [-1]].repeat(1, horizon, 1).reshape(batch_size*horizon, -1)  # [BT, 4] wijk
        est_rot = quaternion_to_matrix(est_quat)  # [BT, 3, 3]
        est_rot_inv = est_rot.transpose(1, 2)  # [BT, 3, 3] inverse rotation

        # Reshape sample and extract components
        nactions = einops.rearrange(nactions, 'b t c -> (b t) c')
        nactions_pos, nactions_sixd, nactions_gripper = nactions[:, :3], nactions[:, 3:9], nactions[:, [-1]]  # [BT, 3], [BT, 6], [BT, 1]
        nactions_quat = self.getQuat(nactions_sixd) # [BT, 4] wijk
        naction_rot = quaternion_to_matrix(nactions_quat)  # [BT, 3, 3]

        # SE3 inverse transformation for relative action
        nactions_pos = (est_rot_inv @ nactions_pos.unsqueeze(-1)).squeeze(-1)
        nactions_rot = est_rot_inv @ naction_rot @ est_rot
        nactions_quat = matrix_to_quaternion(nactions_rot)  # [BT, 4] wxyz

        # Convert back to six-dimensional rotation and concatenate
        nactions_sixd = self.get6DRotation(nactions_quat)
        nactions = torch.cat((nactions_pos, nactions_sixd, nactions_gripper), dim=-1)
        nactions = einops.rearrange(nactions, '(b t) c -> b t c', b=batch_size, t=horizon)

        trajectory = nactions
        cond_data = trajectory

        # reshape back to B, Do
        global_cond = ret['final_feat'].reshape(batch_size, -1)  # [B, To*Do]

        # generate impainting mask
        condition_mask = self.mask_generator(trajectory.shape)

        # Sample noise that we'll add to the images
        noise = torch.randn(trajectory.shape, device=trajectory.device)

        bsz = trajectory.shape[0]
        # Sample a random timestep for each image
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, 
            (bsz,), device=trajectory.device
        ).long()

        # Add noise to the clean images according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, noise, timesteps)
        
        # compute loss mask
        loss_mask = ~condition_mask

        # apply conditioning
        noisy_trajectory[condition_mask] = cond_data[condition_mask]

        # Predict the noise residual        
        pred = self.model(sample=noisy_trajectory, 
                          timestep=timesteps, 
                          local_cond=local_cond, 
                          global_cond=global_cond)

        pred_type = self.noise_scheduler.config.prediction_type 
        if pred_type == 'epsilon':
            target = noise
        elif pred_type == 'sample':
            target = trajectory
        elif pred_type == 'v_prediction':
            # https://github.com/huggingface/diffusers/blob/main/src/diffusers/schedulers/scheduling_dpmsolver_multistep.py
            # https://github.com/huggingface/diffusers/blob/v0.11.1-patch/src/diffusers/schedulers/scheduling_dpmsolver_multistep.py
            # sigma = self.noise_scheduler.sigmas[timesteps]
            # alpha_t, sigma_t = self.noise_scheduler._sigma_to_alpha_sigma_t(sigma)
            self.noise_scheduler.alpha_t = self.noise_scheduler.alpha_t.to(self.device)
            self.noise_scheduler.sigma_t = self.noise_scheduler.sigma_t.to(self.device)
            alpha_t, sigma_t = self.noise_scheduler.alpha_t[timesteps], self.noise_scheduler.sigma_t[timesteps]
            alpha_t = alpha_t.unsqueeze(-1).unsqueeze(-1)
            sigma_t = sigma_t.unsqueeze(-1).unsqueeze(-1)
            v_t = alpha_t * noise - sigma_t * trajectory
            target = v_t
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        loss = F.mse_loss(pred, target, reduction='none')
        loss = loss * loss_mask.type(loss.dtype)
        loss = reduce(loss, 'b ... -> b (...)', 'mean')
        loss = loss.mean()

        loss_ret = loss + 0.3 * ret['contrastive_loss']
        
        return loss_ret