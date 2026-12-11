"""Dataset for data recorded by panda_data_collect_ptz.py (OBSBOT PTZ camera).

Differences from RealImageDataset:
  * Images come from the replay buffer's camera_0 (already one frame per 10 Hz step,
    640x360 by default), not from re-decoding videos/<ep>/0.mp4. The 1080p MP4 is never
    touched, and dropped camera frames can't shift the image/step alignment.
  * Any set of low_dim keys works (robot_eef_pos, robot_eef_quat, ptz_state, ...).
    RealImageDataset breaks with more than one low_dim key.
    robot_eef_pos / robot_eef_quat are derived from robot_eef_pose (same conversion as
    real_data_conversion.extract_quat_and_translation_from_lowdim).
  * only_success=True (default) trains on episodes labelled success only
    (meta/episode_success written by the collector).
  * The cache key includes the dataset size, so collecting more episodes rebuilds it.
"""
import copy
import hashlib
import json
import os
import shutil
import concurrent.futures
import multiprocessing
from typing import Dict

import cv2
import numpy as np
import torch
import zarr
from filelock import FileLock
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from diffusion_policy.codecs.imagecodecs_numcodecs import Jpeg2k, register_codecs
from diffusion_policy.common.cv2_util import get_image_transform
from diffusion_policy.common.normalize_util import get_image_range_normalizer
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.sampler import SequenceSampler, downsample_mask, get_val_mask
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from diffusion_policy.real_world.real_data_conversion import extract_quat_and_translation_from_lowdim

register_codecs()

DERIVED_FROM_EEF_POSE = ('robot_eef_pos', 'robot_eef_quat')


class RealPTZImageDataset(BaseImageDataset):
    def __init__(self,
                 shape_meta: dict,
                 dataset_path: str,
                 horizon=1,
                 pad_before=0,
                 pad_after=0,
                 n_obs_steps=None,
                 n_latency_steps=0,
                 use_cache=True,
                 seed=42,
                 val_ratio=0.0,
                 max_train_episodes=None,
                 only_success=True,
                 ):
        dataset_path = os.path.expanduser(dataset_path)
        zarr_path = os.path.join(dataset_path, 'replay_buffer.zarr')
        if not os.path.isdir(zarr_path):
            raise FileNotFoundError(f"{zarr_path} not found (set task.dataset_path to a PTZ collection dir)")

        if use_cache:
            src = ReplayBuffer.create_from_path(zarr_path, mode='r')
            fingerprint = json.dumps({
                'shape_meta': OmegaConf.to_container(shape_meta) if OmegaConf.is_config(shape_meta) else shape_meta,
                'n_steps': int(src.n_steps),
                'episode_ends': src.episode_ends[:].tolist(),
            }, sort_keys=True)
            cache_path = os.path.join(dataset_path, 'ptz_cache_' + hashlib.md5(fingerprint.encode()).hexdigest() + '.zarr.zip')
            with FileLock(cache_path + '.lock'):
                if not os.path.exists(cache_path):
                    print(f'[RealPTZImageDataset] building cache {cache_path}')
                    try:
                        replay_buffer = _load_replay_buffer(zarr_path, shape_meta, zarr.MemoryStore())
                        with zarr.ZipStore(cache_path) as zip_store:
                            replay_buffer.save_to_store(store=zip_store)
                    except Exception:
                        if os.path.exists(cache_path):
                            os.remove(cache_path)
                        raise
                else:
                    print(f'[RealPTZImageDataset] loading cache {cache_path}')
                    with zarr.ZipStore(cache_path, mode='r') as zip_store:
                        replay_buffer = ReplayBuffer.copy_from_store(src_store=zip_store, store=zarr.MemoryStore())
        else:
            replay_buffer = _load_replay_buffer(zarr_path, shape_meta, zarr.MemoryStore())

        rgb_keys, lowdim_keys = _split_keys(shape_meta)

        n_episodes = replay_buffer.n_episodes
        val_mask = get_val_mask(n_episodes=n_episodes, val_ratio=val_ratio, seed=seed)
        train_mask = ~val_mask
        if only_success:
            if 'episode_success' not in replay_buffer.meta:
                raise RuntimeError("only_success=True but the dataset has no meta/episode_success")
            success = np.asarray(replay_buffer.meta['episode_success'][:], dtype=bool)
            train_mask &= success
            val_mask &= success
            print(f'[RealPTZImageDataset] {int(success.sum())}/{n_episodes} episodes are successes; '
                  'failures are excluded (only_success=True)')
        train_mask = downsample_mask(mask=train_mask, max_n=max_train_episodes, seed=seed)
        if not train_mask.any():
            raise RuntimeError('No training episodes left after the success / validation split')

        key_first_k = {}
        if n_obs_steps is not None:
            key_first_k = {k: n_obs_steps for k in rgb_keys + lowdim_keys}

        self.sampler = SequenceSampler(
            replay_buffer=replay_buffer,
            sequence_length=horizon + n_latency_steps,
            pad_before=pad_before,
            pad_after=pad_after,
            episode_mask=train_mask,
            key_first_k=key_first_k)
        self.replay_buffer = replay_buffer
        self.shape_meta = shape_meta
        self.rgb_keys = rgb_keys
        self.lowdim_keys = lowdim_keys
        self.n_obs_steps = n_obs_steps
        self.train_mask = train_mask
        self.val_mask = val_mask
        self.horizon = horizon
        self.n_latency_steps = n_latency_steps
        self.pad_before = pad_before
        self.pad_after = pad_after
        self.key_first_k = key_first_k

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=self.horizon + self.n_latency_steps,
            pad_before=self.pad_before,
            pad_after=self.pad_after,
            episode_mask=self.val_mask,
            key_first_k=self.key_first_k)
        val_set.train_mask = self.val_mask
        return val_set

    def get_normalizer(self, **kwargs) -> LinearNormalizer:
        normalizer = LinearNormalizer()
        # Per-dimension range fit, so robot deltas, pan/tilt degrees and zoom ratio
        # all map to [-1, 1] despite their very different scales.
        normalizer['action'] = SingleFieldLinearNormalizer.create_fit(self.replay_buffer['action'][:])
        for key in self.lowdim_keys:
            normalizer[key] = SingleFieldLinearNormalizer.create_fit(self.replay_buffer[key][:])
        for key in self.rgb_keys:
            normalizer[key] = get_image_range_normalizer()
        return normalizer

    def get_all_actions(self) -> torch.Tensor:
        return torch.from_numpy(self.replay_buffer['action'][:])

    def __len__(self):
        return len(self.sampler)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        threadpool_limits(1)
        data = self.sampler.sample_sequence(idx)
        T_slice = slice(self.n_obs_steps)
        obs_dict = {}
        for key in self.rgb_keys:
            obs_dict[key] = np.moveaxis(data[key][T_slice], -1, 1).astype(np.float32) / 255.
        for key in self.lowdim_keys:
            obs_dict[key] = data[key][T_slice].astype(np.float32)
        action = data['action'].astype(np.float32)
        if self.n_latency_steps > 0:
            action = action[self.n_latency_steps:]
        return {
            'obs': dict_apply(obs_dict, torch.from_numpy),
            'action': torch.from_numpy(action),
        }


def _split_keys(shape_meta):
    rgb_keys, lowdim_keys = [], []
    for key, attr in shape_meta['obs'].items():
        t = attr.get('type', 'low_dim')
        if t == 'rgb':
            rgb_keys.append(key)
        elif t == 'low_dim':
            lowdim_keys.append(key)
        else:
            raise RuntimeError(f'Unsupported obs type {t} for {key}')
    return rgb_keys, lowdim_keys


def _load_replay_buffer(zarr_path, shape_meta, store) -> ReplayBuffer:
    src = ReplayBuffer.create_from_path(zarr_path, mode='r')
    rgb_keys, lowdim_keys = _split_keys(shape_meta)

    # ---- check the source matches shape_meta
    act_shape = tuple(shape_meta['action']['shape'])
    if tuple(src['action'].shape[1:]) != act_shape:
        raise RuntimeError(f"action in {zarr_path} is {src['action'].shape[1:]}, shape_meta says {act_shape}")
    for key in lowdim_keys:
        want = tuple(shape_meta['obs'][key]['shape'])
        if key in DERIVED_FROM_EEF_POSE:
            if 'robot_eef_pose' not in src:
                raise RuntimeError(f"{key} needs robot_eef_pose in {zarr_path}")
            continue
        if key not in src:
            raise RuntimeError(f"low_dim key {key} not in {zarr_path} (has {sorted(src.keys())})")
        if tuple(src[key].shape[1:]) != want:
            raise RuntimeError(f"{key} in {zarr_path} is {src[key].shape[1:]}, shape_meta says {want}")
    for key in rgb_keys:
        if key not in src:
            raise RuntimeError(f"rgb key {key} not in {zarr_path}; this dataset reads images from the "
                               "replay buffer (recorded by panda_data_collect_ptz.py)")

    # ---- low-dim data + meta (episode_ends, episode_success)
    copy_keys = ['action'] + [k for k in lowdim_keys if k not in DERIVED_FROM_EEF_POSE]
    out = ReplayBuffer.copy_from_store(
        src_store=src.root.store, store=store, keys=copy_keys,
        chunks={k: src[k].shape for k in copy_keys}, compressors={k: None for k in copy_keys})
    if any(k in lowdim_keys for k in DERIVED_FROM_EEF_POSE):
        quat, pos = extract_quat_and_translation_from_lowdim(src['robot_eef_pose'][:])
        for name, arr in (('robot_eef_quat', quat), ('robot_eef_pos', pos)):
            if name in lowdim_keys:
                out.data.require_dataset(name, shape=arr.shape, dtype=np.float32, compressor=None)
                out[name][:] = arr

    # ---- images: resize the stored frames to shape_meta and JPEG2000-compress (as RealImageDataset)
    n_steps = src.n_steps
    n_threads = multiprocessing.cpu_count()
    cv2.setNumThreads(1)
    for key in rgb_keys:
        c, h, w = shape_meta['obs'][key]['shape']
        ih, iw = src[key].shape[1:3]
        tf = get_image_transform(input_res=(iw, ih), output_res=(w, h), bgr_to_rgb=False)
        arr = out.data.require_dataset(key, shape=(n_steps, h, w, c), chunks=(1, h, w, c),
                                       compressor=Jpeg2k(level=50), dtype=np.uint8)

        def put(i, img):
            arr[i] = img
            return True

        block = 256
        with threadpool_limits(1), concurrent.futures.ThreadPoolExecutor(n_threads) as ex, \
                tqdm(total=n_steps, desc=f'Loading {key} {iw}x{ih} -> {w}x{h}', mininterval=1.0) as pbar:
            for start in range(0, n_steps, block):
                frames = src[key][start:start + block]
                futs = [ex.submit(put, start + j, tf(f)) for j, f in enumerate(frames)]
                for f in futs:
                    if not f.result():
                        raise RuntimeError('image encode failed')
                pbar.update(len(frames))
    return out
