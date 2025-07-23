from typing import Sequence, Tuple, Dict, Optional, Union
import os
import pathlib
import numpy as np
import av
import zarr
import numcodecs
import multiprocessing
import concurrent.futures
from tqdm import tqdm
import open3d as o3d
import cv2
from diffusion_policy.common.replay_buffer import ReplayBuffer, get_optimal_chunks
from diffusion_policy.common.cv2_util import get_image_transform
from diffusion_policy.real_world.video_recorder import read_video
from diffusion_policy.codecs.imagecodecs_numcodecs import (
    register_codecs,
    Jpeg2k
)
from scipy.spatial.transform import Rotation as R
register_codecs()

# -------- Pointcloud Extraction Function --------
def extract_pointcloud_from_depth(depth_frame, intrinsics, max_points=512):
    depth_frame = depth_frame.astype(np.float32) * 0.001
    pcd = o3d.geometry.PointCloud.create_from_depth_image(
        o3d.geometry.Image(depth_frame),
        intrinsics,
        depth_scale=1.0,
        stride=1
    )

    # Filter z range
    points = np.asarray(pcd.points).copy()
    mask = points[:, 2] < 2.0
    pcd = pcd.select_by_index(np.where(mask)[0])

    R = np.array([[0.984808, 0.030154, 0.17101],
                  [0, 0.866025, -0.5],
                  [-0.173648, 0.499519, 0.849364]])
    theta_x = np.radians(180)
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(theta_x), -np.sin(theta_x)],
                   [0, np.sin(theta_x), np.cos(theta_x)]])
    theta_y = np.radians(10)
    Ry = np.array([[np.cos(theta_y), 0, np.sin(theta_y)],
                   [0, 1, 0],
                   [-np.sin(theta_y), 0, np.cos(theta_y)]])

    R = Ry @ Rx @ R
    t = np.array([[0, 0, 0]])
    points = np.asarray(pcd.points)
    rotated_points = (R @ points.T).T + t
    pcd.points = o3d.utility.Vector3dVector(rotated_points)

    # 体素下采样（降采样以减少计算量）
    voxel_size = 0.01
    pcd = pcd.voxel_down_sample(voxel_size)

    points = np.asarray(pcd.points).copy()
    # Crop XYZ range
    X_MIN, X_MAX = -0.6, 0.5
    Y_MIN, Y_MAX = 0.0, 0.7
    Z_MIN, Z_MAX = -0.81, -0.1
    mask = (points[:, 0] > X_MIN) & (points[:, 0] < X_MAX) & \
           (points[:, 1] > Y_MIN) & (points[:, 1] < Y_MAX) & \
           (points[:, 2] > Z_MIN) & (points[:, 2] < Z_MAX)

    filtered_pcd = pcd.select_by_index(np.where(mask)[0])

    points = np.asarray(filtered_pcd.points)

    points = points[np.random.choice(len(points), max_points, replace=False)]

    return points.astype(np.float32)


# -------- Extract rotation (as quaternion) and translation from lowdim --------
def extract_quat_and_translation_from_lowdim(lowdim_data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # Assume each row is a 16D flattened 4x4 transformation matrix (column-major order)
    lowdim_data = lowdim_data.reshape(-1, 4, 4).transpose(0, 2, 1)  # transpose to row-major
    rot_mat = lowdim_data[:, :3, :3]  # (N, 3, 3)
    translation = lowdim_data[:, :3, 3]  # (N, 3)
    quat = R.from_matrix(rot_mat).as_quat()  # (N, 4) [x, y, z, w]
    return quat.astype(np.float32), translation.astype(np.float32)

def real_data_to_replay_buffer(
        dataset_path: str,
        out_store: Optional[zarr.ABSStore] = None,
        out_resolutions: Union[None, tuple, Dict[str, tuple]] = None,
        lowdim_keys: Optional[Sequence[str]] = None,
        image_keys: Optional[Sequence[str]] = None,
        lowdim_compressor: Optional[numcodecs.abc.Codec] = None,
        image_compressor: Optional[numcodecs.abc.Codec] = None,
        n_decoding_threads: int = multiprocessing.cpu_count(),
        n_encoding_threads: int = multiprocessing.cpu_count(),
        max_inflight_tasks: int = multiprocessing.cpu_count() * 5,
        verify_read: bool = True
) -> ReplayBuffer:
    if out_store is None:
        out_store = zarr.MemoryStore()
    if n_decoding_threads <= 0:
        n_decoding_threads = multiprocessing.cpu_count()
    if n_encoding_threads <= 0:
        n_encoding_threads = multiprocessing.cpu_count()
    if image_compressor is None:
        image_compressor = Jpeg2k(level=50)

    input = pathlib.Path(os.path.expanduser(dataset_path))
    in_zarr_path = input.joinpath('replay_buffer.zarr')
    in_video_dir = input.joinpath('videos')
    assert in_zarr_path.is_dir()
    assert in_video_dir.is_dir()

    in_replay_buffer = ReplayBuffer.create_from_path(str(in_zarr_path.absolute()), mode='r')

    chunks_map = {key: in_replay_buffer[key].shape for key in lowdim_keys}
    compressor_map = {key: lowdim_compressor for key in lowdim_keys}

    print('Loading lowdim data')
    out_replay_buffer = ReplayBuffer.copy_from_store(
        src_store=in_replay_buffer.root.store,
        store=out_store,
        keys=lowdim_keys,
        chunks=chunks_map,
        compressors=compressor_map
    )

    if 'robot_eef_pose' in lowdim_keys:
        lowdim_data = in_replay_buffer['robot_eef_pose'][:]
        quat, trans = extract_quat_and_translation_from_lowdim(lowdim_data)
        out_replay_buffer.data.require_dataset('robot_eef_quat', shape=quat.shape, dtype=np.float32, compressor=None)
        out_replay_buffer.data.require_dataset('robot_eef_pos', shape=trans.shape, dtype=np.float32, compressor=None)
        out_replay_buffer['robot_eef_quat'][:] = quat
        out_replay_buffer['robot_eef_pos'][:] = trans

    def put_img(zarr_arr, zarr_idx, img):
        try:
            zarr_arr[zarr_idx] = img
            if verify_read:
                _ = zarr_arr[zarr_idx]
            return True
        except Exception:
            return False

    n_cameras = 0
    camera_idxs = set()
    if image_keys is not None:
        n_cameras = len(image_keys)
        camera_idxs = set(int(x.split('_')[-1]) for x in image_keys)
    else:
        episode_video_dir = in_video_dir.joinpath(str(0))
        episode_video_paths = sorted(episode_video_dir.glob('*.mkv'), key=lambda x: int(x.stem))
        camera_idxs = set(int(x.stem) for x in episode_video_paths)
        n_cameras = len(episode_video_paths)

    n_steps = in_replay_buffer.n_steps
    episode_starts = in_replay_buffer.episode_ends[:] - in_replay_buffer.episode_lengths[:]
    episode_lengths = in_replay_buffer.episode_lengths
    timestamps = in_replay_buffer['timestamp'][:]
    dt = timestamps[1] - timestamps[0]

    intrinsics = o3d.camera.PinholeCameraIntrinsic()
    intrinsics.set_intrinsics(width=640, height=480, fx=601.87, fy=601.87, cx=326.737, cy=237.683)

    with tqdm(total=n_steps * n_cameras, desc="Loading image_pointcloud data", mininterval=1.0) as pbar:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_encoding_threads) as executor:
            futures = set()
            for episode_idx, episode_length in enumerate(episode_lengths):
                episode_video_dir = in_video_dir.joinpath(str(episode_idx))
                episode_start = episode_starts[episode_idx]
                episode_video_paths = sorted(episode_video_dir.glob('*.mkv'), key=lambda x: int(x.stem))
                this_camera_idxs = set(int(x.stem) for x in episode_video_paths)

                if image_keys is None:
                    for i in this_camera_idxs - camera_idxs:
                        print(f"Unexpected camera {i} at episode {episode_idx}")
                for i in camera_idxs - this_camera_idxs:
                    print(f"Missing camera {i} at episode {episode_idx}")
                    if image_keys is not None:
                        raise RuntimeError(f"Missing camera {i} at episode {episode_idx}")

                for video_path in episode_video_paths:
                    camera_idx = int(video_path.stem)
                    if image_keys is not None and camera_idx not in camera_idxs:
                        continue

                    with av.open(str(video_path.absolute())) as container:
                        video = container.streams.video[0]
                        vcc = video.codec_context
                        this_res = (vcc.width, vcc.height)
                    in_img_res = this_res

                    arr_name = f'camera_{camera_idx}'
                    out_img_res = in_img_res
                    if isinstance(out_resolutions, dict):
                        out_img_res = tuple(out_resolutions.get(arr_name, in_img_res))
                    elif out_resolutions is not None:
                        out_img_res = tuple(out_resolutions)

                    if arr_name not in out_replay_buffer:
                        ow, oh = out_img_res
                        out_replay_buffer.data.require_dataset(
                            name=arr_name,
                            shape=(n_steps, oh, ow),
                            chunks=(1, oh, ow),
                            compressor=image_compressor,
                            dtype=np.uint16
                        )
                    arr = out_replay_buffer[arr_name]

                    pc_arr_name = f'point_cloud_{camera_idx}'
                    if pc_arr_name not in out_replay_buffer:
                        out_replay_buffer.data.require_dataset(
                            name=pc_arr_name,
                            shape=(n_steps, 256, 3),
                            chunks=(1, 256, 3),
                            compressor=None,
                            dtype=np.float32
                        )
                    pc_arr = out_replay_buffer[pc_arr_name]

                    for step_idx, frame in enumerate(
                                    read_video(video_path=str(video_path),
                                                dt=dt,
                                                img_transform=None,
                                                thread_type='FRAME',
                                                thread_count=n_decoding_threads)
                                    ):
                        if len(futures) >= max_inflight_tasks:
                            completed, futures = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_COMPLETED)
                            for f in completed:
                                if not f.result():
                                    raise RuntimeError('Failed to encode image or pointcloud!')
                            pbar.update(len(completed))

                        global_idx = episode_start + step_idx
                        futures.add(executor.submit(put_img, arr, global_idx, frame))
                        pc = extract_pointcloud_from_depth(frame, intrinsics, max_points=256)
                        futures.add(executor.submit(put_img, pc_arr, global_idx, pc))

                        if step_idx == (episode_length - 1):
                            break

            completed, futures = concurrent.futures.wait(futures)
            for f in completed:
                if not f.result():
                    raise RuntimeError('Failed to encode image or pointcloud!')
            pbar.update(len(completed))

    return out_replay_buffer
