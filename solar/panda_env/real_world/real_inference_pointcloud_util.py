from typing import Dict, Callable, Tuple
import numpy as np
import open3d as o3d
import cv2
from scipy.spatial.transform import Rotation as R
from solar.panda_env.common.cv2_util import get_image_transform

# -------- Pointcloud Extraction Function --------
def extract_pointcloud_from_depth(depth_frame, intrinsics, max_points=256):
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
    theta_x = np.radians(190)
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(theta_x), -np.sin(theta_x)],
                   [0, np.sin(theta_x), np.cos(theta_x)]])
    theta_y = np.radians(5)
    Ry = np.array([[np.cos(theta_y), 0, np.sin(theta_y)],
                   [0, 1, 0],
                   [-np.sin(theta_y), 0, np.cos(theta_y)]])

    R = Ry @ Rx @ R
    t = np.array([[0, 0, 0]])
    points = np.asarray(pcd.points)
    rotated_points = (R @ points.T).T + t
    pcd.points = o3d.utility.Vector3dVector(rotated_points)

    # 体素下采样（降采样以减少计算量）
    voxel_size = 0.015
    pcd = pcd.voxel_down_sample(voxel_size)

    points = np.asarray(pcd.points).copy()
    # Crop XYZ range
    X_MIN, X_MAX = -0.55, 0.6
    Y_MIN, Y_MAX = 0.3, 0.8
    Z_MIN, Z_MAX = -0.835, -0.1
    mask = (points[:, 0] > X_MIN) & (points[:, 0] < X_MAX) & \
           (points[:, 1] > Y_MIN) & (points[:, 1] < Y_MAX) & \
           (points[:, 2] > Z_MIN) & (points[:, 2] < Z_MAX)

    filtered_pcd = pcd.select_by_index(np.where(mask)[0])

    points = np.asarray(filtered_pcd.points)

    points = points[np.random.choice(len(points), max_points, replace=False)]

    return points.astype(np.float32)

def get_real_obs_dict(
        env_obs: Dict[str, np.ndarray], 
        shape_meta: dict,
        ) -> Dict[str, np.ndarray]:
    obs_dict_np = dict()
    obs_shape_meta = shape_meta['obs']
    for key, attr in obs_shape_meta.items():
        type = attr.get('type', 'low_dim')
        if type == 'rgb':
            key = 'depth_0'

            this_imgs_in = env_obs[key]  # [T, H, W]

            intrinsics = o3d.camera.PinholeCameraIntrinsic()
            intrinsics.set_intrinsics(width=640, height=480, fx=596.335, fy=596.329, cx=314.648, cy=240.622)

            pc_list = [extract_pointcloud_from_depth(frame, intrinsics, max_points=256) for frame in this_imgs_in]
            obs_dict_np[f"point_cloud_0"] = np.stack(pc_list, axis=0)  # [T, max_points, 3]

        elif type == 'low_dim':
            this_data_in = env_obs[key]

            this_data_in = this_data_in.reshape(-1, 4, 4).transpose(0, 2, 1)
            rot_mat = this_data_in[:, :3, :3]
            trans = this_data_in[:, :3, 3]
            quat = R.from_matrix(rot_mat).as_quat()
            obs_dict_np[f"robot_eef_quat"] = quat.astype(np.float32)
            obs_dict_np[f"robot_eef_pos"] = trans.astype(np.float32)

    return obs_dict_np