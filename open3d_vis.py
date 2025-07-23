import numpy as np
import open3d as o3d
import av
import os
import copy

# 参数设置
idx = 0
folder_path = f"/home/zhiyuan/Project/solar/data/vis/{idx}"
depth_video_path = f"data/tasks/can/0417_can_100/videos/{idx}/0.mkv"
rgb_video_path = f"data/tasks/can/0417_can_100/videos/{idx}/0.mp4"
os.makedirs(folder_path, exist_ok=True)

# 相机内参
intrinsics = o3d.camera.PinholeCameraIntrinsic()
intrinsics.set_intrinsics(width=640, height=480, fx=596.335, fy=596.329, cx=314.648, cy=240.622)

# 打开视频
depth_container = av.open(depth_video_path)
rgb_container = av.open(rgb_video_path)
depth_stream = depth_container.streams.video[0]
rgb_stream = rgb_container.streams.video[0]

frame_idx = 0
selected_pcds = []

for depth_frame, rgb_frame in zip(depth_container.decode(depth_stream), rgb_container.decode(rgb_stream)):

    # 读取 depth 和 rgb 帧
    depth_np = depth_frame.to_ndarray(format='gray16le').astype(np.float32) * 0.001  # mm -> m
    rgb_np = rgb_frame.to_ndarray(format='rgb24')

    # 构造 RGBD 图像
    depth_o3d = o3d.geometry.Image(depth_np)
    rgb_o3d = o3d.geometry.Image(rgb_np)
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        rgb_o3d, depth_o3d, depth_scale=1.0, convert_rgb_to_intensity=False
    )

    # 生成点云（带颜色）
    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intrinsics)

    # 截取有效深度点
    points = np.asarray(pcd.points)
    mask = points[:, 2] < 2.0
    pcd = pcd.select_by_index(np.where(mask)[0])

    # 坐标变换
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
    points = np.asarray(pcd.points)
    rotated_points = (R @ points.T).T
    pcd.points = o3d.utility.Vector3dVector(rotated_points)

    pcd = pcd.voxel_down_sample(0.02)

    # 区域过滤
    points = np.asarray(pcd.points)
    # mask = (points[:, 0] > -0.55) & (points[:, 0] < 0.6) & \
    #        (points[:, 1] > 0.3) & (points[:, 1] < 0.8) & \
    #        (points[:, 2] > -0.85) & (points[:, 2] < -0.1)
    # filtered_pcd = pcd.select_by_index(np.where(mask)[0])

    filtered_pcd = points

    frame_idx = frame_idx + 1

    print(f"Frame {frame_idx}: {len(filtered_pcd.points)} points")
    pcd_filename = f"/home/zhiyuan/Project/solar/data/vis/{idx}/pointcloud_frame_{frame_idx}.ply"
    o3d.io.write_point_cloud(pcd_filename, filtered_pcd)

