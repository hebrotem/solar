import numpy as np
import open3d as o3d
import av
import os

for idx in range(34, 35):
    print("idx=", idx)
    # 视频路径
    folder_path = f"/home/zhiyuan/Project/solar/data/vis/{idx}"
    os.makedirs(folder_path, exist_ok=True)
    depth_video_path = f"/home/zhiyuan/Project/solar/data/0323_can/videos/{idx}/0_depth.mkv"

    # 相机内参
    intrinsics = o3d.camera.PinholeCameraIntrinsic()
    intrinsics.set_intrinsics(width=640, height=480, fx=596.335, fy=596.329, cx=314.648, cy=240.622)

    # 用 PyAV 读取 gray16le 视频帧
    container = av.open(depth_video_path)
    stream = container.streams.video[0]

    frame_idx = 0
    for frame in container.decode(stream):
        # 获取 depth ndarray（uint16）
        depth_image = frame.to_ndarray(format='gray16le')  # shape (H, W), dtype uint16

        # 将 uint16 转为 float32（单位：米）
        # 假设原始深度值单位是 mm
        depth = depth_image.astype(np.float32) * 0.001  # mm → m

        # 生成点云
        pcd = o3d.geometry.PointCloud.create_from_depth_image(
            o3d.geometry.Image(depth),
            intrinsics,
            depth_scale=1.0,
            stride=1
        )

        # 过滤原始深度
        points = np.asarray(pcd.points).copy()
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
        t = np.array([[0, 0, 0]])
        points = np.asarray(pcd.points)
        rotated_points = (R @ points.T).T + t
        pcd.points = o3d.utility.Vector3dVector(rotated_points)

        # 体素下采样
        voxel_size = 0.02
        pcd = pcd.voxel_down_sample(voxel_size)

        print("x_min = {}, x_max = {}".format(points[:, 0].min(), points[:, 0].max()))
        print("y_min = {}, y_max = {}".format(points[:, 1].min(), points[:, 1].max()))
        print("z_min = {}, z_max = {}".format(points[:, 2].min(), points[:, 2].max()))

        # 再次过滤感兴趣区域
        points = np.asarray(pcd.points).copy()
        X_MIN, X_MAX = -0.55, 0.4
        Y_MIN, Y_MAX = 0.3, 0.8
        Z_MIN, Z_MAX = -0.83, -0.1

        mask = (points[:, 0] > X_MIN) & (points[:, 0] < X_MAX) & \
            (points[:, 1] > Y_MIN) & (points[:, 1] < Y_MAX) & \
            (points[:, 2] > Z_MIN) & (points[:, 2] < Z_MAX)

        filtered_pcd = pcd.select_by_index(np.where(mask)[0])

        if len(filtered_pcd.points) == 0:
            print(f"Frame {frame_idx}: No points left after filtering.")
            # continue
            filtered_pcd.points = o3d.utility.Vector3dVector(np.array([[1.0, 1.0, 1.0]]))

        # z归一化着色
        points = np.asarray(filtered_pcd.points)
        z_min, z_max = points[:, 2].min(), points[:, 2].max()
        normalized_z = (points[:, 2] - z_min) / (z_max - z_min + 1e-6)
        colors = np.stack([normalized_z, np.zeros_like(normalized_z), 1 - normalized_z], axis=1)
        filtered_pcd.colors = o3d.utility.Vector3dVector(colors)

        print(f"Frame {frame_idx}: {len(filtered_pcd.points)} points")
        pcd_filename = f"/home/zhiyuan/Project/solar/data/vis/{idx}/pointcloud_frame_{frame_idx}.ply"
        o3d.io.write_point_cloud(pcd_filename, filtered_pcd)
        print(f"Saved: {pcd_filename}")

        frame_idx += 1

    print("Processing finished.")