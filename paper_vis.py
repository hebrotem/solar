import numpy as np
import open3d as o3d
import av
import os
import copy
import matplotlib.pyplot as plt
from PIL import Image

def plot_point_cloud(features, output_path):
    """
    Visualizes a 3D point cloud with RGB colors and saves as a PNG image.
    
    Args:
    - features: numpy array of shape (N, 6), containing xyz and rgb in [0, 1].
    - output_path: output image path.
    """
    fig = plt.figure(figsize=(5, 5), dpi=300)
    ax = fig.add_subplot(111, projection='3d')
    ax.set_facecolor('white')
    
    x, y, z = features[:, 0], features[:, 1], features[:, 2]
    colors = features[:, 3:6]
    ax.scatter(x, y, z, c=colors, s=1, alpha=1.0)

    ax.set_xlim([x.min(), x.max()])
    ax.set_ylim([y.min(), y.max()])
    ax.set_zlim([z.min(), z.max()])
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])
    ax.axis('off')
    ax.view_init(elev=30, azim=-100)
    
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
    plt.close(fig)

# 参数设置
idx = 9
folder_path = f"/home/zhiyuan/Project/solar/data/vis/{idx}"
os.makedirs(folder_path, exist_ok=True)
depth_video_path = f"data/tasks/stack/0325_stack_100/videos/{idx}/0_depth.mkv"
rgb_video_path = f"data/tasks/stack/0325_stack_100/videos/{idx}/0.mp4"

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

# 读取帧数据
for depth_frame, rgb_frame in zip(depth_container.decode(depth_stream), rgb_container.decode(rgb_stream)):
    if frame_idx % 5 != 0:
        frame_idx += 1
        continue

    # depth 和 rgb
    depth_np = depth_frame.to_ndarray(format='gray16le').astype(np.float32) * 0.001
    rgb_np = rgb_frame.to_ndarray(format='rgb24')

    # 创建 RGBD 图像
    depth_o3d = o3d.geometry.Image(depth_np)
    rgb_o3d = o3d.geometry.Image(rgb_np)
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        rgb_o3d, depth_o3d, depth_scale=1.0, convert_rgb_to_intensity=False
    )

    # 创建点云
    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intrinsics)

    # 深度裁剪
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
    rotated_points = (R @ np.asarray(pcd.points).T).T
    pcd.points = o3d.utility.Vector3dVector(rotated_points)

    # 下采样
    pcd = pcd.voxel_down_sample(0.007)

    # 空间裁剪
    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)
    mask = (points[:, 0] > -0.55) & (points[:, 0] < 0.4) & \
           (points[:, 1] > 0.3) & (points[:, 1] < 0.8) & \
           (points[:, 2] > -0.835) & (points[:, 2] < -0.1)
    indices = np.where(mask)[0]

    if len(indices) == 0:
        frame_idx += 1
        continue

    points = points[indices]
    colors = colors[indices]

    # 合并 xyz + rgb 为 (N, 6)
    features = np.concatenate([points, colors], axis=1)

    # 保存图片
    output_path = os.path.join(folder_path, f"{frame_idx}.png")
    plot_point_cloud(features, output_path)

    rgb_image = Image.fromarray(rgb_np)  # rgb_np 是 (H, W, 3)，类型为 uint8
    rgb_image.save(os.path.join(folder_path, f"{frame_idx}_rgb.png"), dpi=(300, 300))

    selected_pcds.append(features)
    frame_idx += 1

print(f"✅ Selected {len(selected_pcds)} frames and saved visualizations.")
