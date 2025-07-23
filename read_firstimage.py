import cv2
import os
import glob

# 顶层目录
root_folder = "data/tasks/shoes/random_demo/videos"  # 比如 data/videos/

# 遍历所有子文件夹
subfolders = sorted(glob.glob(os.path.join(root_folder, "*")))
idx = 1

for subfolder in subfolders:
    if os.path.isdir(subfolder):
        video_path = os.path.join(subfolder, "0.mp4")

        # 检查 0.mp4 是否存在
        if not os.path.exists(video_path):
            print(f"Warning: {video_path} does not exist.")
            continue

        # 打开视频
        cap = cv2.VideoCapture(video_path)
        success, frame = cap.read()  # 读取第一帧

        if success:
            # 保存第一帧
            output_path = f"data/vis/first/{idx}.png"
            cv2.imwrite(output_path, frame)
            print(f"Saved first frame to {output_path}")

            idx += 1
        else:
            print(f"Failed to read first frame of {video_path}")

        cap.release()

print("All videos processed!")
