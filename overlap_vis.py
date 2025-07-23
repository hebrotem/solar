import cv2
import os
import glob
import numpy as np

task = "shoes_leather"

# 设置文件夹
input_folder = f"data/vis/CP/{task}"
output_folder = "data/vis/ghost_outputs"
os.makedirs(output_folder, exist_ok=True)

# 读入所有图片
image_paths = sorted(glob.glob(os.path.join(input_folder, "*.png")))

assert len(image_paths) > 0, "没有找到任何图片"

# 读取背景图
bg_img = cv2.imread("data/vis/CP/background.png").astype(np.float32)

# 初始化累加器
accumulator = None
count = 0  # 用来记录总的权重，而不是简单数量

for idx, img_path in enumerate(image_paths):
    img = cv2.imread(img_path).astype(np.float32)

    if accumulator is None:
        accumulator = np.zeros_like(img)

    # 计算差异，生成mask
    diff = cv2.absdiff(img, bg_img)
    diff_gray = cv2.cvtColor(diff.astype(np.uint8), cv2.COLOR_BGR2GRAY)

    # 阈值处理，提取变化区域
    _, mask = cv2.threshold(diff_gray, 20, 1, cv2.THRESH_BINARY)  # 20可以调，1表示前景，0表示背景
    mask = mask[:, :, np.newaxis]  # 变成 [H, W, 1]，方便后面乘法

    # 加权累加
    weight_foreground = 4.0  # 前景3加大权重，比如加3倍
    weighted_img = img * (1 + (weight_foreground - 1) * mask)  # 背景乘1，前景乘weight_foreground

    accumulator += weighted_img
    count += (1 + (weight_foreground - 1) * mask)

# 平均化
final_img = accumulator / count
final_img = np.clip(final_img, 0, 255).astype(np.uint8)

# 保存最终结果
final_output = os.path.join(output_folder, f"{task}.png")
cv2.imwrite(final_output, final_img)
print(f"Saved enhanced ghost image: {final_output}")
