import cv2
import numpy as np
import time


class USBRecorder:
    def __init__(self, camera_id=0, resolution=(240, 320), is_debug=False):
        """
        Args:
            camera_id: 通常为0，如果你有多个摄像头可以设为1, 2, ...
            resolution: 图像的尺寸 (H, W)
            is_debug: 是否输出调试信息
        """
        self.camera_id = camera_id
        self.resolution = resolution
        self.is_debug = is_debug

        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {camera_id}")

        # 设置分辨率
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[1])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[0])

        # 初始化观测变量
        self.image_obs = None
        self.image_secs = None
        self.image_nsecs = None

        # 等待摄像头启动
        time.sleep(0.5)
        self.update()

    def update(self):
        """
        从相机读取一帧图像，并更新 image_obs 与时间戳。
        """
        ret, frame = self.cap.read()
        if not ret:
            raise RuntimeError("Failed to read image from camera")

        if self.is_debug:
            print(f"[DEBUG] Got image with shape: {frame.shape}")

        # 强制转换为指定分辨率
        frame = cv2.resize(frame, (self.resolution[1], self.resolution[0]))

        # 获取当前时间戳
        now = time.time()
        secs = int(now)
        nsecs = int((now - secs) * 1e9)

        # 更新观测
        self.image_obs = frame.astype(np.uint8)
        self.image_secs = secs
        self.image_nsecs = nsecs

    def get_obs(self):
        """
        获取当前图像观测结果。
        Returns:
            dict: 包含'image'键的观测字典
        """
        self.update()
        return {"image": self.image_obs}

    def release(self):
        self.cap.release()


if __name__ == "__main__":
    recorder = USBRecorder(camera_id=0, resolution=(240, 320), is_debug=True)
    for _ in range(5):
        obs = recorder.get_obs()
        print("Got image of shape:", obs["image"].shape)
        time.sleep(1)
    recorder.release()
