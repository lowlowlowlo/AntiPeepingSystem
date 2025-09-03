from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtGui import QImage, QPixmap
from ultralytics import YOLO
from insightface.app import FaceAnalysis
import cv2
import numpy as np
import time
import threading


class YoloThread(QThread):
    frame_ready = Signal(QPixmap)
    alert_triggered = Signal()
    status_changed = Signal(str)  # 状态变化信号

    def __init__(self, owner_feat, focal_length, face_real_width=0.16,
                 cooldown_seconds=60, confirm_frames=50):
        super().__init__()
        self.owner_feat = owner_feat.astype(np.float32)
        self.focal_length = float(focal_length)
        self.face_real_width = float(face_real_width)
        self.cooldown_seconds = int(cooldown_seconds)
        self.confirm_frames = int(confirm_frames)

        self.running = True
        self.alert_active = False
        self.start_time = time.time()
        self.cooldown_until = 0.0

        # 连续帧统计
        self.owner_count = 0
        self.voyeur_count = 0

        # 最新帧缓存
        self._frame_lock = threading.Lock()
        self._latest_rgb = None

        # 状态缓存
        self._last_status = "passerby"

        # 模型
        self.model = YOLO('yolov8n.pt')  # YOLO 用于检测人

        self.arc = FaceAnalysis(
            name='buffalo_l',
            providers=['CPUExecutionProvider'],
            allowed_modules=['detection', 'recognition']
        )
        self.arc.prepare(ctx_id=-1, det_size=(320, 320))

        # 摄像头初始化（高分辨率 1280x720）
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def get_latest_rgb_frame(self):
        with self._frame_lock:
            if self._latest_rgb is None:
                return None
            return self._latest_rgb.copy()

    def is_facing_camera(self, face) -> bool:
        try:
            kps = face.kps
            left_eye, right_eye = kps[0], kps[1]
            eye_diff = abs(left_eye[1] - right_eye[1])
            eye_dist = np.linalg.norm(left_eye - right_eye)
            return eye_dist > 0 and (eye_diff < 0.1 * eye_dist)
        except Exception:
            return False

    def estimate_distance(self, face) -> float:
        """基于人脸宽度估距"""
        x1, _, x2, _ = face.bbox.astype(int)
        pixel_width = max(1, x2 - x1)
        return (self.face_real_width * self.focal_length) / float(pixel_width)

    def run(self):
        while self.running and self.cap.isOpened():
            ok, frame_bgr = self.cap.read()
            if not ok:
                break

            rgb_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            with self._frame_lock:
                self._latest_rgb = rgb_full

            results = self.model(frame_bgr, classes=[0])[0]  # YOLO 检测 person
            annotated_bgr = results.plot()

            status = "passerby"
            now = time.time()

            if now - self.start_time >= self.cooldown_seconds and now >= self.cooldown_until:
                rgb_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                faces = self.arc.get(rgb_full)

                has_owner = False
                has_voyeur = False

                # 遍历所有人脸
                for face in faces:
                    emb = face.normed_embedding
                    dist_feat = float(np.linalg.norm(self.owner_feat - emb))
                    cos_sim = float(np.dot(self.owner_feat, emb))

                    # 主人
                    if (dist_feat < 0.6) or (cos_sim > 0.85):
                        has_owner = True
                        continue

                    # 非主人 → 检查偷窥
                    distance_m = self.estimate_distance(face)
                    facing = self.is_facing_camera(face)

                    if facing:
                        # 结合人脸距离 + 上半身检测
                        if distance_m < 3.0:
                            has_voyeur = True

                # 遍历 YOLO 检测到的人体框，辅助判断
                for box in results.boxes:
                    cls_id = int(box.cls[0])
                    if cls_id == 0:  # person
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        height = y2 - y1
                        # 如果上半身较大，说明在 3m 内
                        if height > 150:  # 阈值可调
                            has_voyeur = True

                # 优先级判断
                if has_voyeur:
                    self.voyeur_count += 1
                    if self.voyeur_count >= self.confirm_frames:
                        status = "voyeur"
                        if not self.alert_active:
                            self.alert_active = True
                            self.alert_triggered.emit()
                elif has_owner:
                    self.owner_count += 1
                    if self.owner_count >= self.confirm_frames:
                        status = "owner"
                else:
                    self.owner_count = 0
                    self.voyeur_count = 0
                    status = "passerby"

            if status != self._last_status:
                self._last_status = status
                self.status_changed.emit(status)

            rgb_disp = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_disp.shape
            qimg = QImage(rgb_disp.data, w, h, ch * w, QImage.Format_RGB888).copy()
            self.frame_ready.emit(QPixmap.fromImage(qimg, Qt.NoFormatConversion))

    def reset_cooldown(self):
        self.cooldown_until = time.time() + self.cooldown_seconds
        self.alert_active = False
        self.owner_count = 0
        self.voyeur_count = 0
        self._last_status = "passerby"

    def stop(self):
        self.running = False
        try:
            self.cap.release()
        except Exception:
            pass
