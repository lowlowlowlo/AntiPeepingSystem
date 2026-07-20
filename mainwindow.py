import os
import time

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app_logger import log_event, log_exception
from monitor import MonitorWindow


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("防窥监测预警系统")
        self.resize(1080, 680)

        self.owner_feat = None
        self.focal_length = None
        self.monitor_win = None
        self.face_app = None

        self.photo_dir = os.path.join(os.getcwd(), "photos")
        os.makedirs(self.photo_dir, exist_ok=True)
        self.owner_img_path = os.path.join(self.photo_dir, "owner.png")
        self.default_img_path = os.path.join(self.photo_dir, "user.png")

        self._build_ui()
        self._set_preview(self.default_img_path)
        self._set_state("等待设置主人信息", "请先采集主人照片并完成标定。")
        log_event("main_window_ready")

    def _ensure_face_app(self) -> bool:
        if self.face_app is not None:
            return True

        try:
            log_event("face_app_loading_started", scene="owner_capture")
            self.face_app = FaceAnalysis(
                name="buffalo_l",
                providers=["CPUExecutionProvider"],
                allowed_modules=["detection", "recognition"],
            )
            self.face_app.prepare(ctx_id=-1, det_size=(320, 320))
            log_event("face_app_loading_finished", scene="owner_capture")
            return True
        except Exception as exc:
            self.face_app = None
            log_exception("face_app_loading_failed", exc, scene="owner_capture")
            self._set_state("模型加载失败", "人脸模型初始化失败，请检查依赖环境和日志。")
            return False

    def _build_ui(self):
        root = QWidget(self)
        self.setCentralWidget(root)

        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(28, 28, 28, 28)
        root_layout.setSpacing(24)

        self.setStyleSheet(
            """
            QMainWindow {
                background:qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #07111f, stop:0.55 #0d1d34, stop:1 #12385d);
            }
            QLabel {
                color:#e7eefc;
            }
            QFrame#card {
                background:rgba(11, 24, 42, 0.86);
                border:1px solid rgba(144, 180, 255, 0.18);
                border-radius:24px;
            }
            QFrame#preview {
                background:rgba(4, 12, 22, 0.72);
                border:1px solid rgba(144, 180, 255, 0.22);
                border-radius:20px;
            }
            QPushButton {
                min-height:48px;
                border:none;
                border-radius:14px;
                font-size:16px;
                font-weight:600;
                padding:0 18px;
            }
            QPushButton#primary {
                background:#47c27a;
                color:#082114;
            }
            QPushButton#primary:hover {
                background:#5bd48b;
            }
            QPushButton#secondary {
                background:#5fb5ff;
                color:#06192b;
            }
            QPushButton#secondary:hover {
                background:#78c2ff;
            }
            QPushButton:disabled {
                background:#4b6078;
                color:#c8d3e0;
            }
            """
        )

        left_card = QFrame()
        left_card.setObjectName("card")
        right_card = QFrame()
        right_card.setObjectName("card")
        root_layout.addWidget(left_card, 7)
        root_layout.addWidget(right_card, 5)

        for card in (left_card, right_card):
            shadow = QGraphicsDropShadowEffect(self)
            shadow.setBlurRadius(40)
            shadow.setOffset(0, 18)
            shadow.setColor(QColor(0, 0, 0, 90))
            card.setGraphicsEffect(shadow)

        left_layout = QVBoxLayout(left_card)
        left_layout.setContentsMargins(28, 28, 28, 28)
        left_layout.setSpacing(18)

        title = QLabel("防窥监测预警系统")
        title.setStyleSheet("font-size:30px;font-weight:700;color:#f7fbff;")
        subtitle = QLabel("结合 YOLO 与 ArcFace 的桌面监测方案")
        subtitle.setStyleSheet("font-size:15px;color:#9fb5d1;")
        left_layout.addWidget(title)
        left_layout.addWidget(subtitle)

        preview = QFrame()
        preview.setObjectName("preview")
        preview_layout = QVBoxLayout(preview)
        preview_layout.setContentsMargins(16, 16, 16, 16)

        self.labelImage = QLabel("暂无主人照片")
        self.labelImage.setAlignment(Qt.AlignCenter)
        self.labelImage.setMinimumSize(420, 380)
        self.labelImage.setStyleSheet(
            "font-size:18px;color:#8fa5c2;border-radius:16px;background:rgba(8, 17, 31, 0.55);"
        )
        preview_layout.addWidget(self.labelImage)
        left_layout.addWidget(preview, 1)

        self.hint_label = QLabel("提示：采集主人信息时，请正视摄像头并保持约 50cm 距离。")
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet("font-size:14px;color:#8aa4c7;")
        left_layout.addWidget(self.hint_label)

        right_layout = QVBoxLayout(right_card)
        right_layout.setContentsMargins(28, 28, 28, 28)
        right_layout.setSpacing(18)

        info_title = QLabel("系统状态")
        info_title.setStyleSheet("font-size:22px;font-weight:700;color:#f7fbff;")
        right_layout.addWidget(info_title)

        self.status_badge = QLabel()
        self.status_badge.setAlignment(Qt.AlignCenter)
        self.status_badge.setMinimumHeight(44)
        self.status_badge.setStyleSheet(
            "background:rgba(67, 196, 126, 0.18);border:1px solid rgba(67, 196, 126, 0.34);"
            "border-radius:14px;font-size:16px;font-weight:600;color:#dff7e8;padding:8px 14px;"
        )
        right_layout.addWidget(self.status_badge)

        self.desc_label = QLabel()
        self.desc_label.setWordWrap(True)
        self.desc_label.setStyleSheet("font-size:15px;color:#b7c7dc;line-height:1.5;")
        right_layout.addWidget(self.desc_label)

        feature_frame = QFrame()
        feature_frame.setObjectName("preview")
        feature_layout = QVBoxLayout(feature_frame)
        feature_layout.setContentsMargins(18, 18, 18, 18)
        feature_layout.setSpacing(12)

        for text in (
            "全链路日志：记录报警触发、解除、强制退出和异常堆栈。",
            "稳态识别：主人优先判定，连续帧投票抑制短时误报。",
            "监测增强：结合人脸、朝向、距离和 YOLO 人体框辅助分析。",
        ):
            label = QLabel(text)
            label.setWordWrap(True)
            label.setStyleSheet("font-size:14px;color:#d8e3f4;")
            feature_layout.addWidget(label)

        right_layout.addWidget(feature_frame)
        right_layout.addStretch(1)

        self.btnUpload = QPushButton("采集主人信息")
        self.btnUpload.setObjectName("secondary")
        self.btnStart = QPushButton("启动实时监测")
        self.btnStart.setObjectName("primary")
        self.btnUpload.clicked.connect(self.capture_owner)
        self.btnStart.clicked.connect(self.start_monitor)

        right_layout.addWidget(self.btnUpload)
        right_layout.addWidget(self.btnStart)

    def _set_preview(self, image_path: str):
        pixmap = QPixmap(image_path)
        if pixmap.isNull():
            self.labelImage.setPixmap(QPixmap())
            self.labelImage.setText("暂无主人照片")
            return

        self.labelImage.setText("")
        self.labelImage.setPixmap(
            pixmap.scaled(
                self.labelImage.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        current = self.owner_img_path if os.path.exists(self.owner_img_path) else self.default_img_path
        self._set_preview(current)

    def _set_state(self, title: str, description: str):
        self.status_badge.setText(title)
        self.desc_label.setText(description)

    def capture_owner(self):
        self._set_state("正在采集主人信息", "请正视摄像头并保持约 50cm 距离，采集中请稍候。")
        QApplication.processEvents()

        if not self._ensure_face_app():
            return

        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            log_event("owner_capture_failed", reason="camera_open_failed")
            self._set_state("采集失败", "无法打开摄像头，请检查设备连接。")
            return

        embeddings = []
        focal_samples = []
        best_frame = None
        best_area = 0.0
        start_time = time.time()
        log_event("owner_capture_started")

        try:
            for _ in range(16):
                ok, frame = cap.read()
                if not ok:
                    continue

                faces = self.face_app.get(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if not faces:
                    time.sleep(0.05)
                    continue

                face = max(
                    faces,
                    key=lambda item: float((item.bbox[2] - item.bbox[0]) * (item.bbox[3] - item.bbox[1])),
                )
                embeddings.append(face.normed_embedding.astype(np.float32))

                x1, _, x2, _ = face.bbox.astype(int)
                pixel_width = max(1, x2 - x1)
                focal_samples.append((pixel_width * 0.5) / 0.16)

                area = float((face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]))
                if area > best_area:
                    best_area = area
                    best_frame = frame.copy()

                time.sleep(0.04)
        except Exception as exc:
            log_exception("owner_capture_exception", exc)
            self._set_state("采集异常", "采集主人信息时发生异常，请查看日志。")
            return
        finally:
            cap.release()

        if len(embeddings) < 3 or best_frame is None:
            log_event("owner_capture_failed", reason="face_not_stable", collected_frames=len(embeddings))
            self._set_state("采集失败", "未稳定检测到主人正脸，请调整姿态后重试。")
            return

        owner_feat = np.mean(np.stack(embeddings, axis=0), axis=0)
        owner_feat = owner_feat / np.linalg.norm(owner_feat)
        self.owner_feat = owner_feat.astype(np.float32)
        self.focal_length = float(np.mean(focal_samples))

        cv2.imwrite(self.owner_img_path, best_frame)
        self._set_preview(self.owner_img_path)
        self._set_state(
            "主人信息已就绪",
            f"完成 {len(embeddings)} 帧特征融合，标定焦距约 {self.focal_length:.1f}px，可启动实时监测。",
        )
        log_event(
            "owner_capture_succeeded",
            collected_frames=len(embeddings),
            focal_length=f"{self.focal_length:.2f}",
            duration=f"{time.time() - start_time:.2f}s",
        )

    def start_monitor(self):
        if self.owner_feat is None or self.focal_length is None:
            self._set_state("无法启动监测", "请先采集主人信息后再启动监测。")
            log_event("monitor_start_rejected", reason="owner_not_ready")
            return

        if self.monitor_win is None or not self.monitor_win.isVisible():
            self.monitor_win = MonitorWindow(
                owner_feat=self.owner_feat,
                focal_length=self.focal_length,
                cooldown_seconds=5,
                confirm_frames=10,
            )

        self._set_state("监测运行中", "系统正在持续分析画面中的主人、路人与可疑入侵者。")
        log_event("monitor_window_opened")
        self.monitor_win.show()
        self.monitor_win.raise_()
