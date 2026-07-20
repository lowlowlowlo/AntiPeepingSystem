import numpy as np
from insightface.app import FaceAnalysis
from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from app_logger import log_event, log_exception


class RecognizeThread(QThread):
    result = Signal(bool, dict)

    def __init__(self, owner_feat, rgb_frame, parent=None):
        super().__init__(parent)
        self.owner_feat = owner_feat
        self.rgb_frame = rgb_frame

    def run(self):
        try:
            app = FaceAnalysis(
                name="buffalo_l",
                providers=["CPUExecutionProvider"],
                allowed_modules=["detection", "recognition"],
            )
            app.prepare(ctx_id=-1, det_size=(320, 320))
            faces = app.get(self.rgb_frame)
            if not faces:
                self.result.emit(False, {"faces_detected": 0})
                return

            best_dist = None
            best_cos = None
            for face in faces:
                emb = face.normed_embedding.astype(np.float32)
                dist = float(np.linalg.norm(self.owner_feat - emb))
                cos_distance = float(1.0 - np.dot(self.owner_feat, emb))
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best_cos = cos_distance
                if dist <= 0.78 or cos_distance <= 0.26:
                    self.result.emit(
                        True,
                        {
                            "faces_detected": len(faces),
                            "best_dist": f"{dist:.3f}",
                            "best_cos_distance": f"{cos_distance:.3f}",
                        },
                    )
                    return

            self.result.emit(
                False,
                {
                    "faces_detected": len(faces),
                    "best_dist": f"{best_dist:.3f}" if best_dist is not None else "N/A",
                    "best_cos_distance": f"{best_cos:.3f}" if best_cos is not None else "N/A",
                },
            )
        except Exception as exc:
            log_exception("alert_owner_recognition_failed", exc)
            self.result.emit(False, {"error": str(exc)})


class AlertDialog(QDialog):
    def __init__(self, owner_feat, context=None, parent=None):
        super().__init__(parent)
        self.owner_feat = owner_feat
        self.context = context or {}

        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.resize(520, 320)
        self.setStyleSheet(
            """
            QFrame#shell {
                background:qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 rgba(85, 13, 20, 245), stop:1 rgba(150, 28, 37, 245));
                border:1px solid rgba(255, 220, 220, 0.22);
                border-radius:24px;
            }
            QLabel {
                color:#fff5f5;
            }
            QPushButton {
                min-height:46px;
                border:none;
                border-radius:14px;
                font-size:16px;
                font-weight:600;
                padding:0 18px;
            }
            QPushButton#unlock {
                background:#fff4f0;
                color:#701a1a;
            }
            QPushButton#unlock:hover {
                background:#ffffff;
            }
            QPushButton#close {
                background:rgba(255,255,255,0.16);
                color:#fff5f5;
            }
            """
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)

        shell = QFrame()
        shell.setObjectName("shell")
        layout = QVBoxLayout(shell)
        layout.setContentsMargins(26, 24, 26, 24)
        layout.setSpacing(14)

        title = QLabel("检测到可疑入侵者")
        title.setStyleSheet("font-size:28px;font-weight:700;")
        layout.addWidget(title)

        self.label = QLabel("请主人正视摄像头后解除警报，系统会将本次报警事件完整写入日志。")
        self.label.setWordWrap(True)
        self.label.setStyleSheet("font-size:16px;line-height:1.5;color:#ffdede;")
        layout.addWidget(self.label)

        detail_text = (
            f"参考信息：陌生人距离={self.context.get('stranger_distance_m', 'N/A')}m，"
            f"主人最优距离特征差={self.context.get('best_owner_dist', 'N/A')}。"
        )
        self.detail_label = QLabel(detail_text)
        self.detail_label.setWordWrap(True)
        self.detail_label.setStyleSheet("font-size:13px;color:#ffd0d0;")
        layout.addWidget(self.detail_label)

        button_row = QHBoxLayout()
        self.btn = QPushButton("解除警报")
        self.btn.setObjectName("unlock")
        self.btn.clicked.connect(self.unlock)
        self.force_btn = QPushButton("关闭弹窗")
        self.force_btn.setObjectName("close")
        self.force_btn.clicked.connect(self.reject)
        button_row.addWidget(self.btn)
        button_row.addWidget(self.force_btn)
        layout.addLayout(button_row)

        root.addWidget(shell)

        screen = QApplication.primaryScreen().geometry()
        self.move(screen.center().x() - self.width() // 2, screen.center().y() - self.height() // 2)
        log_event("alert_dialog_opened", **self.context)

    def unlock(self):
        self.label.setText("正在进行主人身份校验，请保持正视摄像头。")
        self.btn.setEnabled(False)
        self.force_btn.setEnabled(False)

        thread = getattr(self.parent(), "th", None)
        if thread is None:
            self.label.setText("监测线程未准备完成，暂时无法解除警报。")
            self.btn.setEnabled(True)
            self.force_btn.setEnabled(True)
            log_event("alert_unlock_failed", reason="thread_missing")
            return

        rgb = thread.get_latest_rgb_frame()
        if rgb is None:
            self.label.setText("当前没有可用画面，请稍后重试。")
            self.btn.setEnabled(True)
            self.force_btn.setEnabled(True)
            log_event("alert_unlock_failed", reason="frame_missing")
            return

        self.worker = RecognizeThread(self.owner_feat, rgb, self)
        self.worker.result.connect(self.on_result)
        self.worker.start()

    def on_result(self, is_owner, detail):
        if is_owner:
            thread = getattr(self.parent(), "th", None)
            if thread:
                thread.reset_cooldown()
            log_event("alert_unlock_succeeded", **detail)
            self.accept()
            return

        self.label.setText("未识别到主人，警报保持开启。请调整姿态后再次尝试。")
        self.detail_label.setText(
            "识别结果："
            f" 检测到人脸 {detail.get('faces_detected', 'N/A')} 个，"
            f"最优特征差 {detail.get('best_dist', 'N/A')}，"
            f"最优余弦距离 {detail.get('best_cos_distance', 'N/A')}。"
        )
        self.btn.setEnabled(True)
        self.force_btn.setEnabled(True)
        log_event("alert_unlock_failed", **detail)

    def reject(self):
        log_event("alert_forced_closed")
        super().reject()
