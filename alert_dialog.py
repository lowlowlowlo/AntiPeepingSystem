from PySide6.QtWidgets import QDialog, QVBoxLayout, QLabel, QPushButton, QApplication
from PySide6.QtCore import Qt, QThread, Signal
from insightface.app import FaceAnalysis
import numpy as np


class RecognizeThread(QThread):
    result = Signal(bool)

    def __init__(self, owner_feat, rgb_frame, parent=None):
        super().__init__(parent)
        self.owner_feat = owner_feat
        self.rgb_frame = rgb_frame

    def run(self):
        app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
        app.prepare(ctx_id=-1, det_size=(320, 320))
        faces = app.get(self.rgb_frame)
        if not faces:
            self.result.emit(False)
            return
        # 如果画面中有任意主人 → 允许解除
        for face in faces:
            emb = face.normed_embedding
            dist = np.linalg.norm(self.owner_feat - emb)
            cos_sim = float(np.dot(self.owner_feat, emb))
            if (dist < 0.6) or (cos_sim > 0.85):
                self.result.emit(True)
                return
        self.result.emit(False)


class AlertDialog(QDialog):
    def __init__(self, owner_feat, parent=None):
        super().__init__(parent)
        self.owner_feat = owner_feat

        self.setWindowFlags(Qt.FramelessWindowHint |
                            Qt.WindowStaysOnTopHint |
                            Qt.Tool)
        self.setStyleSheet("background-color:red;color:white;")
        self.resize(360, 220)

        layout = QVBoxLayout(self)
        self.label = QLabel("疑似偷窥！请正视摄像头后点击“解除警报”")
        self.label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.label)

        self.btn = QPushButton("解除警报")
        self.btn.clicked.connect(self.unlock)
        layout.addWidget(self.btn)

        # 居中
        screen = QApplication.primaryScreen().geometry()
        self.move(screen.center().x() - self.width() // 2,
                  screen.center().y() - self.height() // 2)

    def unlock(self):
        self.label.setText("正在识别…")
        self.btn.setEnabled(False)
        th = getattr(self.parent(), "th", None)
        if th is None:
            self.label.setText("线程未就绪")
            self.btn.setEnabled(True)
            return
        rgb = th.get_latest_rgb_frame()
        if rgb is None:
            self.label.setText("当前无画面")
            self.btn.setEnabled(True)
            return

        self.worker = RecognizeThread(self.owner_feat, rgb, self)
        self.worker.result.connect(self.on_result)
        self.worker.start()

    def on_result(self, is_owner):
        if is_owner:
            th = getattr(self.parent(), "th", None)
            if th:
                th.reset_cooldown()
            self.accept()
        else:
            self.label.setText("未检测到主人，无法解除")
            self.btn.setEnabled(True)
