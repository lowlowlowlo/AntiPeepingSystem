from PySide6.QtWidgets import QMainWindow, QMessageBox
from PySide6.QtGui import QPixmap, QFont
from PySide6.QtUiTools import QUiLoader
from PySide6.QtCore import QFile, Qt
from monitor import MonitorWindow
from insightface.app import FaceAnalysis
import cv2
import numpy as np
import os


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        loader = QUiLoader()
        self.ui = loader.load(QFile("mainwindow.ui"), self)
        self.setCentralWidget(self.ui)
        self.setWindowTitle("防窥系统")
        self.resize(700, 400)

        self.ui.labelImage.setPixmap(
                    QPixmap(r"E:\QT\workspace\AntiPeeping\photos\user.png").scaled(
                        self.ui.labelImage.size(), Qt.KeepAspectRatio))

        # 改为获取人物按钮
        self.ui.btnUpload.setText("获取人物")
        self.ui.btnUpload.clicked.connect(self.capture_owner)
        self.ui.btnStart.clicked.connect(self.start_monitor)

        self.owner_feat = None
        self.focal_length = None
        self.monitor_win = None

        # 确保存储目录
        self.photo_dir = os.path.join(os.getcwd(), "photos")
        os.makedirs(self.photo_dir, exist_ok=True)
        self.owner_img_path = os.path.join(self.photo_dir, "owner.png")

    def capture_owner(self):
        # 大字体提示，带确定/取消
        msg = QMessageBox(self)
        msg.setWindowTitle("提示")
        msg.setText("请正对摄像头，与屏幕保持约50cm距离")
        msg.setIcon(QMessageBox.Information)
        msg.setStandardButtons(QMessageBox.Ok | QMessageBox.Cancel)
        msg.setDefaultButton(QMessageBox.Ok)

        ret = msg.exec()
        if ret == QMessageBox.Cancel:
            return  # 用户取消，不拍照

        # 用户点击确定后再拍照
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        ok, frame = cap.read()
        cap.release()

        if not ok:
            QMessageBox.warning(self, "错误", "无法从摄像头获取画面")
            return

        # 保存照片
        cv2.imwrite(self.owner_img_path, frame)

        # 提取人脸特征
        arc = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
        arc.prepare(ctx_id=-1, det_size=(320, 320))
        faces = arc.get(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if not faces:
            QMessageBox.warning(self, "提示", "未检测到人脸，请重试")
            return

        face = faces[0]
        self.owner_feat = face.normed_embedding.astype(np.float32)

        # 计算焦距 f
        x1, y1, x2, y2 = face.bbox.astype(int)
        pixel_width = x2 - x1
        known_distance = 0.5  # 50cm
        known_width = 0.16    # 人脸实际宽度 16cm
        self.focal_length = (pixel_width * known_distance) / known_width

        print(f"标定完成: f={self.focal_length:.2f}px")

        # QLabel 显示 owner 图像
        self.ui.labelImage.setPixmap(
                    QPixmap(self.owner_img_path).scaled(
                        self.ui.labelImage.size(), Qt.KeepAspectRatio))

        QMessageBox.information(self, "提示", "主人已设置成功！")

    def start_monitor(self):
        if self.owner_feat is None or self.focal_length is None:
            QMessageBox.warning(self, "提示", "请先获取人物！")
            return
        if self.monitor_win is None or not self.monitor_win.isVisible():
            # 冷却时间可以改，比如 30、120
            self.monitor_win = MonitorWindow(owner_feat=self.owner_feat,
                                             focal_length=self.focal_length,
                                             cooldown_seconds=0)
        self.monitor_win.show()
        self.monitor_win.raise_()
