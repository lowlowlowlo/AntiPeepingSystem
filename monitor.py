import os
import logging
from PySide6.QtWidgets import QMainWindow, QLabel
from PySide6.QtCore import Qt
from yolo_thread import YoloThread

# 确保 log 目录存在
log_dir = os.path.join(os.getcwd(), "log")
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, "monitor.log")

# 日志配置：只在异常退出时记录
logging.basicConfig(filename=log_file, level=logging.INFO,
                    format="%(asctime)s - %(message)s")


class MonitorWindow(QMainWindow):
    def __init__(self, owner_feat, focal_length, cooldown_seconds=60, confirm_frames=50):
        super().__init__()
        self.setWindowTitle("实时监控")
        self.setWindowFlags(Qt.Window)
        self.showMaximized()

        self.label = QLabel()
        self.label.setScaledContents(True)
        self.setCentralWidget(self.label)

        self.status_label = QLabel("Status: passerby", self)
        self.status_label.setStyleSheet(
            "background-color: rgba(0,0,0,150); color: white; font-size: 18px; padding: 4px;"
        )
        self.status_label.resize(200, 40)
        self.status_label.move(self.width() - 210, self.height() - 50)

        self.resizeEvent = self._on_resize

        self.th = YoloThread(owner_feat,
                             focal_length=focal_length,
                             cooldown_seconds=cooldown_seconds,
                             confirm_frames=confirm_frames)
        self.th.frame_ready.connect(self.label.setPixmap)
        self.th.alert_triggered.connect(self.show_alert)
        self.th.status_changed.connect(self.update_status)
        self.th.start()

    def _on_resize(self, event):
        self.status_label.move(self.width() - 210, self.height() - 50)
        event.accept()

    def update_status(self, status: str):
        self.status_label.setText(f"Status: {status}")

    def show_alert(self):
        from alert_dialog import AlertDialog
        dlg = AlertDialog(self.th.owner_feat, self)
        dlg.exec()

    def keyPressEvent(self, event):
        """允许强制退出"""
        if event.key() == Qt.Key_Escape:
            logging.error("用户强制退出系统（异常退出）")
            self.close()

    def closeEvent(self, e):
        if hasattr(self, "th"):
            self.th.stop()
        # 只有异常退出才写日志，正常退出不记录
        super().closeEvent(e)
