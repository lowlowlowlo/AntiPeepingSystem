import os

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QFrame, QGraphicsDropShadowEffect, QLabel, QMainWindow, QVBoxLayout, QWidget

from app_logger import log_event
from yolo_thread import YoloThread


class MonitorWindow(QMainWindow):
    def __init__(self, owner_feat, focal_length, cooldown_seconds=60, confirm_frames=50):
        super().__init__()
        self.setWindowTitle("实时监测")
        self.setWindowFlags(Qt.Window)
        self._forced_exit = False

        root = QWidget(self)
        root.setStyleSheet(
            """
            QWidget {
                background:qradialgradient(cx:0.15, cy:0.12, radius:1.2,
                    fx:0.15, fy:0.12, stop:0 #173859, stop:0.42 #0b1626, stop:1 #02050a);
            }
            QLabel {
                color:#e7eefc;
            }
            QFrame#videoStage {
                background:rgba(7, 14, 24, 0.55);
                border:1px solid rgba(125, 164, 220, 0.16);
                border-radius:26px;
            }
            QFrame#overlay {
                background:qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 rgba(8, 24, 42, 212), stop:1 rgba(20, 56, 93, 186));
                border:1px solid rgba(154, 201, 255, 0.28);
                border-radius:20px;
            }
            """
        )
        self.setCentralWidget(root)

        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(22, 22, 22, 22)
        root_layout.setSpacing(0)

        self.video_stage = QFrame()
        self.video_stage.setObjectName("videoStage")
        root_layout.addWidget(self.video_stage, 1)

        self.label = QLabel(self.video_stage)
        self.label.setScaledContents(True)
        self.label.setStyleSheet("border-radius:22px;background:#07101b;")

        self.panel = QFrame(self.video_stage)
        self.panel.setObjectName("overlay")

        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(32)
        shadow.setOffset(0, 12)
        shadow.setColor(QColor(0, 0, 0, 92))
        self.panel.setGraphicsEffect(shadow)

        self.title_label = QLabel("实时防窥监测", self.panel)
        self.title_label.setStyleSheet("font-size:20px;font-weight:700;color:#f8fbff;")

        self.status_label = QLabel("状态：正在准备监测...", self.panel)
        self.status_label.setStyleSheet("font-size:16px;color:#d5e6fb;")

        self.tip_label = QLabel("模型加载和摄像头初始化期间会稍有等待，首帧出现后即表示监测已开始。", self.panel)
        self.tip_label.setWordWrap(True)
        self.tip_label.setStyleSheet("font-size:13px;color:#acc6e4;")

        self.loading_panel = QFrame(self.video_stage)
        self.loading_panel.setObjectName("overlay")
        shadow2 = QGraphicsDropShadowEffect(self)
        shadow2.setBlurRadius(28)
        shadow2.setOffset(0, 10)
        shadow2.setColor(QColor(0, 0, 0, 88))
        self.loading_panel.setGraphicsEffect(shadow2)

        self.loading_title = QLabel("系统正在启动", self.loading_panel)
        self.loading_title.setStyleSheet("font-size:22px;font-weight:700;color:#f8fbff;")
        self.loading_text = QLabel("正在准备模型与摄像头，请稍候...", self.loading_panel)
        self.loading_text.setWordWrap(True)
        self.loading_text.setStyleSheet("font-size:14px;color:#d5e6fb;")

        self.th = YoloThread(
            owner_feat,
            focal_length=focal_length,
            cooldown_seconds=cooldown_seconds,
            confirm_frames=confirm_frames,
        )
        self.th.frame_ready.connect(self.update_frame)
        self.th.alert_triggered.connect(self.show_alert)
        self.th.status_changed.connect(self.update_status)
        self.th.loading_changed.connect(self.set_loading_state)
        self.th.start()

        log_event(
            "monitor_started",
            cooldown_seconds=cooldown_seconds,
            confirm_frames=confirm_frames,
            workdir=os.getcwd(),
        )

    def resizeEvent(self, event):
        self.label.setGeometry(8, 8, self.video_stage.width() - 16, self.video_stage.height() - 16)

        panel_width = min(480, max(330, self.video_stage.width() // 3))
        self.panel.setGeometry(24, 24, panel_width, 110)
        self.title_label.setGeometry(18, 14, panel_width - 36, 28)
        self.status_label.setGeometry(18, 46, panel_width - 36, 24)
        self.tip_label.setGeometry(18, 72, panel_width - 36, 28)

        loading_width = min(460, max(320, self.video_stage.width() // 2))
        loading_height = 124
        self.loading_panel.setGeometry(
            (self.video_stage.width() - loading_width) // 2,
            (self.video_stage.height() - loading_height) // 2,
            loading_width,
            loading_height,
        )
        self.loading_title.setGeometry(22, 18, loading_width - 44, 30)
        self.loading_text.setGeometry(22, 58, loading_width - 44, 42)
        super().resizeEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        try:
            self.resizeEvent(None)
        except Exception:
            pass

    def update_status(self, status: str):
        status_map = {
            "owner": "状态：主人在场",
            "voyeur": "状态：检测到可疑旁观者",
            "passerby": "状态：当前为普通场景",
            "cooldown": "状态：报警解除后冷却中",
            "startup_failed": "状态：启动失败",
        }
        self.status_label.setText(status_map.get(status, f"状态：{status}"))

    def set_loading_state(self, is_loading: bool, message: str):
        self.loading_text.setText(message or "正在接收实时画面...")
        self.loading_panel.setVisible(is_loading)
        if is_loading:
            self.loading_panel.raise_()

    def update_frame(self, pixmap):
        self.label.setPixmap(pixmap)
        if self.loading_panel.isVisible():
            self.loading_panel.hide()

    def show_alert(self, payload: dict):
        from alert_dialog import AlertDialog

        dialog = AlertDialog(self.th.owner_feat, payload, self)
        dialog.exec()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self._forced_exit = True
            log_event("monitor_forced_exit", source="escape_key")
            self.close()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event):
        if hasattr(self, "th"):
            self.th.stop()
        log_event("monitor_closed", forced=self._forced_exit)
        super().closeEvent(event)
