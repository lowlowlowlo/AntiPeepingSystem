import sys
import os
import importlib.util

from app_logger import install_exception_hooks, log_event
from runtime_env import configure_runtime_environment

configure_runtime_environment(".")
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QSplashScreen


def _bootstrap_onnxruntime():
    spec = importlib.util.find_spec("onnxruntime")
    if spec is None or not spec.submodule_search_locations:
        return

    ort_dir = spec.submodule_search_locations[0]
    capi_dir = os.path.join(ort_dir, "capi")

    if hasattr(os, "add_dll_directory") and os.path.isdir(capi_dir):
        os.add_dll_directory(capi_dir)

    import onnxruntime  # noqa: F401


def _cleanup_owner_photo():
    try:
        owner_path = os.path.join(os.getcwd(), "photos", "owner.png")
        if os.path.exists(owner_path):
            os.remove(owner_path)
            log_event("owner_photo_deleted", path=owner_path)
    except Exception as exc:
        from app_logger import log_exception

        log_exception("owner_photo_delete_failed", exc)


if __name__ == "__main__":
    install_exception_hooks()
    _bootstrap_onnxruntime()

    from mainwindow import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("AntiPeeping")
    log_event("application_started")
    _cleanup_owner_photo()

    splash_pixmap = QPixmap(520, 260)
    splash_pixmap.fill(QColor("#0d1d34"))
    painter = QPainter(splash_pixmap)
    painter.setPen(QColor("#f7fbff"))
    painter.setFont(QFont("Microsoft YaHei", 22, QFont.Bold))
    painter.drawText(splash_pixmap.rect().adjusted(24, 55, -24, -120), Qt.AlignLeft | Qt.AlignTop, "AntiPeeping")
    painter.setPen(QColor("#a9c2dd"))
    painter.setFont(QFont("Microsoft YaHei", 11))
    painter.drawText(
        splash_pixmap.rect().adjusted(24, 110, -24, -70),
        Qt.AlignLeft | Qt.AlignTop,
        "Program is starting, loading interface and runtime environment...",
    )
    painter.end()

    splash = QSplashScreen(splash_pixmap)
    splash.setWindowFlag(Qt.WindowStaysOnTopHint)
    splash.show()
    splash.showMessage("Loading main window...", Qt.AlignLeft | Qt.AlignBottom, QColor("#d8e6f4"))
    app.processEvents()

    window = MainWindow()
    window.show()
    splash.finish(window)

    exit_code = app.exec()
    log_event("application_exited", exit_code=exit_code)
    _cleanup_owner_photo()
    sys.exit(exit_code)
