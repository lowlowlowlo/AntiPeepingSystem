import sys, os
from PySide6.QtWidgets import QApplication
from mainwindow import MainWindow   # 由 .ui 自动生成

if __name__ == '__main__':
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())

