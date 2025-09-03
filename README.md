# AntiPeepingSystem

QT+python+opencv开发的防偷窥系统

该程序运行需在QT项目使用的python解释器中下载以下内容：
numpy                   2.2.6
opencv-python           4.8.1.78
opencv-python-headless  4.12.0.88
PySide6                 6.5.3

并且下载检测模型：https://huggingface.co/MonsterMMORPG/tools/resolve/main/det_10g.onnx
以及glintr100.onnx：https://huggingface.co/MonsterMMORPG/tools/resolve/main/glintr100.onnx?download=true

下载后放在 Windows: C:\Users\<用户名>\.insightface\models\glintr100\glintr100.onnx（det_10g.onnx）中
#同文件目录下
=======
QT+python开发的防偷窥系统
