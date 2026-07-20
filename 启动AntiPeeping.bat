@echo off
setlocal

set "PROJECT_DIR=E:\QT\workspace\AntiPeeping"
cd /d "%PROJECT_DIR%"

if exist "C:\Users\ay\AppData\Local\Programs\Python\Python311\pythonw.exe" (
    start "" "C:\Users\ay\AppData\Local\Programs\Python\Python311\pythonw.exe" "%PROJECT_DIR%\main.py"
    exit /b 0
)

if exist "C:\WINDOWS\py.exe" (
    start "" C:\WINDOWS\py.exe -3.11 "%PROJECT_DIR%\main.py"
    exit /b 0
)

python "%PROJECT_DIR%\main.py"
