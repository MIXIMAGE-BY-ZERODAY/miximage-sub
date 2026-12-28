@echo off
chcp 65001 >nul
title Thai MV ^& Song Subtitle Studio - Local Server (127.0.0.1:8000)
cd /d "%~dp0"

echo ====================================================================
echo  🎵 Thai MV ^& Song Subtitle Studio — เซิร์ฟเวอร์ประมวลผลบนเครื่อง
echo  🌐 เปิดหน้าเว็บสตูดิโอได้ที่: http://127.0.0.1:8000
echo ====================================================================

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" server.py --host 127.0.0.1 --port 8000 --device auto
) else (
    python server.py --host 127.0.0.1 --port 8000 --device auto
)
pause
