@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [錯誤] 找不到虛擬環境 .venv，請先執行：
    echo   python -m venv .venv
    echo   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

if not exist ".env" (
    echo [錯誤] 找不到 .env 設定檔，請先複製 .env.example 為 .env 並填入 LINE 金鑰。
    pause
    exit /b 1
)

echo 正在啟動 FastAPI 伺服器 (Port 8000)...
start "LINE-Ollama FastAPI (Port 8000)" cmd /k ".\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000"

timeout /t 2 /nobreak >nul

echo 正在啟動 ngrok 通道...
start "ngrok Tunnel (Port 8000)" cmd /k "ngrok http 8000"

echo.
echo 已開啟兩個服務視窗！
echo 提醒：若 ngrok 網址有變動，請記得將新的 https://.../callback 更新至 LINE Developers Console。
pause
