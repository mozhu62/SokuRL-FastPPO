@echo off
chcp 65001 >nul
setlocal
set "ROOT=%~dp0.."
cd /d "%ROOT%"

echo ============================================================
echo   SokuRL-FastPPO Web Control Panel
echo   URL: http://127.0.0.1:12380
echo ============================================================
echo.

if "%SOKU_GAME_EXE%"=="" (
    echo [Tip] You can set SOKU_GAME_EXE=C:\path\to\th123\th123.exe before launching,
    echo       or configure the game path directly inside the Web UI.
    echo.
)

python "%~dp0soku_web_panel.py" %*
pause
