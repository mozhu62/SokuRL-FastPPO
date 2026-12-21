@echo off
setlocal
cd /d "%~dp0"
cmake -S . -B build -A Win32
if errorlevel 1 goto failed
cmake --build build --config Release --target SokuDataBridge
if errorlevel 1 goto failed
echo Build complete. DLL: build\monitor\Release\SokuDataBridge.dll
echo Close the game before replacing its existing SokuDataBridge.dll.
pause
exit /b 0
:failed
echo Build failed. Read the error above.
pause
exit /b 1
