@echo off
setlocal
if "%VS2022_VCVARS64%"=="" (
    if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" (
        call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
    )
) else (
    call "%VS2022_VCVARS64%" >nul
)
cd /d "%~dp0"
cl /nologo /O2 /arch:AVX2 /EHsc /LD SokuFastObs.cpp /Fe:"%~dp0..\..\SokuFastObs.dll" /Fo:SokuFastObs.obj
if errorlevel 1 exit /b 1
echo Built SokuFastObs.dll successfully.
