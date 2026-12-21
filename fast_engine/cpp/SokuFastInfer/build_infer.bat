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
cl /nologo /O2 /Ob2 /Oi /Ot /arch:AVX2 /LD /EHsc SokuFastInfer.cpp /Fe:"%~dp0..\..\SokuFastInfer.dll" /Fo:SokuFastInfer.obj
if errorlevel 1 exit /b 1
echo Built SokuFastInfer.dll successfully.
