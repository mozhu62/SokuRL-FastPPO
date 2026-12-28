@echo off
setlocal
pushd "%~dp0.."
if not exist build mkdir build
if not defined SOKU_VCVARSALL (
  for /f "usebackq delims=" %%I in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -prerelease -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "SOKU_VCVARSALL=%%I\VC\Auxiliary\Build\vcvarsall.bat"
)
if not exist "%SOKU_VCVARSALL%" (
  echo Set SOKU_VCVARSALL to vcvarsall.bat from Visual Studio with C++ tools.
  exit /b 1
)
call "%SOKU_VCVARSALL%" x64 >nul
if errorlevel 1 exit /b 1
cl /nologo /utf-8 /O2 /Ob2 /Oi /Ot /arch:AVX2 /std:c++20 /MD /LD /EHsc cpp\vnext_fast_unpack.cpp /Fe:build\vnext_fast_unpack.dll /Fo:build\vnext_fast_unpack.obj /link /IMPLIB:build\vnext_fast_unpack.lib
exit /b %errorlevel%
