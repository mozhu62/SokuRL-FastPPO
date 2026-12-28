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
call "%SOKU_VCVARSALL%" x64_x86 >nul
if errorlevel 1 exit /b 1
if not exist "%SOKULIB_ROOT%\src\SokuLib.hpp" (
  echo Set SOKULIB_ROOT to the SokuLib source directory.
  exit /b 1
)
if not exist "%SOKULIB_LIB%" (
  echo Set SOKULIB_LIB to the Win32 Release SokuLib.lib file.
  exit /b 1
)
set "CC=cl /nologo /DWIN32 /D_WINDOWS /EHsc /O2 /Ob2 /DNDEBUG /std:c++20 /MD /utf-8 /LD /Fo:build\\"
%CC% /I"%SOKULIB_ROOT%\src" /I"%SOKULIB_ROOT%\directx" cpp\vnext_bridge.cpp cpp\null_sound.cpp "%SOKULIB_LIB%" ws2_32.lib winmm.lib ole32.lib user32.lib kernel32.lib /Fe:build\vnext_soku_bridge.dll /link /MACHINE:X86 /INCREMENTAL:NO
if errorlevel 1 exit /b 1
%CC% /Icpp /I"%SOKULIB_ROOT%\directx" cpp\vnext_null.cpp user32.lib kernel32.lib /Fe:build\vnext_soku_null.dll /link /MACHINE:X86 /INCREMENTAL:NO
exit /b %errorlevel%
