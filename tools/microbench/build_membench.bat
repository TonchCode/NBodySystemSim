@echo off
rem Build tools\microbench\membench.cu -> build\membench.exe (same VS discovery as tools\build.bat)
setlocal
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -prerelease -latest -products * -property installationPath`) do set VSPATH=%%i
if not defined VSPATH (echo Visual Studio not found & exit /b 1)
if defined NBODY_VCVARS_VER (
  call "%VSPATH%\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=%NBODY_VCVARS_VER% >nul
) else (
  call "%VSPATH%\VC\Auxiliary\Build\vcvars64.bat" >nul
)
pushd "%~dp0..\.."
nvcc -O3 -arch=sm_89 -std=c++17 -o build\membench.exe tools\microbench\membench.cu || (popd & exit /b 1)
popd
