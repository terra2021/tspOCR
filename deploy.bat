@echo off
REM ============================================================
REM tspOCR 一键部署脚本
REM 用法: deploy.bat [armv7|arm64]
REM ============================================================
setlocal enabledelayedexpansion
title tspOCR Deploy

set ADB=adb
set TMP=/data/local/tmp
set LUA=/sdcard/TouchSprite/lua

REM 检查 adb
%ADB% version >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [错误] 未找到 adb，请安装 Android Platform Tools
    echo 下载: https://developer.android.google.cn/studio/releases/platform-tools
    pause
    exit /b 1
)

REM 架构选择
set ARCH=%1
if "%ARCH%"=="" (
    echo ============================================
    echo  tspOCR 部署工具
    echo ============================================
    echo.
    echo 请选择设备架构:
    echo   1. armv7 (32位, 大部分触动精灵)
    echo   2. arm64 (64位)
    echo.
    set /p CHOICE="输入 1 或 2: "
    if "!CHOICE!"=="2" (set ARCH=arm64) else (set ARCH=armv7)
)

echo.
echo ============================================
echo  tspOCR 部署 - !ARCH!
echo ============================================

REM 检查设备
%ADB% devices 2>nul | findstr "device$" >nul
if %ERRORLEVEL% neq 0 (
    echo [错误] 未检测到设备，请检查 USB 连接和调试模式
    pause
    exit /b 1
)

echo [1/5] 推送插件 (tspocr.so)...
%ADB% push "%~dp0!ARCH!\tspocr*.so" %TMP%/tspocr.so

echo [2/5] 推送依赖库...
%ADB% push "%~dp0!ARCH!\libpaddle_light_api_shared.so" %TMP%/libpaddle_light_api_shared.so
%ADB% push "%~dp0!ARCH!\libc++_shared.so" %TMP%/libc++_shared.so

echo [3/5] 推送模型文件...
%ADB% push "%~dp0models\det_v4.nb"       %TMP%/tspocr_det.nb
%ADB% push "%~dp0models\rec_v4.nb"       %TMP%/tspocr_rec.nb
%ADB% push "%~dp0dict\ppocr_keys_v1.txt" %TMP%/tspocr_keys.txt

echo [4/5] 设置权限...
%ADB% shell chmod 755 %TMP%/tspocr.so %TMP%/libpaddle_light_api_shared.so %TMP%/libc++_shared.so

echo [5/5] 推送 Lua 封装...
%ADB% push "%~dp0lua\tspocr.lua" %LUA%/tspocr.lua

echo.
echo ============================================
echo  部署完成! (!ARCH!)
echo ============================================
echo.
echo 触动精灵测试代码:
echo   package.cpath = "/data/local/tmp/?.so;" .. package.cpath
echo   local tspocr = require("tspocr")
echo   tspocr.init("/data/local/tmp/")
echo   ...
echo.
pause
