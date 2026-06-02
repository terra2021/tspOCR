rem 编译命令参考 — armv7 (32位)
rem 需要: Android NDK r25c + Paddle Lite v2.14 armv7 with_extra.with_cv + Lua 5.3.6

set NDK=D:\android-ndk-r25c
set PADDLE=D:\paddle_lite_armv7\inference_lite_lib.android.armv7.clang.c++_shared.with_extra.with_cv
set LUA=D:\lua-5.3.6\src
set CC=%NDK%\toolchains\llvm\prebuilt\windows-x86_64\bin\armv7a-linux-androideabi21-clang++.cmd

%CC% -std=c++14 -O3 -fPIC -shared -fvisibility=hidden -ffast-math -mfloat-abi=softfp ^
  -I%PADDLE%\cxx\include -I%LUA% -I. ^
  -o tspocr.so tsp_ocr_lua.cpp paddle_ocr_engine.cpp ^
  -L%PADDLE%\cxx\lib -lpaddle_light_api_shared -lc++_shared -llog -lz -lm ^
  -Wl,--gc-sections "-Wl,-rpath,$ORIGIN"

rem 完成后 strip
%NDK%\toolchains\llvm\prebuilt\windows-x86_64\bin\llvm-strip.exe --strip-all tspocr.so
