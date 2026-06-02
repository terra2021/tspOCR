# tspOCR — 触动精灵本地离线 OCR 文字识别插件

基于 **PaddleOCR PP-OCRv4-mobile** + **Paddle Lite v2.14**，为触动精灵 Android 版打造的纯本地离线文字识别插件。

> 零网络依赖 · 模型可控 · 参数可调 · 支持 armv7 / arm64

---

## 快速开始

```bash
# 1. 手机连接电脑，USB 调试已开启
# 2. 部署 (自动选择架构)
deploy.bat

# 3. 触动精灵里测试
```

```lua
-- 触动精灵测试脚本
package.cpath = "/data/local/tmp/?.so;" .. package.cpath
local tspocr = require("tspocr")
tspocr.init("/data/local/tmp/")

local results = tspocr.ocrFile("截图路径.png")
for _, r in ipairs(results) do
    print(r.text, r.score, r.box[1], r.box[2])
end
tspocr.release()
```

---

## 目录结构

```
tspOCR/
├── armv7/                              ← 32位预编译库
│   ├── tspocr.so                       (165 KB)
│   ├── libpaddle_light_api_shared.so   (2.9 MB)
│   └── libc++_shared.so               (4.2 MB)
├── arm64/                              ← 64位预编译库
│   ├── tspocr_64.so                    (194 KB)
│   ├── libpaddle_light_api_shared.so   (4.5 MB)
│   └── libc++_shared.so               (6.8 MB)
├── models/
│   ├── det_v4.nb                       PP-OCRv4 检测模型 (4.9 MB)
│   └── rec_v4.nb                       PP-OCRv4 识别模型 (11 MB)
├── dict/
│   └── ppocr_keys_v1.txt              中英文字典 (6624 字, 26 KB)
├── lua/
│   ├── tspocr.lua                      Lua 封装 (getTextWord / getTextCoo)
│   └── tspocr_test.lua                使用示例
├── cpp/                                源码 (可自行编译)
│   ├── tsp_ocr_lua.cpp                Lua C API 桥接
│   ├── paddle_ocr_engine.h            引擎头文件
│   └── paddle_ocr_engine.cpp          引擎实现
├── deploy.bat                          一键部署脚本
└── README.md
```

---

## 部署

### 自动部署

```bash
# 32位设备 (大部分触动精灵)
deploy.bat armv7

# 64位设备
deploy.bat arm64

# 交互选择
deploy.bat
```

### 手动部署

| 手机路径 | 本地文件 | 说明 |
|---------|---------|------|
| `/data/local/tmp/tspocr.so` | `armv7/tspocr.so` (或 `arm64/tspocr_64.so` → 改名为 `tspocr.so`) | 插件 |
| `/data/local/tmp/libpaddle_light_api_shared.so` | `armv7/libpaddle_light_api_shared.so` | 推理库 |
| `/data/local/tmp/libc++_shared.so` | `armv7/libc++_shared.so` | C++ 运行时 |
| `/data/local/tmp/tspocr_det.nb` | `models/det_v4.nb` | 检测模型 |
| `/data/local/tmp/tspocr_rec.nb` | `models/rec_v4.nb` | 识别模型 |
| `/data/local/tmp/tspocr_keys.txt` | `dict/ppocr_keys_v1.txt` | 字典 |

推完后 `adb shell chmod 755 /data/local/tmp/*.so`

> ⚠️ 必须部署到 `/data/local/tmp/`，Android 7+ 禁止从 SD 卡加载 .so。

---

## API 参考

### 初始化

```lua
tspocr.init(modelDir, options)
```

| 参数 | 类型 | 必填 | 说明 |
|------|------|:--:|------|
| `modelDir` | string | ✅ | 模型目录路径，如 `"/data/local/tmp/"` |
| `options` | table | - | 可选配置 |

**options 配置项：**

| 键 | 默认值 | 说明 |
|------|------|------|
| `detModelFile` | `"tspocr_det.nb"` | 检测模型文件名 |
| `recModelFile` | `"tspocr_rec.nb"` | 识别模型文件名 |
| `dictFile` | `"tspocr_keys.txt"` | 字典文件名 |
| `detDbThresh` | `0.3` | 检测二值化阈值 (0.2~0.4) |
| `detBoxThresh` | `0.5` | 检测框过滤阈值 (0.3~0.6) |
| `detUnclipRatio` | `1.8` | 检测框扩展比例 (1.6~2.5) |
| `detMaxSideLen` | `960` | 检测输入最大边长 |
| `recScoreThresh` | `0.5` | 识别置信度阈值 (0.1~0.9) |
| `cpuThreads` | `4` | CPU 线程数 |

> 同一目录重复调用 `init` 不会重新加载模型。

### 识别图片

```lua
tspocr.ocrFile(imagePath)
```

- **参数**: `imagePath` — 图片文件路径 (PNG/JPEG)
- **返回**: `table` — 结果列表，每项格式：

```lua
{
    text  = "识别出的文字",
    score = 0.95,     -- 置信度 0.0~1.0
    box   = {x0, y0, x1, y1, x2, y2, x3, y3}  -- 四个角 (顺时针)
}
```

### 识别区域文字

```lua
tspocr.getTextWord(x0, y0, x1, y1)
```

- **参数**: 区域左上角 `(x0, y0)` → 右下角 `(x1, y1)`
- **返回**: `string` — 区域内的文字，无文字返回 `nil`

```lua
-- 示例: 识别屏幕上半区域
local text = tspocr.getTextWord(0, 0, 720, 640)
if text then print("识别结果: " .. text) end
```

### 区域找字返回坐标

```lua
tspocr.getTextCoo(x0, y0, x1, y1, targetText)
```

- **参数**: 搜索区域 + 目标文字
- **返回**: `x, y` — 文字框中心点，未找到返回 `-1, -1`

```lua
-- 示例: 在指定区域找"开始游戏"并点击
local x, y = tspocr.getTextCoo(100, 200, 500, 600, "开始游戏")
if x > 0 then
    tap(x, y)
    print("已点击")
end
```

> 匹配规则: 精确匹配优先，其次包含匹配。

### 释放资源

```lua
tspocr.release()
```

---

## 自己编译

### 依赖

| 工具 | 版本 |
|------|------|
| Android NDK | r21+ (推荐 r25c) |
| Paddle Lite | v2.14-rc `with_extra.with_cv` |
| Lua 头文件 | 5.2 / 5.3 |
| stb_image.h | [下载](https://raw.githubusercontent.com/nothings/stb/master/stb_image.h) |

### 编译命令

```bash
# armv7 (32位)
armv7a-linux-androideabi21-clang++ -std=c++14 -O3 -fPIC -shared \
    -fvisibility=hidden -ffast-math -mfloat-abi=softfp \
    -I<paddle_lite>/cxx/include -I<lua>/src -Icpp \
    -o tspocr.so cpp/tsp_ocr_lua.cpp cpp/paddle_ocr_engine.cpp \
    -L<paddle_lite>/cxx/lib -lpaddle_light_api_shared -lc++_shared \
    -llog -lz -lm -Wl,--gc-sections -Wl,-rpath,'$ORIGIN'

# arm64 (64位) — 去掉 -mfloat-abi=softfp，改用 aarch64 编译器
```

### 模型转换 (PP-OCRv4)

```bash
# 需要 Docker 或 Linux 环境
pip install paddlelite
paddle_lite_opt \
    --model_file=inference.pdmodel \
    --param_file=inference.pdiparams \
    --optimize_out=det_v4 \
    --valid_targets=arm \
    --optimize_out_type=naive_buffer
```

---

## 常见问题

**Q: 提示 "dlopen failed: library not accessible for namespace"**

部署到 `/data/local/tmp/` 而非 `/sdcard/`。Android 7+ 限制从外部存储加载 .so。

**Q: 识别为空**

降低阈值：
```lua
tspocr.init("/data/local/tmp/", {
    detDbThresh = 0.2, detBoxThresh = 0.3,
    detUnclipRatio = 2.0, recScoreThresh = 0.2,
})
```

**Q: 识别速度慢**

```lua
tspocr.init("/data/local/tmp/", {
    detMaxSideLen = 640,    -- 降低检测分辨率
    cpuThreads = 8,
})
```

**Q: 64位设备应该用哪个架构？**

触动精灵本身是 32 位进程，即使手机是 64 位系统也要用 `armv7`。

---

## 许可证

MIT License

依赖: Paddle Lite (Apache 2.0) · PaddleOCR (Apache 2.0) · stb_image (Public Domain)
