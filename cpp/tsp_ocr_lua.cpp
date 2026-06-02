/**
 * tspOCR - Lua C API Bridge for TouchSprite
 * 
 * 这是触动精灵加载的入口文件，将 C++ OCR 引擎导出为 Lua 模块。
 * 
 * 编译产物: tspOCR.so (真机) / tspOCR.opt (触动小精灵)
 * 
 * Lua 端用法:
 *   local tspOCR = require("tspOCR")
 *   tspOCR.init(modelDir)           -- 初始化引擎
 *   local result = tspOCR.ocrFile(path)  -- 识别图片
 *   tspOCR.release()                -- 释放资源
 * 
 * 基于 Lua 5.2/5.3 C API，兼容触动精灵 Android 版。
 */

extern "C" {
#include "lua.h"
#include "lualib.h"
#include "lauxlib.h"
}

#include "paddle_ocr_engine.h"
#include <string>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>

// ============================================================
// 全局状态: 单例引擎实例
// ============================================================

static tspOCR::OCREngine* g_engine = nullptr;
static std::string g_modelDir;
static bool g_initialized = false;

// 确保在脚本退出时释放资源
static void ensureCleanup() {
    if (g_engine) {
        delete g_engine;
        g_engine = nullptr;
    }
    g_initialized = false;
}

// ============================================================
// 辅助函数
// ============================================================

/** 从 Lua 栈读取字符串参数 (绕过 luaL_* 版本检查) */
static const char* checkString(lua_State* L, int index) {
    return lua_tolstring(L, index, NULL);
}

/** 从 Lua 栈读取整数参数 (带默认值) */
static int optInt(lua_State* L, int index, int def) {
    return lua_isnoneornil(L, index) ? def : (int)lua_tointeger(L, index);
}

/** 从 Lua 栈读取浮点参数 (带默认值) */
static float optFloat(lua_State* L, int index, float def) {
    return lua_isnoneornil(L, index) ? def : (float)lua_tonumber(L, index);
}

/** 从 Lua 栈读取布尔参数 (带默认值) */
static bool optBool(lua_State* L, int index, bool def) {
    if (lua_isnoneornil(L, index)) return def;
    return lua_toboolean(L, index) != 0;
}

/** 读取整个文件到内存 */
static bool readFileToMemory(const std::string& path,
                              std::vector<uint8_t>& data) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) return false;
    
    size_t size = file.tellg();
    file.seekg(0, std::ios::beg);
    
    data.resize(size);
    file.read(reinterpret_cast<char*>(data.data()), size);
    return file.good();
}

// ============================================================
// Lua 导出函数
// ============================================================

/**
 * tspOCR.init(modelDir, options)
 * 
 * 初始化 OCR 引擎。
 * 
 * @param modelDir  string  模型文件所在目录 (必须)
 * @param options   table   可选配置:
 *   {
 *     cpuThreads      = 4,      -- CPU 线程数
 *     enableCls       = true,   -- 启用方向分类
 *     detDbThresh     = 0.3,    -- 检测二值化阈值
 *     detBoxThresh    = 0.5,    -- 检测框过滤阈值
 *     detUnclipRatio  = 1.8,    -- 检测框扩展比例
 *     detMaxSideLen   = 960,    -- 检测最大边长
 *     recScoreThresh  = 0.5,    -- 识别置信度阈值
 *     recImageWidth   = 320,    -- 识别输入宽度
 *     detModelFile    = "det.nb",   -- 检测模型文件名
 *     clsModelFile    = "cls.nb",   -- 分类模型文件名
 *     recModelFile    = "rec.nb",   -- 识别模型文件名
 *     dictFile        = "ppocr_keys_v1.txt"  -- 字典文件名
 *   }
 * 
 * @return bool 成功返回 true
 */
static int l_tspOCR_init(lua_State* L) {
    const char* modelDir = checkString(L, 1);
    
    // 相同模型目录且已初始化, 直接返回 (避免重复加载)
    if (g_initialized && g_modelDir == modelDir) {
        lua_pushboolean(L, 1);
        return 1;
    }
    
    // 确保之前的实例被清理
    ensureCleanup();
    g_modelDir = modelDir;
    
    tspOCR::OCREngineConfig config;
    config.modelDir = g_modelDir;
    
    // 从 options table 读取可选参数
    if (lua_istable(L, 2)) {
        lua_getfield(L, 2, "cpuThreads");
        config.cpuThreads = optInt(L, -1, 4);
        lua_pop(L, 1);
        
        lua_getfield(L, 2, "enableCls");
        config.enableCls = optBool(L, -1, true);
        lua_pop(L, 1);
        
        lua_getfield(L, 2, "detDbThresh");
        config.detDbThresh = optFloat(L, -1, 0.3f);
        lua_pop(L, 1);
        
        lua_getfield(L, 2, "detBoxThresh");
        config.detBoxThresh = optFloat(L, -1, 0.5f);
        lua_pop(L, 1);
        
        lua_getfield(L, 2, "detUnclipRatio");
        config.detUnclipRatio = optFloat(L, -1, 1.8f);
        lua_pop(L, 1);
        
        lua_getfield(L, 2, "detMaxSideLen");
        config.detMaxSideLen = optInt(L, -1, 960);
        lua_pop(L, 1);
        
        lua_getfield(L, 2, "recScoreThresh");
        config.recScoreThresh = optFloat(L, -1, 0.5f);
        lua_pop(L, 1);
        
        lua_getfield(L, 2, "recImageWidth");
        config.recImageWidth = optInt(L, -1, 320);
        lua_pop(L, 1);
        
        // 模型文件名
        lua_getfield(L, 2, "detModelFile");
        if (lua_isstring(L, -1)) config.detModelFile = lua_tostring(L, -1);
        lua_pop(L, 1);
        
        lua_getfield(L, 2, "clsModelFile");
        if (lua_isstring(L, -1)) config.clsModelFile = lua_tostring(L, -1);
        lua_pop(L, 1);
        
        lua_getfield(L, 2, "recModelFile");
        if (lua_isstring(L, -1)) config.recModelFile = lua_tostring(L, -1);
        lua_pop(L, 1);
        
        lua_getfield(L, 2, "dictFile");
        if (lua_isstring(L, -1)) config.dictFile = lua_tostring(L, -1);
        lua_pop(L, 1);
    }
    
    g_engine = new tspOCR::OCREngine();
    if (!g_engine->init(config)) {
        std::string err = g_engine->lastError();
        lua_pushboolean(L, 0);
        lua_pushstring(L, err.c_str());
        return 2;
    }
    
    g_initialized = true;
    lua_pushboolean(L, 1);
    return 1;
}

/**
 * tspOCR.ocrFile(imagePath, options)
 * 
 * 识别图片中的文字。
 * 
 * @param imagePath  string  图片文件路径 (PNG/JPEG)
 * @param options    table   可选参数 (目前不使用，保留扩展)
 * 
 * @return table 识别结果列表，每项格式:
 *   {
 *     text  = "识别出的文字",
 *     score = 0.95,     -- 置信度
 *     box   = {x0, y0, x1, y1, x2, y2, x3, y3}  -- 文字框四角坐标
 *   }
 *   失败返回 nil, errorMsg
 */
static int l_tspOCR_ocrFile(lua_State* L) {
    if (!g_initialized || !g_engine) {
        lua_pushnil(L);
        lua_pushstring(L, "Engine not initialized. Call tspOCR.init() first.");
        return 2;
    }
    
    const char* imagePath = checkString(L, 1);
    
    // 读取图片文件
    std::vector<uint8_t> imageData;
    if (!readFileToMemory(imagePath, imageData)) {
        lua_pushnil(L);
        lua_pushstring(L, ("Cannot read image file: " + std::string(imagePath)).c_str());
        return 2;
    }
    
    // 执行 OCR
    std::vector<tspOCR::OCRBox> results;
    if (!g_engine->detect(imageData.data(), imageData.size(), results)) {
        lua_pushnil(L);
        lua_pushstring(L, g_engine->lastError().c_str());
        return 2;
    }
    
    // 构建 Lua 返回 table
    lua_newtable(L);
    for (size_t i = 0; i < results.size(); i++) {
        lua_newtable(L);
        
        // text
        lua_pushstring(L, results[i].text.c_str());
        lua_setfield(L, -2, "text");
        
        // score
        lua_pushnumber(L, results[i].score);
        lua_setfield(L, -2, "score");
        
        // box (用 pushnumber 避免 lua_Integer ABI 不匹配)
        lua_newtable(L);
        int boxSz = (int)results[i].box.size();
        for (int j = 0; j < 8; j++) {
            lua_pushnumber(L, j < boxSz ? (lua_Number)results[i].box[j] : 0);
            lua_rawseti(L, -2, j + 1);
        }
        lua_setfield(L, -2, "box");
        
        lua_rawseti(L, -2, (int)(i + 1));
    }
    
    return 1;
}

/**
 * tspOCR.ocrText(imagePath)
 * 
 * 识别图片中的文字，只返回拼接后的纯文本。
 * 
 * @param imagePath  string  图片文件路径
 * @return string  所有识别文字用 \\n 连接，失败返回 nil, errorMsg
 */
static int l_tspOCR_ocrText(lua_State* L) {
    if (!g_initialized || !g_engine) {
        lua_pushnil(L);
        lua_pushstring(L, "Engine not initialized.");
        return 2;
    }
    
    const char* imagePath = checkString(L, 1);
    
    std::vector<uint8_t> imageData;
    if (!readFileToMemory(imagePath, imageData)) {
        lua_pushnil(L);
        lua_pushstring(L, "Cannot read image file");
        return 2;
    }
    
    std::vector<tspOCR::OCRBox> results;
    if (!g_engine->detect(imageData.data(), imageData.size(), results)) {
        lua_pushnil(L);
        lua_pushstring(L, g_engine->lastError().c_str());
        return 2;
    }
    
    // 拼接为纯文本，每行一个文本框
    std::ostringstream oss;
    for (size_t i = 0; i < results.size(); i++) {
        if (i > 0) oss << "\n";
        oss << results[i].text;
    }
    
    lua_pushstring(L, oss.str().c_str());
    return 1;
}

/**
 * tspOCR.findText(imagePath, targetText)
 * 
 * 在图片中查找指定文字，返回其中心点坐标。
 * 
 * @param imagePath   string  图片路径
 * @param targetText  string  要查找的文字
 * @return number, number  (centerX, centerY) 或 nil
 */
static int l_tspOCR_findText(lua_State* L) {
    if (!g_initialized || !g_engine) {
        lua_pushnil(L);
        lua_pushstring(L, "Engine not initialized.");
        return 2;
    }
    
    const char* imagePath = checkString(L, 1);
    const char* targetText = checkString(L, 2);
    
    std::vector<uint8_t> imageData;
    if (!readFileToMemory(imagePath, imageData)) {
        lua_pushnil(L);
        lua_pushstring(L, "Cannot read image file");
        return 2;
    }
    
    std::vector<tspOCR::OCRBox> results;
    if (!g_engine->detect(imageData.data(), imageData.size(), results)) {
        lua_pushnil(L);
        lua_pushstring(L, g_engine->lastError().c_str());
        return 2;
    }
    
    // 查找匹配的文字
    for (auto& r : results) {
        if (r.text.find(targetText) != std::string::npos) {
            // 计算文本框中心点
            int cx = (r.box[0] + r.box[2] + r.box[4] + r.box[6]) / 4;
            int cy = (r.box[1] + r.box[3] + r.box[5] + r.box[7]) / 4;
            lua_pushnumber(L, cx);
            lua_pushnumber(L, cy);
            return 2;
        }
    }
    
    lua_pushnumber(L, -1);
    lua_pushnumber(L, -1);
    return 2;
}

/**
 * tspOCR.getVersion()
 * 
 * 返回版本信息。
 */
static int l_tspOCR_getVersion(lua_State* L) {
    lua_pushstring(L, "tspOCR v1.0.0 (PP-OCRv4-mobile + Paddle Lite)");
    return 1;
}

/**
 * tspOCR.setParam(key, value)
 * 
 * 动态调整识别参数。
 * 
 * @param key    string  参数名
 * @param value  number  参数值
 * @return bool
 */
static int l_tspOCR_setParam(lua_State* L) {
    // 目前为占位，后续可扩展
    lua_pushboolean(L, 0);
    return 1;
}

/**
 * tspOCR.release()
 * 
 * 释放 OCR 引擎占用的资源。
 */
static int l_tspOCR_release(lua_State* L) {
    ensureCleanup();
    lua_pushboolean(L, 1);
    return 1;
}

// ============================================================
// 模块注册表
// ============================================================

static const luaL_Reg tspOCR_lib[] = {
    {"init",       l_tspOCR_init},
    {"ocrFile",    l_tspOCR_ocrFile},
    {"ocrText",    l_tspOCR_ocrText},
    {"findText",   l_tspOCR_findText},
    {"getVersion", l_tspOCR_getVersion},
    {"setParam",   l_tspOCR_setParam},
    {"release",    l_tspOCR_release},
    {NULL, NULL}
};

// ============================================================
// 模块入口: luaopen_tspOCR
// ============================================================

extern "C" __attribute__((visibility("default"))) int luaopen_tspocr(lua_State* L) {
    // 手动注册函数表 (绕过 luaL_newlib 的版本检查, 兼容触动精灵 Lua 5.3.5)
    int n = 0;
    while (tspOCR_lib[n].name) n++;
    lua_createtable(L, 0, n);
    for (int i = 0; i < n; i++) {
        lua_pushcfunction(L, tspOCR_lib[i].func);
        lua_setfield(L, -2, tspOCR_lib[i].name);
    }
    return 1;
}

// ============================================================
// 脚本退出时的自动清理钩子
// ============================================================

// Lua 5.2+ 中可以用 __gc 元方法
// 这里提供一个 atexit 兜底
namespace {
    struct AutoCleanup {
        ~AutoCleanup() { ensureCleanup(); }
    };
    static AutoCleanup g_autoCleanup;
}
