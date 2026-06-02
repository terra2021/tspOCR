-- tspocr.lua — 触动精灵 tspOCR 封装
-- 用法: local tspocr = require("tspocr_lua")
--        或放在 res/ 目录用 require("tspocr_lua") 加载
-- 依赖: /data/local/tmp/tspocr.so + 模型文件

local tspocr = {}
local engine = nil
local modelDir = nil

-- 加载底层 C 模块 (避免与 tspocr.lua 命名冲突)
local function loadEngine()
    local soPath = "/data/local/tmp/tspocr.so"
    local fn, err = package.loadlib(soPath, "luaopen_tspocr")
    if not fn then
        -- 尝试从 res 目录加载
        soPath = userPath() .. "/res/tspocr.so"
        fn, err = package.loadlib(soPath, "luaopen_tspocr")
    end
    if fn then
        engine = fn()
    else
        nLog("[tspocr] load failed: " .. tostring(err))
    end
    return engine
end

-- ============================================================
-- 初始化 (自动跳过重复加载)
-- ============================================================
function tspocr.init(dir, options)
    if engine and modelDir == dir then return true end
    if engine then tspocr.release() end
    
    if not engine and not loadEngine() then return false end
    
    options = options or {}
    options.detModelFile = options.detModelFile or "tspocr_det.nb"
    options.recModelFile = options.recModelFile or "tspocr_rec.nb"
    options.dictFile     = options.dictFile     or "tspocr_keys.txt"
    
    local ok = engine.init(dir, options)
    if ok then modelDir = dir end
    return ok
end

-- ============================================================
-- ocrFile(imagePath) — 识别图片, 返回 {{text=, score=, box={}}, ...}
-- ============================================================
function tspocr.ocrFile(imagePath)
    if not engine then return nil end
    return engine.ocrFile(imagePath)
end

-- ============================================================
-- getTextWord(x0, y0, x1, y1) — 识别区域文字, 返回字符串或 nil
-- ============================================================
function tspocr.getTextWord(x0, y0, x1, y1)
    if not engine then return nil end
    
    local tmpPath = userPath() .. "/res/_tspocr_tmp.png"
    snapshot(tmpPath, x0, y0, x1 - x0, y1 - y0)
    
    local results = engine.ocrFile(tmpPath)
    os.remove(tmpPath)
    
    if not results or #results == 0 then return nil end
    
    local parts = {}
    for _, r in ipairs(results) do
        parts[#parts + 1] = r.text
    end
    return table.concat(parts)
end

-- ============================================================
-- getTextCoo(x0, y0, x1, y1, text) — 区域找字, 返回中心坐标 x,y
--   未找到返回 -1, -1
-- ============================================================
function tspocr.getTextCoo(x0, y0, x1, y1, text)
    if not engine then return -1, -1 end
    
    local tmpPath = userPath() .. "/res/_tspocr_tmp.png"
    snapshot(tmpPath, x0, y0, x1 - x0, y1 - y0)
    
    local results = engine.ocrFile(tmpPath)
    os.remove(tmpPath)
    
    if not results then return -1, -1 end
    
    -- 精确匹配优先
    for _, r in ipairs(results) do
        if r.text == text then
            local cx = (r.box[1] + r.box[3] + r.box[5] + r.box[7]) / 4
            local cy = (r.box[2] + r.box[4] + r.box[6] + r.box[8]) / 4
            return cx + x0, cy + y0
        end
    end
    
    -- 包含匹配
    for _, r in ipairs(results) do
        if string.find(r.text, text, 1, true) then
            local cx = (r.box[1] + r.box[3] + r.box[5] + r.box[7]) / 4
            local cy = (r.box[2] + r.box[4] + r.box[6] + r.box[8]) / 4
            return cx + x0, cy + y0
        end
    end
    
    return -1, -1
end

-- ============================================================
-- 辅助
-- ============================================================
function tspocr.getVersion()
    if engine then return engine.getVersion() end
    return "tspocr (not initialized)"
end

function tspocr.release()
    if engine then
        engine.release()
        engine = nil
        modelDir = nil
    end
end

return tspocr
