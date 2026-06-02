require "TSLib"
init(0)
nLog("=== tspocr test start ===")

package.cpath = "/data/local/tmp/?.so;" .. package.cpath
nLog("cpath set")

local ok, result = pcall(function() return require("tspocr") end)
if not ok then
    nLog("REQUIRE FAILED: " .. tostring(result))
    return
end
local tspocr = result
nLog("require OK: " .. type(tspocr))

local initOk, initErr = pcall(function()
    return tspocr.init("/data/local/tmp/", {
        detModelFile = "tspocr_det.nb",
        recModelFile = "tspocr_rec.nb",
        dictFile     = "tspocr_keys.txt",
    })
end)

if not initOk then
    nLog("INIT FAILED: " .. tostring(initErr))
    return
end
nLog("init OK: " .. tostring(tspocr.getVersion()))

local w, h = getScreenSize()
nLog("screen: " .. w .. "x" .. h)
local imgPath = userPath() .. "/res/tspocr_test.png"
snapshot(imgPath, 0, 0, w, h)

local results, err = tspocr.ocrFile(imgPath)
nLog("ocr done, results type: " .. type(results))
if results then
    for i, r in ipairs(results) do
        nLog(string.format("[%d] %s", i, r.text))
    end
else
    nLog("err: " .. tostring(err))
end

tspocr.release()
nLog("=== done ===")
