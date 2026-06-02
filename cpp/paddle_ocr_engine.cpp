/**
 * tspOCR - PaddleOCR Engine Implementation
 * 
 * 基于 Paddle Lite v2.14+ 的 OCR 推理引擎。
 * 模型: PP-OCRv4-mobile-det + PP-OCRv4-mobile-rec (.nb)
 * 
 * 依赖:
 *   - Paddle Lite prediction library (libpaddle_light_api_shared.so)
 *   - stb_image.h (single-header image decoder)
 */

#include "paddle_ocr_engine.h"

// Paddle Lite API (dynamic linking — kernels are auto-registered by the .so)
#include "paddle_api.h"

// Image decoding
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

// 简单的双线性图像缩放 (替代 stb_image_resize)
static void bilinearResize(const uint8_t* src, int sw, int sh, int stride,
                           uint8_t* dst, int dw, int dh, int channels) {
    for (int y = 0; y < dh; y++) {
        float sy = (float)y * (sh - 1) / std::max(dh - 1, 1);
        int sy0 = (int)sy;
        int sy1 = std::min(sy0 + 1, sh - 1);
        float fy = sy - sy0;
        for (int x = 0; x < dw; x++) {
            float sx = (float)x * (sw - 1) / std::max(dw - 1, 1);
            int sx0 = (int)sx;
            int sx1 = std::min(sx0 + 1, sw - 1);
            float fx = sx - sx0;
            for (int c = 0; c < channels; c++) {
                float v00 = src[(sy0 * stride + sx0) * channels + c];
                float v10 = src[(sy0 * stride + sx1) * channels + c];
                float v01 = src[(sy1 * stride + sx0) * channels + c];
                float v11 = src[(sy1 * stride + sx1) * channels + c];
                float v = v00 * (1-fx)*(1-fy) + v10 * fx*(1-fy) + v01 * (1-fx)*fy + v11 * fx*fy;
                dst[(y * dw + x) * channels + c] = (uint8_t)(v + 0.5f);
            }
        }
    }
}

#include <cmath>
#include <cstring>
#include <algorithm>
#include <fstream>
#include <unordered_map>

namespace tspOCR {

// ============================================================
// 常量定义
// ============================================================

// 检测模型输入: [1, 3, ?, ?]  max side = 960
// 识别模型输入: [1, 3, 48, 320]
// 分类模型输入: [1, 3, 48, 192]

// 检测模型归一化 (ImageNet stats)
static const float DET_MEAN[3] = {0.485f, 0.456f, 0.406f};
static const float DET_STD[3]  = {0.229f, 0.224f, 0.225f};
// 识别模型归一化 (简单归一化)
static const float REC_MEAN[3] = {0.5f, 0.5f, 0.5f};
static const float REC_STD[3]  = {0.5f, 0.5f, 0.5f};
static const float SCALE       = 1.0f / 255.0f;

static const int REC_IMG_H   = 48;
static const int REC_IMG_W   = 320;

static const int CLS_IMG_H   = 48;
static const int CLS_IMG_W   = 192;

// ============================================================
// 构造/析构
// ============================================================

OCREngine::OCREngine() {}
OCREngine::~OCREngine() { release(); }

void OCREngine::release() {
    m_detPredictor.reset();
    m_clsPredictor.reset();
    m_recPredictor.reset();
    m_charDict.clear();
    m_initialized = false;
}

// ============================================================
// 初始化
// ============================================================

bool OCREngine::init(const OCREngineConfig& config) {
    release();
    m_config = config;
    
    // 1. 加载字符字典
    std::string dictPath = config.modelDir + "/" + config.dictFile;
    if (!loadDictionary(dictPath)) {
        return false;
    }
    
    // 2. 加载检测模型
    std::string detPath = config.modelDir + "/" + config.detModelFile;
    if (!loadModel(detPath, m_detPredictor)) {
        return false;
    }
    
    // 3. 跳过方向分类模型
    // 4. 加载识别模型
    std::string recPath = config.modelDir + "/" + config.recModelFile;
    if (!loadModel(recPath, m_recPredictor)) {
        return false;
    }
    
    m_initialized = true;
    return true;
}

bool OCREngine::loadModel(const std::string& modelPath,
                          std::shared_ptr<paddle::lite_api::PaddlePredictor>& predictor) {
    // 检查文件是否存在
    std::ifstream f(modelPath, std::ios::binary);
    if (!f.good()) {
        setLastError("Model file not found: " + modelPath);
        return false;
    }
    f.close();
    
    try {
        paddle::lite_api::MobileConfig config;
        config.set_model_from_file(modelPath);
        config.set_threads(m_config.cpuThreads);
        config.set_power_mode(paddle::lite_api::PowerMode::LITE_POWER_HIGH);
        
        predictor = paddle::lite_api::CreatePaddlePredictor<
            paddle::lite_api::MobileConfig>(config);
        
        if (!predictor) {
            setLastError("Failed to create predictor for: " + modelPath);
            return false;
        }
    } catch (const std::exception& e) {
        setLastError(std::string("Exception loading model: ") + e.what());
        return false;
    }
    
    return true;
}

bool OCREngine::loadDictionary(const std::string& dictPath) {
    m_charDict.clear();
    std::ifstream file(dictPath);
    if (!file.is_open()) {
        setLastError("Dictionary file not found: " + dictPath);
        return false;
    }
    
    // 第一行通常是字典大小信息，跳过
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (!line.empty()) {
            m_charDict.push_back(line);
        }
    }
    file.close();
    
    if (m_charDict.empty()) {
        setLastError("Dictionary is empty");
        return false;
    }
    
    return true;
}

// ============================================================
// 主识别接口
// ============================================================

bool OCREngine::detect(const uint8_t* imageData, size_t imageSize,
                       std::vector<OCRBox>& results) {
    if (!m_initialized) {
        setLastError("Engine not initialized");
        return false;
    }
    
    // 解码图片 → 走 RGB 路径
    int imgW, imgH, channels;
    uint8_t* img = stbi_load_from_memory(imageData, (int)imageSize,
                                          &imgW, &imgH, &channels, 3);
    if (!img) {
        setLastError("Failed to decode image: " + std::string(stbi_failure_reason()));
        return false;
    }
    
    bool ok = detectFromRGB(img, imgW, imgH, results);
    stbi_image_free(img);
    return ok;
}

bool OCREngine::detectRegion(const uint8_t* imageData, size_t imageSize,
                             int x, int y, int w, int h,
                             std::vector<OCRBox>& results) {
    if (!m_initialized) {
        setLastError("Engine not initialized");
        return false;
    }
    
    // 解码原图
    int imgW, imgH, channels;
    uint8_t* imgData = stbi_load_from_memory(imageData, (int)imageSize,
                                              &imgW, &imgH, &channels, 3);
    if (!imgData) {
        setLastError("Failed to decode image for region crop");
        return false;
    }
    
    // 边界检查
    x = std::max(0, std::min(x, imgW - 1));
    y = std::max(0, std::min(y, imgH - 1));
    w = std::max(1, std::min(w, imgW - x));
    h = std::max(1, std::min(h, imgH - y));
    
    // 提取 ROI
    std::vector<uint8_t> roi(w * h * 3);
    for (int row = 0; row < h; row++) {
        for (int col = 0; col < w; col++) {
            int srcIdx = ((y + row) * imgW + (x + col)) * 3;
            int dstIdx = (row * w + col) * 3;
            roi[dstIdx]     = imgData[srcIdx];
            roi[dstIdx + 1] = imgData[srcIdx + 1];
            roi[dstIdx + 2] = imgData[srcIdx + 2];
        }
    }
    stbi_image_free(imgData);
    
    // 对裁剪后的 ROI 执行 OCR
    return detectFromRGB(roi.data(), w, h, results);
}

// ============================================================
// 基于原始 RGB 像素的内部识别路径
// ============================================================

bool OCREngine::detectFromRGB(const uint8_t* rgbData, int imgW, int imgH,
                               std::vector<OCRBox>& results) {
    results.clear();
    
    // Step 1: 缩放 RGB 图像 + 归一化 → 检测模型输入
    int maxSide = m_config.detMaxSideLen;
    float ratio = 1.0f;
    if (std::max(imgW, imgH) > maxSide) {
        ratio = (float)maxSide / std::max(imgW, imgH);
    }
    
    int detW = (int)(imgW * ratio);
    int detH = (int)(imgH * ratio);
    detW = std::max(32, ((detW + 31) / 32) * 32);
    detH = std::max(32, ((detH + 31) / 32) * 32);
    
    float scaleX = (float)imgW / detW;
    float scaleY = (float)imgH / detH;
    
    // 缩放
    std::vector<uint8_t> resized(detW * detH * 3);
    bilinearResize(rgbData, imgW, imgH, imgW,
                   resized.data(), detW, detH, 3);
    
    // 转为 float CHW + 归一化 (尝试 RGB 顺序)
    std::vector<float> detInput(3 * detH * detW);
    for (int c = 0; c < 3; c++) {
        for (int h = 0; h < detH; h++) {
            for (int w = 0; w < detW; w++) {
                int srcIdx = (h * detW + w) * 3 + c;
                int dstIdx = c * detH * detW + h * detW + w;
                float val = (float)resized[srcIdx] * SCALE;
                val = (val - DET_MEAN[c]) / DET_STD[c];
                detInput[dstIdx] = val;
            }
        }
    }
    
    // Step 2: 运行检测模型
    std::vector<std::vector<int>> boxes;
    if (!runDetection(detInput, detW, detH, boxes)) {
        return false;
    }
    
    if (boxes.empty()) {
        return true;  // 没有检测到文字
    }
    
    // Step 3: 对每个文本框运行识别模型
    if (!runRecognitionFromRGB(rgbData, imgW, imgH, boxes, scaleX, scaleY, results)) {
        return false;
    }
    
    return true;
}

// ============================================================
// 图像预处理 (已内联到 detectFromRGB, 保留声明兼容)
// ============================================================

// ============================================================
// 检测模型推理
// ============================================================

bool OCREngine::runDetection(const std::vector<float>& input,
                              int width, int height,
                              std::vector<std::vector<int>>& boxes) {
    auto& predictor = m_detPredictor;
    
    // 获取输入 tensor
    auto inputTensor = predictor->GetInput(0);
    std::vector<int64_t> inputShape = {1, 3, height, width};
    inputTensor->Resize(inputShape);
    memcpy(inputTensor->mutable_data<float>(), input.data(), input.size() * sizeof(float));
    
    // 推理
    predictor->Run();
    
    // 获取输出: PaddleOCR 检测模型输出是一个 tensor (或两个)
    // 输出 shape: [1, 1, H, W] — 概率图
    // 新版 DB 模型可能输出 [boxes, scores] 直接
    auto outputTensor = predictor->GetOutput(0);
    auto outputShape = outputTensor->shape();
    
    // 将输出数据拷贝出来
    std::vector<float> outputData;
    int outputSize = 1;
    for (auto dim : outputShape) outputSize *= (int)dim;
    outputData.resize(outputSize);
    outputTensor->CopyToCpu(outputData.data());
    
    // 根据输出 shape 判断后处理方式
    // 情况1: shape 是 [N, 6] — 每个框 6 个值: [x0,y0,x1,y1,x2,y2] 或是 [x,y,w,h,score]
    // 情况2: shape 是 [1, 1, H, W] — 概率图，需要 DB 后处理
    
    if (outputShape.size() == 2 && outputShape[1] >= 4) {
        // 直接输出边界框格式 (部分优化模型)
        int numBoxes = (int)outputShape[0];
        int boxDim   = (int)outputShape[1];
        for (int i = 0; i < numBoxes; i++) {
            std::vector<int> box(8);
            float* data = &outputData[i * boxDim];
            
            if (boxDim >= 8) {
                // [x0,y0, x1,y1, x2,y2, x3,y3, score?]
                for (int j = 0; j < 8; j++) {
                    box[j] = (int)data[j];
                }
            } else if (boxDim == 4) {
                // [x, y, w, h]
                box[0] = (int)data[0];
                box[1] = (int)data[1];
                box[2] = (int)data[0] + (int)data[2];
                box[3] = (int)data[1];
                box[4] = (int)data[0] + (int)data[2];
                box[5] = (int)data[1] + (int)data[3];
                box[6] = (int)data[0];
                box[7] = (int)data[1] + (int)data[3];
            }
            boxes.push_back(box);
        }
    } else if (outputShape.size() == 4 && outputShape[1] == 1) {
        // 概率图输出 — 需要 DB 后处理
        // outputData: [1, 1, H, W] 概率图
        int mapH = (int)outputShape[2];
        int mapW = (int)outputShape[3];
        
        // DB 后处理: 阈值化 → 找连通域 → 提取轮廓 → 计算包围盒
        const float threshold = m_config.detDbThresh;
        const float boxThresh = m_config.detBoxThresh;
        const float unclipRatio = m_config.detUnclipRatio;
        
        // 1. 阈值化生成二值图
        std::vector<uint8_t> binary(mapH * mapW, 0);
        for (int i = 0; i < mapH * mapW; i++) {
            binary[i] = (outputData[i] > threshold) ? 255 : 0;
        }
        
        // 2. 简单连通域分析 (简化版: 用扫描线 + 扩展)
        // 这里采用简化的方法: 扫描二值图，对连通区域取 min/max 得到包围盒
        std::vector<std::vector<int>> tempBoxes;
        for (int row = 0; row < mapH; row++) {
            int col = 0;
            while (col < mapW) {
                // 跳过背景
                while (col < mapW && binary[row * mapW + col] == 0) col++;
                if (col >= mapW) break;
                
                int startCol = col;
                // 找到这一段文字的结束
                while (col < mapW && binary[row * mapW + col] == 255) col++;
                int endCol = col;
                
                // 检查是否与已有框合并
                bool merged = false;
                for (auto& b : tempBoxes) {
                    // b: [xmin, ymin, xmax, ymax]
                    if (startCol <= b[2] + 5 && endCol >= b[0] - 5 &&
                        row <= b[3] + 5 && row >= b[1] - 5) {
                        b[0] = std::min(b[0], startCol);
                        b[1] = std::min(b[1], row);
                        b[2] = std::max(b[2], endCol);
                        b[3] = std::max(b[3], row + 1);
                        merged = true;
                        break;
                    }
                }
                if (!merged) {
                    tempBoxes.push_back({startCol, row, endCol, row + 1});
                }
            }
        }
        
        // 3. 合并相邻框
        // 简化合并: 以 IOU 阈值合并
        bool changed = true;
        while (changed) {
            changed = false;
            for (size_t i = 0; i < tempBoxes.size(); i++) {
                for (size_t j = i + 1; j < tempBoxes.size(); j++) {
                    auto& a = tempBoxes[i];
                    auto& b = tempBoxes[j];
                    // 计算 IOU
                    int interX = std::max(0, std::min(a[2], b[2]) - std::max(a[0], b[0]));
                    int interY = std::max(0, std::min(a[3], b[3]) - std::max(a[1], b[1]));
                    int interArea = interX * interY;
                    if (interArea <= 0) continue;
                    int areaA = (a[2] - a[0]) * (a[3] - a[1]);
                    int areaB = (b[2] - b[0]) * (b[3] - b[1]);
                    float iou = (float)interArea / std::min(areaA, areaB);
                    if (iou > 0.3f) {
                        a[0] = std::min(a[0], b[0]);
                        a[1] = std::min(a[1], b[1]);
                        a[2] = std::max(a[2], b[2]);
                        a[3] = std::max(a[3], b[3]);
                        tempBoxes.erase(tempBoxes.begin() + j);
                        changed = true;
                        break;
                    }
                }
                if (changed) break;
            }
        }
        
        // 4. 映射回原图坐标并生成四点框
        for (auto& b : tempBoxes) {
            int bx = b[0], by = b[1], bw = b[2] - b[0], bh = b[3] - b[1];
            // 过滤太小的框
            if (bw < 5 || bh < 5) continue;
            
            // unclip 扩展
            int cx = bx + bw / 2;
            int cy = by + bh / 2;
            int newW = (int)(bw * unclipRatio);
            int newH = (int)(bh * unclipRatio);
            int newX = std::max(0, cx - newW / 2);
            int newY = std::max(0, cy - newH / 2);
            newW = std::min(mapW, newX + newW) - newX;
            newH = std::min(mapH, newY + newH) - newY;
            
            if (newW < 5 || newH < 5) continue;
            
            // 将 map 坐标映射回检测输入尺寸 (map 是 det 的 1/4 下采样)
            float sx = (float)width / mapW;
            float sy = (float)height / mapH;
            
            std::vector<int> box = {
                (int)(newX * sx), (int)(newY * sy),
                (int)((newX + newW) * sx), (int)(newY * sy),
                (int)((newX + newW) * sx), (int)((newY + newH) * sy),
                (int)(newX * sx), (int)((newY + newH) * sy)
            };
            boxes.push_back(box);
        }
    }
    
    return true;
}

// ============================================================
// 识别模型推理
// ============================================================

bool OCREngine::runRecognitionFromRGB(const uint8_t* rgbData, int imgW, int imgH,
                                      const std::vector<std::vector<int>>& boxes,
                                      float scaleX, float scaleY,
                                      std::vector<OCRBox>& results) {
    // rgbData 已经是原始 RGB 像素数据
    
    auto& predictor = m_recPredictor;
    auto inputTensor = predictor->GetInput(0);
    
    for (auto& box : boxes) {
        // box 是检测模型输出的坐标 (基于检测输入尺寸)
        // 需要映射回原图坐标
        int x0 = (int)(box[0] * scaleX);
        int y0 = (int)(box[1] * scaleY);
        int x1 = (int)(box[2] * scaleX);
        int y1 = (int)(box[3] * scaleY);
        int x2 = (int)(box[4] * scaleX);
        int y2 = (int)(box[5] * scaleY);
        int x3 = (int)(box[6] * scaleX);
        int y3 = (int)(box[7] * scaleY);
        
        int minX = std::max(0, std::min({x0, x1, x2, x3}));
        int minY = std::max(0, std::min({y0, y1, y2, y3}));
        int maxX = std::min(imgW - 1, std::max({x0, x1, x2, x3}));
        int maxY = std::min(imgH - 1, std::max({y0, y1, y2, y3}));
        
        // 诊断已关闭
        
        int cropW = maxX - minX + 1;
        int cropH = maxY - minY + 1;
        
        if (cropW <= 2 || cropH <= 2) continue;
        
        // 裁剪并缩放到识别模型输入尺寸 [REC_IMG_H, REC_IMG_W]
        float aspectRatio = (float)cropW / cropH;
        int resizeW = REC_IMG_W;
        int resizeH = REC_IMG_H;
        
        // 保持宽高比
        if (aspectRatio > (float)REC_IMG_W / REC_IMG_H) {
            resizeH = (int)(REC_IMG_W / aspectRatio);
            resizeH = std::max(1, resizeH);
        } else {
            resizeW = (int)(REC_IMG_H * aspectRatio);
            resizeW = std::max(1, resizeW);
        }
        
        // 裁剪 ROI
        std::vector<uint8_t> crop(cropW * cropH * 3);
        for (int row = 0; row < cropH; row++) {
            for (int col = 0; col < cropW; col++) {
                int srcIdx = ((minY + row) * imgW + (minX + col)) * 3;
                int dstIdx = (row * cropW + col) * 3;
                for (int c = 0; c < 3; c++) {
                    crop[dstIdx + c] = rgbData[srcIdx + c];
                }
            }
        }
        
        // 缩放
        std::vector<uint8_t> resized(resizeW * resizeH * 3);
        bilinearResize(crop.data(), cropW, cropH, cropW,
                       resized.data(), resizeW, resizeH, 3);
        
        // padding 到 REC_IMG_W x REC_IMG_H (右侧 padding 0) — BGR 顺序
        std::vector<float> recInput(3 * REC_IMG_H * REC_IMG_W, 0.0f);
        for (int c = 0; c < 3; c++) {
            int srcC = 2 - c;  // R↔B swap for BGR
            for (int h = 0; h < resizeH; h++) {
                for (int w = 0; w < resizeW; w++) {
                    int srcIdx = (h * resizeW + w) * 3 + srcC;
                    int dstIdx = c * REC_IMG_H * REC_IMG_W + h * REC_IMG_W + w;
                    float val = (float)resized[srcIdx] / 255.0f;
                    val = (val - REC_MEAN[c]) / REC_STD[c];
                    recInput[dstIdx] = val;
                }
            }
        }
        
        // 推理
        std::vector<int64_t> inputShape = {1, 3, REC_IMG_H, REC_IMG_W};
        inputTensor->Resize(inputShape);
        memcpy(inputTensor->mutable_data<float>(), recInput.data(), recInput.size() * sizeof(float));
        predictor->Run();
        
        // 获取输出
        auto outputTensor = predictor->GetOutput(0);
        auto outputShape = outputTensor->shape();
        
        // 识别输出: [1, T, num_classes] — CTC 输出
        // 通常 T ≈ REC_IMG_W / 4 = 80
        int timeSteps = (int)outputShape[1];
        int numClasses = (int)outputShape[2];
        
        std::vector<float> outputData(timeSteps * numClasses);
        memcpy(outputData.data(), outputTensor->data<float>(), timeSteps * numClasses * sizeof(float));
        
        // CTC 解码 (greedy)
        std::string text;
        float totalScore = 0.0f;
        int validChars = 0;
        int prevClass = -1;
        
        for (int t = 0; t < timeSteps; t++) {
            float* probs = &outputData[t * numClasses];
            
            // 找最大概率的类
            int maxClass = 0;
            float maxProb = probs[0];
            for (int c = 1; c < numClasses; c++) {
                if (probs[c] > maxProb) {
                    maxProb = probs[c];
                    maxClass = c;
                }
            }
            
            // PP-OCR 模型 blank 在索引 0，字符从索引 1 开始映射到 dict[0..N-1]
            int blankId = 0;
            
            // 去重: 跳过 blank 和连续重复
            if (maxClass != blankId && maxClass != prevClass) {
                int charIdx = maxClass - 1;  // 模型类K → dict[K-1], dict有6624条对应类1..6624
                if (charIdx >= 0 && charIdx < (int)m_charDict.size()) {
                    text += m_charDict[charIdx];
                    totalScore += maxProb;
                    validChars++;
                }
            }
            prevClass = maxClass;
        }
        
        float avgScore = validChars > 0 ? totalScore / validChars : 0.0f;
        
        // 过滤低置信度结果
        if (avgScore >= m_config.recScoreThresh && !text.empty()) {
            OCRBox result;
            result.box = box;
            result.text = text;
            result.score = avgScore;
            results.push_back(result);
        }
    }
    
    return true;
}

} // namespace tspOCR
