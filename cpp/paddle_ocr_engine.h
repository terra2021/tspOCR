/**
 * tspOCR - PaddleOCR Engine for TouchSprite
 * 
 * 基于 Paddle Lite 的 OCR 推理引擎封装。
 * 管线: 检测(det) → 方向分类(cls, 可选) → 识别(rec)
 * 
 * 支持的模型: PP-OCRv4-mobile / PP-OCRv3-mobile (.nb 格式)
 */

#ifndef TSP_OCR_ENGINE_H
#define TSP_OCR_ENGINE_H

#include <string>
#include <vector>
#include <memory>

// Paddle Lite forward declarations
namespace paddle {
namespace lite_api {
class PaddlePredictor;
struct MobileConfig;
}
}

namespace tspOCR {

// ============================================================
// 数据结构
// ============================================================

/** OCR 识别结果中的单个文本块 */
struct OCRBox {
    std::vector<int> box;   // 8 个坐标值: [x0,y0, x1,y1, x2,y2, x3,y3]
    std::string text;        // 识别出的文字
    float score;             // 置信度 0.0~1.0
};

/** OCR 引擎初始化配置 */
struct OCREngineConfig {
    std::string modelDir;        // 模型文件所在目录
    std::string detModelFile;    // 检测模型文件名 (默认 "det.nb")
    std::string clsModelFile;    // 方向分类模型文件名 (默认 "cls.nb", 可选)
    std::string recModelFile;    // 识别模型文件名 (默认 "rec.nb")
    std::string dictFile;        // 字符字典文件路径 (默认 "ppocr_keys_v1.txt")
    
    int cpuThreads      = 4;    // CPU 线程数
    bool enableCls      = true; // 是否启用方向分类
    
    // 检测参数
    float detDbThresh    = 0.3f;  // DB 二值化阈值
    float detBoxThresh   = 0.5f;  // 检测框过滤阈值
    float detUnclipRatio = 1.8f;  // DB unclip 比例
    int   detMaxSideLen  = 960;   // 检测输入最大边长
    
    // 识别参数
    float recScoreThresh = 0.5f;  // 识别结果过滤阈值
    int   recImageWidth  = 320;   // 识别输入宽度
    
    OCREngineConfig() = default;
};

// ============================================================
// OCR 引擎类
// ============================================================

class OCREngine {
public:
    OCREngine();
    ~OCREngine();
    
    // 禁止拷贝
    OCREngine(const OCREngine&) = delete;
    OCREngine& operator=(const OCREngine&) = delete;
    
    /**
     * 初始化引擎
     * @param config 配置参数
     * @return true 成功, false 失败 (通过 lastError() 获取错误信息)
     */
    bool init(const OCREngineConfig& config);
    
    /**
     * 识别图片中的文字
     * @param imageData   图片原始数据 (PNG/JPEG 编码的字节流)
     * @param imageSize   数据长度
     * @param results     输出: 识别结果列表
     * @return true 成功
     */
    bool detect(const uint8_t* imageData, size_t imageSize,
                std::vector<OCRBox>& results);
    
    /**
     * 识别图片指定区域中的文字 (裁剪后识别)
     * @param imageData   图片原始数据
     * @param imageSize   数据长度
     * @param x, y        区域左上角坐标
     * @param w, h        区域宽高
     * @param results     输出: 识别结果列表
     * @return true 成功
     */
    bool detectRegion(const uint8_t* imageData, size_t imageSize,
                      int x, int y, int w, int h,
                      std::vector<OCRBox>& results);
    
    /**
     * 释放资源
     */
    void release();
    
    /**
     * 获取最后一次错误信息
     */
    const std::string& lastError() const { return m_lastError; }
    
    /**
     * 是否已初始化
     */
    bool isInitialized() const { return m_initialized; }

private:
    bool loadModel(const std::string& modelPath,
                   std::shared_ptr<paddle::lite_api::PaddlePredictor>& predictor);
    
    bool loadDictionary(const std::string& dictPath);
    
    // 检测模型推理 → 得到文本框
    bool runDetection(const std::vector<float>& input, int width, int height,
                      std::vector<std::vector<int>>& boxes);
    
    // 基于原始 RGB 像素的识别 (内部路径, 被 detect 和 detectRegion 调用)
    bool detectFromRGB(const uint8_t* rgbData, int imgW, int imgH,
                       std::vector<OCRBox>& results);
    
    // 对每个文本框裁剪并识别 (基于原始 RGB 像素)
    bool runRecognitionFromRGB(const uint8_t* rgbData, int imgW, int imgH,
                               const std::vector<std::vector<int>>& boxes,
                               float scaleX, float scaleY,
                               std::vector<OCRBox>& results);
    
    // 工具函数
    void setLastError(const std::string& err) { m_lastError = err; }

private:
    bool m_initialized = false;
    OCREngineConfig m_config;
    std::string m_lastError;
    
    // Paddle Lite predictors
    std::shared_ptr<paddle::lite_api::PaddlePredictor> m_detPredictor;
    std::shared_ptr<paddle::lite_api::PaddlePredictor> m_clsPredictor;
    std::shared_ptr<paddle::lite_api::PaddlePredictor> m_recPredictor;
    
    // 字符字典
    std::vector<std::string> m_charDict;
};

} // namespace tspOCR

#endif // TSP_OCR_ENGINE_H
