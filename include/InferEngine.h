#ifndef INFER_ENGINE_HPP
#define INFER_ENGINE_HPP

/**
 * @file InferEngine.hpp
 * @brief 基于 ONNX Runtime C API 的 BERT 模型推理引擎（声明）
 *
 * 使用 ONNX Runtime 1.25.1 的 C API（onnxruntime_c_api.h）完成模型加载和推理。
 * 注意：ONNX Runtime 1.25.1 的 C API 头文件中使用了 noexcept 作为函数指针类型的一部分
 * （C++17 特性），因此本项目需要使用 C++17 编译。
 *
 * 本文件提供：
 * 1. BertInferEngine —— 加载 model.onnx，执行 BERT 推理，返回 768 维句向量
 * 2. 自动处理 tokenize、padding、mean pooling、L2 归一化
 *
 * 依赖：
 *   - onnxruntime_c_api.h（位于 model/onnxruntime_lib/include/）
 *   - libonnxruntime.so（位于 model/onnxruntime_lib/lib/）
 *   - WordPieceTokenizer.hpp
 */

#include <onnxruntime_c_api.h>
#include "WordPieceTokenizer.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

// ============================================================
// 常量定义
// ============================================================

/// BERT 模型最大序列长度（来自 config.json max_position_embeddings）
static const size_t BERT_MAX_SEQ_LEN = 512;

/// BERT 隐藏层维度（来自 config.json hidden_size）
static const size_t BERT_HIDDEN_SIZE = 768;

/**
 * @brief 推理时序列长度的「分桶粒度」（单位：token）
 *
 * 取 1 表示「用精确长度」：realLen 是多少就推理多少，一点 padding 都不加。
 * 取 8 表示「向上取整到 8 的倍数」：realLen = 3 时按 8 推理。
 *
 * 为什么默认取 1（精确长度）：
 *   1. 语义最干净。[PAD] 虽然被 attention_mask 标成 0，但实测这个模型的 mask
 *      并没有把 padding 完全屏蔽（padding 里填 0 还是填别的词，输出余弦差 0.98），
 *      所以 padding 越少，结果越接近「真实长度推理」的语义。
 *   2. 实测更快。短查询 9.8 ms（精确）vs 11.7 ms（桶 8），长查询 29 ms vs 36 ms。
 *      也就是说「形状种类多」并没有带来额外开销，ONNX Runtime 处理动态形状很好。
 *
 * 什么时候可以改成 8 或 16：
 *   如果将来发现长时间运行后内存（arena）增长明显，或者日志里出现大量
 *   「shape 变化导致重新规划」，可以把这里调大一点换取形状稳定性。
 *   改动只涉及这一个常量，不需要动其他代码。
 */
static const size_t BERT_SEQ_LEN_BUCKET = 1;

/**
 * @brief 推理时序列长度的下限（单位：token）
 *
 * 取 1 表示不设下限（真实多长就多长）。只有极端的空输入才会走到兜底逻辑，
 * 那种情况在 encodeSingle() 里已经补了 [CLS] + [SEP]。
 */
static const size_t BERT_MIN_INFER_SEQ_LEN = 1;

// ============================================================
// BertInferEngine —— BERT 模型推理引擎
// ============================================================

/**
 * @brief BERT 模型推理引擎
 *
 * 封装 ONNX Runtime 的完整推理流程：
 * 1. 加载 model.onnx
 * 2. 接收文本 → WordPieceTokenizer 分词 → Padding
 * 3. 构建 input_ids / attention_mask / token_type_ids 三个张量
 * 4. 执行 ONNX Runtime 推理
 * 5. 从 last_hidden_state 提取句向量（mean pooling + L2 归一化）
 *
 * 使用示例：
 * @code
 *   BertInferEngine engine("model/model.onnx", "model/tokenizer.json");
 *   std::vector<float> emb = engine.encode("你好世界");
 *   // emb.size() == 768
 * @endcode
 *
 * @note 必须使用 C++17 或更高版本编译（ONNX Runtime 1.25.1 要求）
 *
 * @note 线程安全说明（2026-12 去锁）：
 *   encode() 现在可以真正并发调用，同一实例被多个线程同时推理是安全的：
 *     - 输入缓冲区已改为每次调用的局部变量，不存在共享
 *     - OrtSession::Run() 本身线程安全（ONNX Runtime 官方文档确认）
 *   实测：去锁前 8 核只用 2.7 核（一次推理 intra_op=2 线程，被锁串行）；
 *   去锁后多个请求可并行推理，CPU 能跑满。
 */
class BertInferEngine {
public:
    /**
     * @brief 构造推理引擎
     * @param model_path    ONNX 模型文件路径（如 "model/model.onnx"）
     * @param vocab_path    tokenizer.json 路径（由 WordPieceTokenizer 使用）
     *
     * @throws std::runtime_error 如果模型加载或 ORT 初始化失败
     */
    BertInferEngine(const std::string& model_path, const std::string& vocab_path);

    /// 析构函数 —— 自动通过 unique_ptr 释放所有 ORT 资源
    ~BertInferEngine() = default;

    // 禁止拷贝
    BertInferEngine(const BertInferEngine&) = delete;
    BertInferEngine& operator=(const BertInferEngine&) = delete;

    // ============================================================
    // 公有接口
    // ============================================================

    /**
     * @brief 将文本编码为 768 维句向量
     * @param text  输入文本（UTF-8 编码）
     * @return std::vector<float>  L2 归一化后的 768 维句向量
     *
     * 流程：Tokenizer → Padding → BERT 推理 → Mean Pooling → L2 归一化
     */
    std::vector<float> encode(const std::string& text);

    /**
     * @brief 批量编码多段文本
     * @param texts  输入文本数组
     * @return std::vector<std::vector<float>>  每个文本对应的 768 维句向量
     */
    std::vector<std::vector<float>> encodeBatch(const std::vector<std::string>& texts);

    /// 获取 embedding 维度
    size_t dim() const { return BERT_HIDDEN_SIZE; }

    /// 获取最大序列长度
    size_t maxSeqLen() const { return BERT_MAX_SEQ_LEN; }

private:
    // ============================================================
    // 内部类：ONNX Runtime 资源 RAII 包装
    // ============================================================

    /// 用于 OrtEnv 的删除器
    struct EnvDeleter {
        const OrtApi* api = nullptr;
        void operator()(OrtEnv* p) const {
            if (p && api) api->ReleaseEnv(p);
        }
    };

    /// 用于 OrtSessionOptions 的删除器
    struct SessionOptionsDeleter {
        const OrtApi* api = nullptr;
        void operator()(OrtSessionOptions* p) const {
            if (p && api) api->ReleaseSessionOptions(p);
        }
    };

    /// 用于 OrtSession 的删除器
    struct SessionDeleter {
        const OrtApi* api = nullptr;
        void operator()(OrtSession* p) const {
            if (p && api) api->ReleaseSession(p);
        }
    };

    /// 用于 OrtMemoryInfo 的删除器
    struct MemoryInfoDeleter {
        const OrtApi* api = nullptr;
        void operator()(OrtMemoryInfo* p) const {
            if (p && api) api->ReleaseMemoryInfo(p);
        }
    };

    /// 用于 OrtValue 的删除器
    struct ValueDeleter {
        const OrtApi* api = nullptr;
        void operator()(OrtValue* p) const {
            if (p && api) api->ReleaseValue(p);
        }
    };

    using EnvPtr             = std::unique_ptr<OrtEnv,             EnvDeleter>;
    using SessionOptionsPtr  = std::unique_ptr<OrtSessionOptions,  SessionOptionsDeleter>;
    using SessionPtr         = std::unique_ptr<OrtSession,         SessionDeleter>;
    using MemoryInfoPtr      = std::unique_ptr<OrtMemoryInfo,      MemoryInfoDeleter>;
    using ValuePtr           = std::unique_ptr<OrtValue,           ValueDeleter>;

    // ============================================================
    // 内部方法
    // ============================================================

    /**
     * @brief 检查 OrtStatus，失败时抛出异常
     */
    static void checkStatus(OrtStatus* status, const std::string& msg);

    /**
     * @brief 对单条文本执行完整推理，返回归一化句向量
     */
    std::vector<float> encodeSingle(const std::string& text);

    /**
     * @brief 计算「本次推理实际要用的序列长度」
     * @param realLen  真实 token 数（含 [CLS] / [SEP]）
     * @return 经过「夹到上限 → 向上取整到桶 → 夹到下限」之后的长度
     *
     * 为什么单独抽成一个函数：
     *   长度计算规则将来可能要调（比如换成 16 的桶），抽出来只改一处，
     *   而且可以单独写测试验证边界（0、1、7、8、9、512、513）。
     */
    size_t computeInferLen(size_t realLen) const;

    /**
     * @brief 把 token 填进三个输入缓冲区（input_ids / attention_mask / token_type_ids）
     * @param tokenIds  分词结果
     * @param realLen   真实 token 数
     * @param inferLen  本次推理要用的长度（>= realLen）
     *
     * 约定：
     *   - [0, realLen)      填真实 token，attention_mask = 1
     *   - [realLen, inferLen) 填 0（即 [PAD]），attention_mask = 0
     *   - token_type_ids 全 0（单句任务不需要区分句子 A/B）
     */
    void fillInputTensors(const std::vector<size_t>& tokenIds,
                            size_t realLen,
                            size_t inferLen,
                            std::vector<int64_t>& outIds,
                            std::vector<int64_t>& outMask,
                            std::vector<int64_t>& outTypes);

    // ============================================================
    // 成员变量
    // ============================================================

    const OrtApi* api_ = nullptr;                      ///< ONNX Runtime C API 函数表
    EnvPtr            env_{nullptr, {nullptr}};         ///< ORT 环境
    SessionOptionsPtr sess_opts_{nullptr, {nullptr}};  ///< Session 选项
    MemoryInfoPtr     mem_info_{nullptr,  {nullptr}};  ///< CPU 内存信息
    SessionPtr        session_{nullptr, {nullptr}};     ///< ONNX Session，由 inferMutex_ 串行化访问

    WordPieceTokenizer tokenizer_;                     ///< WordPiece 分词器

    const char* input_names_[3]  = {};                 ///< 输入张量名称
    const char* output_names_[1] = {};                 ///< 输出张量名称

    // 输入缓冲区已改为 encodeSingle() 内的局部变量（见该函数）。
    // 原来它们是实例成员，多线程同时推理会互相踩数据，所以整段推理必须加锁；
    // 那把锁把 8 核机器只用成 2.7 核。改成局部变量后锁可以去掉
    //（OrtSession::Run() 本身线程安全，ONNX Runtime 官方文档确认）。

    /**
     * @brief 推理互斥锁（已停用，字段保留仅为兼容）
     *
     * 原来加锁有两个理由：输入缓冲区是共享成员、以及担心 Run() 不可重入。
     * 前者靠「缓冲区改为局部变量」解决；后者实测不成立 ——
     * ONNX Runtime 文档明确说明 InferenceSession::Run() 线程安全，可并发调用。
     *
     * 去掉之后：单次推理 intra_op=2 线程，最多 4 个推理并行，8 核能吃满。
     * 加锁时只能跑一个推理，CPU 停在 2.7 核，QPS 卡在 36。
     */
    mutable std::mutex inferMutex_;
};

#endif // INFER_ENGINE_HPP
