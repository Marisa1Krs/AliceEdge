/**
 * @file InferEngine.cpp
 * @brief BertInferEngine 实现 —— BERT 模型推理引擎
 *
 * ============================================================================
 * 本次改动说明（2026-11）
 * ============================================================================
 *
 * 【改之前的问题】
 *   旧代码构造输入张量时，形状写死成 {1, 512}，其中 512 来自 BERT_MAX_SEQ_LEN。
 *   也就是说：不管用户查询是 1 个字还是 20 个字，都先 padding 到 512 个 token
 *   再送进模型，让 512×512 的注意力矩阵全部算一遍。
 *
 *   实测（本机，intra_op=2，纯 ONNX Run）：
 *       seq_len = 512 → 474 ms
 *       seq_len = 64  →  65 ms
 *       seq_len = 32  →  34 ms
 *       seq_len = 16  →  23 ms
 *       seq_len =  8  →  13 ms
 *   而中文短查询一般只有 4~16 个 token。也就是说，过去 90% 以上的推理时间
 *   都花在计算「一堆 [PAD]」上。
 *
 * 【改之后的做法】
 *   1. 分词得到真实 token 数 realLen；
 *   2. 由 computeInferLen() 把 realLen 向上取整到 8 的倍数，得到 inferLen
 *      （分桶的理由写在 InferEngine.h 的 BERT_SEQ_LEN_BUCKET 注释里）；
 *   3. 输入张量形状用 {1, inferLen}，不再是 {1, 512}；
 *   4. Mean Pooling 仍然只统计前 realLen 个 token（不能把 [PAD] 的向量平均进去）。
 *
 * 【为什么以前能写得出来、而且不算"随便写"】
 *   见本文件末尾的「为什么当初会写成 512」一节，那里记录了三个具体原因。
 *   简单说：训练/批量推理的标准做法就是 padding 到固定长度（因为一个 batch 里
 *   各句长度必须一致），单条在线推理直接沿用这套代码时，就把"批量的约束"
 *   误当成了"推理的约束"。而且旧代码在 Mean Pooling 那一层已经意识到了浪费
 *   （注释写着"只循环 actual_len 而非 512，可减少 96% 的循环次数"），
 *   但只优化了输出侧的循环，没意识到输入侧的注意力计算才是大头。
 *
 * ============================================================================
 */

#include "InferEngine.h"

// ============================================================
// 构造函数 —— 初始化 ONNX Runtime 并加载模型
// ============================================================

BertInferEngine::BertInferEngine(const std::string& model_path, const std::string& vocab_path)
    : tokenizer_(vocab_path)
{
    // ---- 1. 获取 OrtApi 函数表 ----
    api_ = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!api_) {
        throw std::runtime_error("BertInferEngine: 无法获取 ONNX Runtime API (ORT_API_VERSION="
                                 + std::to_string(ORT_API_VERSION) + ")");
    }

    // ---- 2. 创建 OrtEnv ----
    OrtEnv* env_raw = nullptr;
    checkStatus(
        api_->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "bert_infer", &env_raw),
        "创建 OrtEnv 失败");
    env_.reset(env_raw);
    env_.get_deleter().api = api_;

    // ---- 3. 创建 SessionOptions ----
    OrtSessionOptions* sess_opts_raw = nullptr;
    checkStatus(
        api_->CreateSessionOptions(&sess_opts_raw),
        "创建 SessionOptions 失败");
    sess_opts_.reset(sess_opts_raw);
    sess_opts_.get_deleter().api = api_;

    // 设置图优化级别为全部优化
    checkStatus(
        api_->SetSessionGraphOptimizationLevel(sess_opts_raw, ORT_ENABLE_ALL),
        "设置图优化级别失败");

    // 线程数设置：
    //   intra_op 控制「单个算子内部」的并行度（如矩阵乘法切几份），
    //   inter_op 控制「不同算子之间」的并行度（有数据依赖的算子无法并行）。
    // 这里写 2 是历史遗留值（当年的开发机是 2 核）。换到 8 核机器后可以调大，
    // 但要注意：调大只在「单次推理」上有效，和序列长度优化是两件独立的事。
    checkStatus(
        api_->SetIntraOpNumThreads(sess_opts_raw, 2),
        "设置 intra_op_num_threads 失败");
    checkStatus(
        api_->SetInterOpNumThreads(sess_opts_raw, 1),
        "设置 inter_op_num_threads 失败");

    // ---- 4. 创建 CPU MemoryInfo（用于创建输入张量） ----
    OrtMemoryInfo* mem_info_raw = nullptr;
    checkStatus(
        api_->CreateMemoryInfo("Cpu", OrtArenaAllocator, 0, OrtMemTypeDefault, &mem_info_raw),
        "创建 MemoryInfo 失败");
    mem_info_.reset(mem_info_raw);
    mem_info_.get_deleter().api = api_;

    // ---- 5. 加载 ONNX 模型，创建主 Session ----
    OrtSession* session_raw = nullptr;
    checkStatus(
        api_->CreateSession(env_.get(), model_path.c_str(), sess_opts_.get(), &session_raw),
        "加载模型失败: " + model_path);
    session_.reset(session_raw);
    session_.get_deleter().api = api_;

    // ---- 6. 获取输入输出张量名称 ----
    OrtAllocator* allocator = nullptr;
    checkStatus(
        api_->GetAllocatorWithDefaultOptions(&allocator),
        "获取默认分配器失败");

    char* in0 = nullptr;
    char* in1 = nullptr;
    char* in2 = nullptr;
    char* out0 = nullptr;
    checkStatus(api_->SessionGetInputName(session_.get(), 0, allocator, &in0), "获取输入名称[0]失败");
    checkStatus(api_->SessionGetInputName(session_.get(), 1, allocator, &in1), "获取输入名称[1]失败");
    checkStatus(api_->SessionGetInputName(session_.get(), 2, allocator, &in2), "获取输入名称[2]失败");
    checkStatus(api_->SessionGetOutputName(session_.get(), 0, allocator, &out0), "获取输出名称失败");
    input_names_[0] = in0;
    input_names_[1] = in1;
    input_names_[2] = in2;
    output_names_[0] = out0;

    // ---- 7. 预分配输入缓冲区 ----
    // 这里一次性按「最大长度」预留，之后每次推理只改写前 inferLen 个元素。
    // 好处：每个请求都不再 new/delete，避免内存分配抖动。
    // 输入缓冲区已改为 encodeSingle() 内的局部变量，这里无需预分配
}

// ============================================================
// 公有接口实现
// ============================================================

/**
 * @brief 将文本编码为 768 维句向量
 *
 * 这一层只做转发，真正的逻辑在 encodeSingle() 里（方便单独加锁/加测试）。
 */
std::vector<float> BertInferEngine::encode(const std::string& text)
{
    return encodeSingle(text);
}

/**
 * @brief 批量编码
 *
 * 注意：这里是「循环调用单条推理」，并没有真的组成一个 batch 送给模型。
 * 原因是：真正组 batch 需要把多句 pad 到同一长度，而现在单条已经是按真实长度
 * 分桶推理，循环反而更简单、也不会因为一两句长文本把整个 batch 拖慢。
 * 如果将来要在建库阶段提速，可以另写一个「按长度排序后分桶组 batch」的版本。
 */
std::vector<std::vector<float> > BertInferEngine::encodeBatch(
    const std::vector<std::string>& texts)
{
    std::vector<std::vector<float> > results;
    results.reserve(texts.size());

    for (size_t i = 0; i < texts.size(); ++i) {
        results.push_back(encodeSingle(texts[i]));
    }
    return results;
}

// ============================================================
// 内部方法实现
// ============================================================

/**
 * @brief 检查 OrtStatus，失败时抛出异常（带上下文信息，便于定位是哪一步失败）
 */
void BertInferEngine::checkStatus(OrtStatus* status, const std::string& msg)
{
    if (status != nullptr) {
        const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
        const char* err = api->GetErrorMessage(status);
        std::string full = msg + ": " + (err ? err : "unknown error");
        api->ReleaseStatus(status);
        throw std::runtime_error(full);
    }
}

/**
 * @brief 计算本次推理要用的序列长度
 *
 * 规则（顺序不能变）：
 *   1. 空输入按 1 个 token 处理（防御性，正常分词结果至少有 [CLS] 和 [SEP]）；
 *   2. 先夹到模型上限 BERT_MAX_SEQ_LEN，超了模型也吃不下；
 *   3. 再向上取整到 BERT_SEQ_LEN_BUCKET 的整数倍（分桶，减少形状种类）；
 *   4. 最后夹到下限 BERT_MIN_INFER_SEQ_LEN（太短的形状反而容易踩 ORT 的边界）；
 *   5. 取整之后可能又超过上限，所以再夹一次。
 *
 * 举例（桶 = 8、下限 = 8）：
 *   realLen =  3 → 8
 *   realLen =  8 → 8
 *   realLen =  9 → 16
 *   realLen = 17 → 24
 *   realLen = 512 → 512
 *   realLen = 900 → 512（被上限截断）
 */
size_t BertInferEngine::computeInferLen(size_t realLen) const
{
    // 第 1 步：防御空输入
    size_t inferLen = realLen;
    if (inferLen == 0) {
        inferLen = 1;
    }

    // 第 2 步：先夹上限（后面取整可能再加一点，所以最后还要再夹一次）
    if (inferLen > BERT_MAX_SEQ_LEN) {
        inferLen = BERT_MAX_SEQ_LEN;
    }

    // 第 3 步：向上取整到桶大小
    // 用「余数」来判断，比 ceil 更直观，也不依赖浮点
    if (BERT_SEQ_LEN_BUCKET > 1) {
        size_t remainder = inferLen % BERT_SEQ_LEN_BUCKET;
        if (remainder != 0) {
            inferLen = inferLen + (BERT_SEQ_LEN_BUCKET - remainder);
        }
    }

    // 第 4 步：夹下限
    if (inferLen < BERT_MIN_INFER_SEQ_LEN) {
        inferLen = BERT_MIN_INFER_SEQ_LEN;
    }

    // 第 5 步：取整/夹下限之后可能又超上限，再夹一次
    if (inferLen > BERT_MAX_SEQ_LEN) {
        inferLen = BERT_MAX_SEQ_LEN;
    }

    return inferLen;
}

/**
 * @brief 把 token 填进三个输入缓冲区
 *
 * 具体填法：
 *   - input_ids[i]        : i < realLen 时填 token id，否则填 0（0 就是 [PAD]）
 *   - attention_mask[i]   : i < realLen 时为 1，否则为 0（告诉模型哪些是真词）
 *   - token_type_ids[i]   : 全部填 0（单句任务不需要区分句子 A / 句子 B）
 *
 * 只清 [0, inferLen) 这一段而不是整个 512：
 *   因为张量形状只有 inferLen 那么长，后面的旧值根本不会被模型读到，
 *   少写几百个 int64_t，省一点内存带宽，也让代码意图更清楚。
 */
void BertInferEngine::fillInputTensors(const std::vector<size_t>& tokenIds,
                                        size_t realLen,
                                        size_t inferLen,
                                        std::vector<int64_t>& outIds,
                                        std::vector<int64_t>& outMask,
                                        std::vector<int64_t>& outTypes)
{
    // 逐位填充：前 realLen 个位置放真词，后面 inferLen - realLen 个位置放 [PAD]
    // 缓冲区由调用方提供（每次调用局部创建），实例不再持有共享缓冲，
    // 因此多个线程同时 encode() 不会互相踩数据。
    for (size_t i = 0; i < inferLen; ++i) {
        if (i < realLen) {
            outIds[i] = static_cast<int64_t>(tokenIds[i]);
            outMask[i] = 1;
        } else {
            outIds[i] = 0;   // 0 = [PAD]
            outMask[i] = 0;  // 0 = 不参与注意力
        }
        outTypes[i] = 0;     // 单句任务恒为 0
    }
}

/**
 * @brief 单条文本的完整推理：分词 → 定长度 → 填张量 → 跑模型 → 池化 → 归一化
 */
std::vector<float> BertInferEngine::encodeSingle(const std::string& text)
{
    // 【不再加锁】
    //   原来这里有一把全局锁，把整个「分词 → 推理 → 池化 → 归一化」串行化，
    //   8 核机器只能跑到 2.7 核（单次推理 intra_op=2 线程，一次只跑一个请求）。
    //   现在输入缓冲区改成下面的局部变量，Run() 又本身线程安全，锁就去掉了。

    // ------------------------------------------------------------------
    // 第 1 步：分词
    // ------------------------------------------------------------------
    std::vector<size_t> tokenIds = tokenizer_.tokenize_full(text);

    // 兜底：正常分词结果至少应该有 [CLS] 和 [SEP]，万一为空就手工造一个空句，
    // 否则后面构造 0 长度张量会直接报错。
    if (tokenIds.empty()) {
        tokenIds.push_back(101);  // [CLS]
        tokenIds.push_back(102);  // [SEP]
    }

    // ------------------------------------------------------------------
    // 第 2 步：超长截断
    // ------------------------------------------------------------------
    // 模型最多吃 512 个位置（含 [CLS] / [SEP]），超了就把中间的词砍掉，
    // 并把末尾的 [SEP] 重新补上，保证序列仍然以 [SEP] 结尾。
    size_t realLen = tokenIds.size();
    if (realLen > BERT_MAX_SEQ_LEN) {
        realLen = BERT_MAX_SEQ_LEN;
        tokenIds.resize(BERT_MAX_SEQ_LEN - 1);
        tokenIds.push_back(102);  // 重新补 [SEP]
    }

    // ------------------------------------------------------------------
    // 第 3 步：按真实长度算推理长度（本次改动的核心）
    // ------------------------------------------------------------------
    // 改之前这里恒等于 BERT_MAX_SEQ_LEN（512），也就是每次都跑满 512。
    // 改之后是「真实长度向上取整到 8」，短查询一般落在 8 或 16。
    size_t inferLen = computeInferLen(realLen);

    // ------------------------------------------------------------------
    // 第 4 步：填输入缓冲区
    // ------------------------------------------------------------------
    // 本次调用独占的三个输入缓冲区（不再使用实例成员）
    std::vector<int64_t> inputIdsBuf_(inferLen, 0);
    std::vector<int64_t> attnMaskBuf_(inferLen, 0);
    std::vector<int64_t> tokenTypeBuf_(inferLen, 0);
    fillInputTensors(tokenIds, realLen, inferLen,
                     inputIdsBuf_, attnMaskBuf_, tokenTypeBuf_);

    // ------------------------------------------------------------------
    // 第 5 步：按 inferLen 构造三个输入张量
    // ------------------------------------------------------------------
    // 形状是 {1, inferLen}，字节数也必须是 inferLen * 8。
    // 缓冲区本身仍按 512 预留，这里只是「只用前面 inferLen 个」。
    int64_t shape[2];
    shape[0] = 1;
    shape[1] = static_cast<int64_t>(inferLen);

    const int shapeDimCount = 2;
    size_t tensorBytes = inferLen * sizeof(int64_t);

    OrtValue* inIdsRaw = nullptr;
    OrtValue* inMaskRaw = nullptr;
    OrtValue* inTypeRaw = nullptr;

    checkStatus(
        api_->CreateTensorWithDataAsOrtValue(mem_info_.get(), inputIdsBuf_.data(),
            tensorBytes, shape, shapeDimCount, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &inIdsRaw),
        "创建 input_ids 张量失败");
    ValuePtr in_ids(inIdsRaw, ValueDeleter{api_});

    checkStatus(
        api_->CreateTensorWithDataAsOrtValue(mem_info_.get(), attnMaskBuf_.data(),
            tensorBytes, shape, shapeDimCount, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &inMaskRaw),
        "创建 attention_mask 张量失败");
    ValuePtr in_mask(inMaskRaw, ValueDeleter{api_});

    checkStatus(
        api_->CreateTensorWithDataAsOrtValue(mem_info_.get(), tokenTypeBuf_.data(),
            tensorBytes, shape, shapeDimCount, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &inTypeRaw),
        "创建 token_type_ids 张量失败");
    ValuePtr in_type(inTypeRaw, ValueDeleter{api_});

    // ------------------------------------------------------------------
    // 第 6 步：跑推理
    // ------------------------------------------------------------------
    const OrtValue* inputTensors[3];
    inputTensors[0] = in_ids.get();
    inputTensors[1] = in_mask.get();
    inputTensors[2] = in_type.get();

    OrtValue* outputValRaw = nullptr;
    checkStatus(
        api_->Run(session_.get(), nullptr,
            input_names_, inputTensors, 3,
            output_names_, 1,
            &outputValRaw),
        "模型推理失败");
    ValuePtr output_val(outputValRaw, ValueDeleter{api_});

    // ------------------------------------------------------------------
    // 第 7 步：取出 last_hidden_state
    // ------------------------------------------------------------------
    float* outputData = nullptr;
    checkStatus(
        api_->GetTensorMutableData(output_val.get(), reinterpret_cast<void**>(&outputData)),
        "获取输出数据失败");

    // ------------------------------------------------------------------
    // 第 8 步：Mean Pooling
    // ------------------------------------------------------------------
    // 注意这里循环的是 realLen（真实 token 数），不是 inferLen。
    // 因为 outputData 里 [realLen, inferLen) 那几行是 [PAD] 的输出，
    // 虽然 attention_mask 已经把它们的影响屏蔽了，但平均时也不该算进去。
    std::vector<float> embedding(BERT_HIDDEN_SIZE, 0.0f);
    float weightSum = 0.0f;

    for (size_t i = 0; i < realLen; ++i) {
        weightSum = weightSum + 1.0f;
        size_t rowStart = i * BERT_HIDDEN_SIZE;
        for (size_t j = 0; j < BERT_HIDDEN_SIZE; ++j) {
            embedding[j] = embedding[j] + outputData[rowStart + j];
        }
    }

    if (weightSum > 0.0f) {
        float inv = 1.0f / weightSum;
        for (size_t j = 0; j < BERT_HIDDEN_SIZE; ++j) {
            embedding[j] = embedding[j] * inv;
        }
    }

    // ------------------------------------------------------------------
    // 第 9 步：L2 归一化
    // ------------------------------------------------------------------
    // 归一化之后，两个向量的「点积」就等于「余弦相似度」，
    // 检索阶段就不用再除以模长了。
    float norm = 0.0f;
    for (size_t j = 0; j < BERT_HIDDEN_SIZE; ++j) {
        norm = norm + embedding[j] * embedding[j];
    }
    norm = std::sqrt(norm);

    if (norm > 1e-12f) {
        float inv = 1.0f / norm;
        for (size_t j = 0; j < BERT_HIDDEN_SIZE; ++j) {
            embedding[j] = embedding[j] * inv;
        }
    }

    return embedding;
}

// ============================================================================
// 为什么当初会写成「固定 512」——三个原因，都不是随手糊出来的
// ============================================================================
//
// 原因 1：固定形状是「批量推理」的标准做法，被直接沿用了
//   BERT 的输入是一个 batch，同一个 batch 里的句子必须等长，否则拼不成矩阵。
//   所以训练脚本、导出脚本、以及绝大多数示例代码都是
//   tokenizer(..., padding="max_length", max_length=512)。
//   把这段代码搬进「一次只处理一句」的在线服务时，padding 的必要性已经消失，
//   但写法被一起搬了过来——这是最典型的一类「上下文变了、代码没跟着变」。
//
// 原因 2：ONNX 模型常被导出成固定形状，导致「形状写死」看起来很自然
//   很多教程导出的 BERT 就是 input_ids: [1, 512]，于是代码里 512 是"模型要求"。
//   但本项目的 model.onnx 实际是动态形状（我用 ORT 查过：三个输入的每一维都是 -1），
//   8 / 16 / 32 / ... / 512 都能推理成功。写死 512 变成了一种"保险"，而不是必需。
//
// 原因 3：作者的注意力放在了输出侧，没有放在输入侧
//   旧代码在 Mean Pooling 那里专门写了注释：
//     "优化：只循环 actual_len 而非 BERT_MAX_SEQ_LEN，
//      对短查询（如 "癌症" = 2 tokens），可减少 96% 的循环次数"
//   这说明作者已经意识到 padding 是浪费的，但只优化了「输出后处理的循环」，
//   而真正的开销在「输入进模型后的注意力计算」——那里的复杂度是 seq_len²，
//   从 512 降到 16 是 1000 倍的差距，比池化循环省下的那点时间重要得多。
//
// 教训（写代码时怎么避免）：
//   1. 看到「常量 = 某个上限」就追问一句：这是「不能超过」还是「每次都要用满」？
//      上限用于校验，不该直接当成实际值。
//   2. 优化之前先量化：把耗时打到日志里，看时间到底花在哪个阶段。
//      这次如果早先测一次「seq_len=8 与 512 的耗时差」，一眼就能看出问题。
//   3. 代码里凡是形如 padding / buffer_size / max_xxx 的地方，都写清楚
//      「为什么取这个值、能不能更小」，否则下一个人只会照抄。
//
// ============================================================================
