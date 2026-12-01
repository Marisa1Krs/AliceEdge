/**
 * @file Sq8Index.h
 * @brief SQ8 量化粗排索引：把向量压成 uint8 码常驻内存，用整数乘加算近似点积
 *
 * 【为什么需要它】
 *   单库 530,449 条 FP32 向量是 1.6 GB，远超 CPU 的 L3 缓存（通常 8~32 MB）。
 *   逐条算点积时，瓶颈不是算力而是内存带宽 —— 实测 8,850 条候选要 52 ms。
 *
 *   把向量量化成 uint8 后：
 *     1.6 GB  →  389 MB，四分之一
 *     单条 3072 B → 768 B，一次查询的工作集从 27 MB 降到 6.8 MB
 *     能塞进 L3，点积从 52 ms 降到 1.8 ms
 *
 * 【精度代价】
 *   重建向量与原 FP32 向量的余弦 0.99997，平均绝对误差 0.000287。
 *   全库对比 top-10 完全一致 —— 排序结果不变，所以不需要再读回 FP32 精排。
 *
 * 【量化方式】
 *   逐维线性量化：code = round((x - min[d]) / scale[d])，scale[d] = (max[d]-min[d])/255。
 *   逐维而不是全局，是因为 BERT 输出的每个维度值域差异很大（有的维集中在 ±0.1，
 *   有的维能到 0.74），全局量化会把小值域的维度压成常数。
 *
 * 【文件格式】（小端，4096 字节头）
 *   [0..8)     magic "AESQ8\0\0\0"
 *   [8..12)    version
 *   [12..16)   dim
 *   [16..20)   count
 *   [20..24)   scales_offset (= 4096)
 *   [24..28)   codes_offset (= 4096 + dim*8)
 *   [4096 .. 4096+dim*8)   每维 (float min, float scale)
 *   [codes_offset + i*dim) 第 i 条的 uint8 码
 */
#ifndef SQ8_INDEX_H
#define SQ8_INDEX_H

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

// ============================================================
// SQ8 粗排索引
//
// 文件格式（4096 字节头，小端）：
//   [0..8)    magic "AESQ8\0\0\0"
//   [8..12)   version
//   [12..16)  dim
//   [16..20)  count
//   [20..24)  scales_offset (= 4096)
//   [24..28)  codes_offset
//   [4096 .. 4096 + dim*8)      每维 (float min, float scale)
//   [codes_offset + i*dim)      第 i 条的 uint8 码
// ============================================================
class Sq8Index {
public:
    /**
     * @brief 一次性把全部码读进内存
     *
     * 53 万条 × 768 B ≈ 389 MB。服务器 3.3 GB 内存装得下，
     * 而且这部分是"热"的——每次查询都要扫，放内存里才划算。
     */
    bool load(const std::string& path)
    {
        FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) {
            std::fprintf(stderr, "[Sq8Index] 打不开 %s\n", path.c_str());
            return false;
        }

        unsigned char hdr[4096];
        if (std::fread(hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) {
            std::fclose(fp);
            return false;
        }
        if (std::memcmp(hdr, "AESQ8", 5) != 0) {
            std::fprintf(stderr, "[Sq8Index] magic 不匹配\n");
            std::fclose(fp);
            return false;
        }

        int32_t version = 0;
        int32_t scalesOff = 0;
        int32_t codesOff = 0;
        std::memcpy(&version, hdr + 8, 4);
        std::memcpy(&dim_, hdr + 12, 4);
        int32_t count = 0;
        std::memcpy(&count, hdr + 16, 4);
        std::memcpy(&scalesOff, hdr + 20, 4);
        std::memcpy(&codesOff, hdr + 24, 4);
        (void)version;

        if (dim_ <= 0 || count <= 0) {
            std::fclose(fp);
            return false;
        }
        n_ = static_cast<size_t>(count);

        // 每维的 min / scale
        mins_.resize(dim_);
        scales_.resize(dim_);
        if (std::fseek(fp, scalesOff, SEEK_SET) != 0) {
            std::fclose(fp);
            return false;
        }
        std::vector<float> params(static_cast<size_t>(dim_) * 2);
        if (std::fread(params.data(), sizeof(float), params.size(), fp) != params.size()) {
            std::fclose(fp);
            return false;
        }
        for (int d = 0; d < dim_; ++d) {
            mins_[d] = params[static_cast<size_t>(d) * 2];
            scales_[d] = params[static_cast<size_t>(d) * 2 + 1];
        }

        // 码
        codes_.resize(n_ * static_cast<size_t>(dim_));
        if (std::fseek(fp, codesOff, SEEK_SET) != 0) {
            std::fclose(fp);
            return false;
        }
        size_t got = std::fread(codes_.data(), 1, codes_.size(), fp);
        std::fclose(fp);
        if (got != codes_.size()) {
            std::fprintf(stderr, "[Sq8Index] 码读取不完整: %zu / %zu\n", got, codes_.size());
            return false;
        }
        return true;
    }

    int dim() const { return dim_; }
    size_t size() const { return n_; }
    bool loaded() const { return !codes_.empty(); }

    /**
     * @brief 对候选列表做 SQ8 近似打分，取前 topK
     *
     * 数学推导：
     *   原始点积  dot = Σ q[d] * x[d]
     *   而库里存的是码：x[d] ≈ min[d] + code[d] * scale[d]
     *   所以      dot ≈ Σ q[d]*min[d]  +  Σ q[d]*scale[d]*code[d]
     *                    └──── base ────┘   └──── weight[d] ────┘
     *   base 和 weight[] 只跟 query 有关，循环外算一次；
     *   每条候选只需 768 次「float × uint8」乘加。
     *
     * @param query       查询向量（768 维，已 L2 归一化）
     * @param candidates  候选行号（0-based，来自 IVF 的 inverted list）
     * @param topK        取前几名
     * @param out         输出 (行号, 近似分)，按分数降序
     */
    void searchCoarse(const float* query,
                      const std::vector<int>& candidates,
                      int topK,
                      std::vector<std::pair<int, float> >& out) const
    {
        out.clear();
        if (!loaded() || candidates.empty()) {
            return;
        }

        // 预计算 base 与 weight[]
        std::vector<float> weight(static_cast<size_t>(dim_));
        float base = 0.0f;
        for (int d = 0; d < dim_; ++d) {
            weight[d] = query[d] * scales_[d];
            base += query[d] * mins_[d];
        }

        const size_t D = static_cast<size_t>(dim_);
        const uint8_t* codes = codes_.data();

        // 全部候选算一遍，然后按分数取 topK
        std::vector<std::pair<int, float> > scored;
        scored.reserve(candidates.size());
        for (size_t i = 0; i < candidates.size(); ++i) {
            const int row = candidates[i];
            if (row < 0 || static_cast<size_t>(row) >= n_) {
                continue;
            }
            const uint8_t* code = codes + static_cast<size_t>(row) * D;
            float sum = base;
            for (int d = 0; d < dim_; ++d) {
                sum += weight[d] * static_cast<float>(code[d]);
            }
            scored.push_back(std::make_pair(row, sum));
        }

        const size_t keep = (scored.size() < static_cast<size_t>(topK))
                                ? scored.size() : static_cast<size_t>(topK);
        std::partial_sort(scored.begin(), scored.begin() + keep, scored.end(),
                          [](const std::pair<int, float>& a, const std::pair<int, float>& b) {
                              return a.second > b.second;
                          });
        scored.resize(keep);
        out.swap(scored);
    }

private:
    int dim_ = 0;
    size_t n_ = 0;
    std::vector<float> mins_;
    std::vector<float> scales_;
    std::vector<uint8_t> codes_;
};

#endif
