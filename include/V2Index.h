/**
 * @file V2Index.h
 * @brief v2 检索层的两个组件：SQ8 粗排索引 + 定长向量文件
 *
 * 【为什么要拆成两个】
 *   检索分两步，对数据的要求完全不同：
 *
 *     粗排：候选可能上千条，要扫得快 → 数据必须小、必须在内存
 *           → SQ8 码（768 B/条，全量常驻 389 MB），整数运算
 *
 *     精排：只剩 top-K（200 条），要算得准 → 数据必须完整精度
 *           → vectors.bin 定长数组，按偏移直接 pread，不走 B 树
 *
 * 【为什么定长数组能"直接定位"】
 *   vectors.bin 是 [4KB 头][第0条 3072B][第1条 3072B]...
 *   所以第 i 条的偏移 = 4096 + i * 3072，一次乘法。
 *   SQLite 做不到这一点：它的行是变长的（title/content 长度不一、可能溢出到额外页），
 *   第 i 行的位置算不出来，只能从 B+ 树根往下走几层页再解行格式。
 */
#ifndef V2_INDEX_H
#define V2_INDEX_H

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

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

// ============================================================
// 定长向量文件（精排用）
//
// 文件格式：
//   [0..8)    magic "AEVEC2\0\0"
//   [8..12)   version
//   [12..16)  dim
//   [16..20)  count
//   [4096 + i*3072) 第 i 条 FP32 向量（i 从 0 开始，对应 id = i+1）
// ============================================================
class VectorFile {
public:
    ~VectorFile()
    {
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }

    bool open(const std::string& path)
    {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            std::fprintf(stderr, "[VectorFile] 打不开 %s\n", path.c_str());
            return false;
        }
        unsigned char hdr[4096];
        if (::pread(fd_, hdr, sizeof(hdr), 0) != static_cast<ssize_t>(sizeof(hdr))) {
            return false;
        }
        if (std::memcmp(hdr, "AEVEC2", 6) != 0) {
            std::fprintf(stderr, "[VectorFile] magic 不匹配\n");
            return false;
        }
        int32_t count = 0;
        std::memcpy(&dim_, hdr + 12, 4);
        std::memcpy(&count, hdr + 16, 4);
        n_ = static_cast<size_t>(count);
        return dim_ > 0 && n_ > 0;
    }

    int dim() const { return dim_; }
    size_t size() const { return n_; }
    bool isOpen() const { return fd_ >= 0; }

    /** 第 i 条向量在文件里的偏移：一次乘法，不需要任何索引 */
    off_t offsetOf(size_t i) const
    {
        return static_cast<off_t>(4096) + static_cast<off_t>(i) * 3072;
    }

    /** @brief 读第 i 条（0-based）的 FP32 向量到 out（长度 >= dim） */
    bool readVector(size_t i, float* out) const
    {
        if (fd_ < 0 || i >= n_) {
            return false;
        }
        const size_t bytes = static_cast<size_t>(dim_) * sizeof(float);
        ssize_t got = ::pread(fd_, out, bytes, offsetOf(i));
        return got == static_cast<ssize_t>(bytes);
    }

    /**
     * @brief 批量读多条（顺序 pread）
     *
     * 这里是同步循环 pread，每条约 2~4 µs 系统调用开销。
     * 200 条大约 0.5 ms —— 已经比原来「从 SQLite 捞 600 条」的 20 ms 快 40 倍。
     * io_uring 版本可以把这 200 次合并成一次提交，但对整体 65 ms 来说只值零点几毫秒，
     * 所以先留这个简单实现，作为后续可选项。
     */
    bool readVectors(const std::vector<int>& rows, std::vector<float>& out) const
    {
        const size_t D = static_cast<size_t>(dim_);
        out.resize(rows.size() * D);
        for (size_t k = 0; k < rows.size(); ++k) {
            if (!readVector(static_cast<size_t>(rows[k]), &out[k * D])) {
                return false;
            }
        }
        return true;
    }

private:
    int fd_ = -1;
    int dim_ = 0;
    size_t n_ = 0;
};

#endif
