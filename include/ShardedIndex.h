/**
 * @file ShardedIndex.h
 * @brief 分片索引：把「数据装不进内存」这件事显式建模，让 io_uring 有真实的用武之地
 *
 * 【为什么需要分片】
 *   单库时 530,449 条向量码 389 MB，全塞进内存没问题 —— 查询零磁盘 IO，
 *   io_uring 无从发挥（这是前面所有实验的结论）。
 *
 *   但规模上去之后：
 *     1000 万条 × 768 B = 7.7 GB 的码，装不进内存
 *     → 码必须按需从磁盘加载
 *     → 一次查询要读多个分片、多个簇的码段（散落随机读）
 *     → 这才是 io_uring 的目标场景
 *
 * 【分片怎么切】
 *   每片 132,612 条，各自有独立的 IVF（K=500，质心 1.97 MB）和 sq8 文件（97 MB）。
 *   质心常驻内存（4 片共 8 MB），码按需读。
 *
 * 【三种取码模式，用来做对照实验】
 *   Resident : 启动时把 4 片的码全加载进内存（= 现在单库的做法），零 IO
 *   Pread    : 每次查询按行号逐条 pread（串行随机读）
 *   Uring    : 每次查询把 4 个分片要读的码段一次性提交给 io_uring（并行随机读）
 *
 *   Pread 与 Uring 的差值，就是 io_uring 的净收益。
 *
 * 【一个必须注意的点：簇内行号是散落的】
 *   聚类是按语义分的，与 id 顺序无关，所以同一簇的成员在文件里东一个西一个。
 *   实测平均「连续段长度」= 1.0 条 —— 想靠合并连续段来减少读次数是徒劳的，
 *   2650 条候选就是 2650 次随机读。这正是异步并行能体现价值的地方。
 */
#ifndef SHARDED_INDEX_H
#define SHARDED_INDEX_H

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

#include "IoUringReader.h"

namespace shard {

static constexpr int   DIM        = 768;
static constexpr size_t HDR       = 4096;
static constexpr size_t SQ8_PARAM = DIM * 8;          // 每维 (min, scale)
static constexpr size_t SQ8_CODES = HDR + SQ8_PARAM;

enum class CodeSource { Resident, Pread, Uring };

struct Stats {
    double msPlan     = 0;   // 选簇 + 规划读
    double msRead     = 0;   // 读码（resident 模式下为 0）
    double msScore    = 0;   // 打分
    size_t bytesRead  = 0;   // 本次查询读了多少字节
    size_t readReqs   = 0;   // 发了多少个读请求
    size_t candidates = 0;   // 候选总数
};

/**
 * @brief 单个分片
 */
class Shard {
public:
    ~Shard()
    {
        if (sq8Fd_ >= 0) ::close(sq8Fd_);
    }

    bool open(const std::string& dir, int shardId, size_t globalStart)
    {
        id_          = shardId;
        globalStart_ = globalStart;

        // ---- IVF：质心 + 归属 ----
        std::string ivfPath = dir + "/shard_" + std::to_string(shardId) + "/ivf.bin";
        FILE* fp = std::fopen(ivfPath.c_str(), "rb");
        if (!fp) {
            std::fprintf(stderr, "[Shard%d] 打不开 %s\n", shardId, ivfPath.c_str());
            return false;
        }
        int32_t dim = 0, k = 0, ntotal = 0;
        if (std::fread(&dim, 4, 1, fp) != 1
            || std::fread(&k, 4, 1, fp) != 1
            || std::fread(&ntotal, 4, 1, fp) != 1) {
            std::fclose(fp);
            return false;
        }
        if (dim != DIM || k <= 0 || ntotal <= 0) {
            std::fprintf(stderr, "[Shard%d] ivf 头异常 dim=%d K=%d n=%d\n", shardId, dim, k, ntotal);
            std::fclose(fp);
            return false;
        }
        K_ = k;
        count_ = static_cast<size_t>(ntotal);
        centroids_.resize(static_cast<size_t>(K_) * DIM);
        if (std::fread(centroids_.data(), sizeof(float), centroids_.size(), fp) != centroids_.size()) {
            std::fclose(fp);
            return false;
        }
        std::vector<int32_t> assign(count_);
        if (std::fread(assign.data(), sizeof(int32_t), count_, fp) != count_) {
            std::fclose(fp);
            return false;
        }
        std::fclose(fp);

        // 构建倒排表：簇号 -> 片内行号列表（升序）
        inverted_.assign(K_, {});
        for (size_t i = 0; i < count_; ++i) {
            int c = assign[i];
            if (c >= 0 && c < K_) {
                inverted_[c].push_back(static_cast<int>(i));
            }
        }

        // ---- sq8：量化参数 + 码（码默认不读，按需）----
        std::string sq8Path = dir + "/shard_" + std::to_string(shardId) + "/sq8.bin";
        sq8Fd_ = ::open(sq8Path.c_str(), O_RDONLY);
        if (sq8Fd_ < 0) {
            std::fprintf(stderr, "[Shard%d] 打不开 %s\n", shardId, sq8Path.c_str());
            return false;
        }
        unsigned char h[HDR];
        if (::pread(sq8Fd_, h, HDR, 0) != static_cast<ssize_t>(HDR)) {
            return false;
        }
        int32_t cnt = 0;
        std::memcpy(&cnt, h + 16, 4);
        if (static_cast<size_t>(cnt) != count_) {
            std::fprintf(stderr, "[Shard%d] sq8 条数 %d 与 ivf %zu 不符\n", shardId, cnt, count_);
            return false;
        }
        std::vector<float> params(DIM * 2);
        if (::pread(sq8Fd_, params.data(), SQ8_PARAM, HDR) != static_cast<ssize_t>(SQ8_PARAM)) {
            return false;
        }
        mins_.resize(DIM);
        scales_.resize(DIM);
        for (int d = 0; d < DIM; ++d) {
            mins_[d]   = params[d * 2];
            scales_[d] = params[d * 2 + 1];
        }
        return true;
    }

    /** @brief 模式 A：把本片全部码读进内存（= 单库时的做法） */
    bool loadResident()
    {
        const size_t bytes = count_ * DIM;
        resident_.resize(bytes);
        size_t off = 0;
        while (off < bytes) {
            const size_t chunk = std::min<size_t>(bytes - off, 1 << 24);
            ssize_t got = ::pread(sq8Fd_, resident_.data() + off, chunk, SQ8_CODES + off);
            if (got != static_cast<ssize_t>(chunk)) {
                return false;
            }
            off += chunk;
        }
        residentReady_ = true;
        return true;
    }

    size_t count() const { return count_; }
    size_t globalStart() const { return globalStart_; }
    int K() const { return K_; }
    const std::vector<int>& centroidList(int c) const { return inverted_[c]; }

    /** @brief 用质心选最近的 nprobe 个簇 */
    void selectClusters(const float* q, int nprobe, std::vector<std::pair<float, int> >& out) const
    {
        out.clear();
        out.reserve(K_);
        for (int c = 0; c < K_; ++c) {
            const float* cen = centroids_.data() + static_cast<size_t>(c) * DIM;
            float dot = 0.0f;
            for (int d = 0; d < DIM; ++d) {
                dot += q[d] * cen[d];
            }
            out.push_back(std::make_pair(dot, c));
        }
        const size_t keep = std::min<size_t>(static_cast<size_t>(nprobe), out.size());
        std::partial_sort(out.begin(), out.begin() + keep, out.end(),
                          [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                              return a.first > b.first;
                          });
        out.resize(keep);
    }

    /**
     * @brief 为给定簇收集候选行号（升序去重）
     */
    void collectRows(const std::vector<int>& clusters, std::vector<int>& rows) const
    {
        rows.clear();
        for (size_t i = 0; i < clusters.size(); ++i) {
            const int c = clusters[i];
            if (c >= 0 && c < K_) {
                rows.insert(rows.end(), inverted_[c].begin(), inverted_[c].end());
            }
        }
        std::sort(rows.begin(), rows.end());
        rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    }

    /** @brief 码在文件里的偏移（第 row 条，行号 0 基） */
    off_t codeOffset(int row) const
    {
        return static_cast<off_t>(SQ8_CODES) + static_cast<off_t>(row) * DIM;
    }

    const uint8_t* residentCode(int row) const
    {
        return resident_.data() + static_cast<size_t>(row) * DIM;
    }
    bool residentReady() const { return residentReady_; }
    int sq8Fd() const { return sq8Fd_; }
    const std::vector<float>& mins() const { return mins_; }
    const std::vector<float>& scales() const { return scales_; }

private:
    int id_ = -1;
    int sq8Fd_ = -1;
    int K_ = 0;
    size_t count_ = 0;
    size_t globalStart_ = 0;
    std::vector<float> centroids_;
    std::vector<float> mins_;
    std::vector<float> scales_;
    std::vector<std::vector<int> > inverted_;
    std::vector<uint8_t> resident_;
    bool residentReady_ = false;
};

/**
 * @brief 多分片检索
 */
class ShardedIndex {
public:
    bool open(const std::string& dataDir, int shardCount)
    {
        dataDir_ = dataDir;
        shards_.resize(shardCount);
        size_t g = 0;
        for (int i = 0; i < shardCount; ++i) {
            if (!shards_[i].open(dataDir, i, g)) {
                return false;
            }
            g += shards_[i].count();
        }
        total_ = g;
        // io_uring 环只建一次，跨分片复用（SQE 自带 fd 字段）
        if (!ring_.initRing(512)) {
            std::fprintf(stderr, "[Sharded] io_uring 初始化失败（Uring 模式不可用）\n");
        }
        return true;
    }

    /** 模式 A 预热：把所有分片的码加载进内存 */
    bool loadResidentAll()
    {
        for (size_t i = 0; i < shards_.size(); ++i) {
            if (!shards_[i].loadResident()) {
                return false;
            }
        }
        return true;
    }

    size_t total() const { return total_; }
    size_t shardCount() const { return shards_.size(); }

    /**
     * @brief 一次检索
     * @param out 输出 (score, globalId)，按分数降序，最多 topK 条
     */
    bool search(const float* query, int nprobe, int topK, CodeSource src,
                std::vector<std::pair<float, int> >& out, Stats& st)
    {
        out.clear();
        st = Stats();
        const size_t S = shards_.size();

        // ---------- 1. 选簇 + 收集候选行 ----------
        double t0 = nowMs();
        std::vector<std::vector<int> > rowsPerShard(S);
        std::vector<std::pair<float, int> > cl;
        for (size_t s = 0; s < S; ++s) {
            shards_[s].selectClusters(query, nprobe, cl);
            std::vector<int> clusters;
            clusters.reserve(cl.size());
            for (size_t i = 0; i < cl.size(); ++i) {
                clusters.push_back(cl[i].second);
            }
            shards_[s].collectRows(clusters, rowsPerShard[s]);
            st.candidates += rowsPerShard[s].size();
        }
        st.msPlan = nowMs() - t0;

        // ---------- 2. 取码 ----------
        double t1 = nowMs();
        // 每片的码缓冲（模式 A/B 用；C 用 io_uring 批量填）
        std::vector<std::vector<uint8_t> > codes(S);
        for (size_t s = 0; s < S; ++s) {
            codes[s].resize(rowsPerShard[s].size() * DIM);
        }

        if (src == CodeSource::Resident) {
            for (size_t s = 0; s < S; ++s) {
                if (!shards_[s].residentReady()) {
                    std::fprintf(stderr, "[Sharded] 分片 %zu 未做常驻加载\n", s);
                    return false;
                }
                for (size_t k = 0; k < rowsPerShard[s].size(); ++k) {
                    std::memcpy(&codes[s][k * DIM], shards_[s].residentCode(rowsPerShard[s][k]), DIM);
                }
            }
        } else if (src == CodeSource::Pread) {
            for (size_t s = 0; s < S; ++s) {
                for (size_t k = 0; k < rowsPerShard[s].size(); ++k) {
                    ssize_t got = ::pread(shards_[s].sq8Fd(), &codes[s][k * DIM], DIM,
                                          shards_[s].codeOffset(rowsPerShard[s][k]));
                    if (got != static_cast<ssize_t>(DIM)) {
                        return false;
                    }
                    st.readReqs++;
                }
                st.bytesRead += rowsPerShard[s].size() * DIM;
            }
        } else {
            // ---------- io_uring：按分片分组，每组一次批量提交 ----------
            // 同一个环可以混用不同 fd（每个 SQE 自带 fd 字段），
            // 所以要读 4 个分片就分 4 组提交，而不是为每个分片建一个环。
            for (size_t s = 0; s < S; ++s) {
                const size_t n = rowsPerShard[s].size();
                if (n == 0) {
                    continue;
                }
                std::vector<off_t>    offs(n);
                std::vector<uint32_t> lens(n, DIM);
                std::vector<size_t>   bufOffs(n);
                std::vector<char> tmp(n * DIM);
                for (size_t k = 0; k < n; ++k) {
                    offs[k]    = shards_[s].codeOffset(rowsPerShard[s][k]);
                    bufOffs[k] = k * DIM;
                }
                if (!ring_.readBatchIntoForFd(shards_[s].sq8Fd(), offs, lens, bufOffs, tmp)) {
                    return false;
                }
                std::memcpy(codes[s].data(), tmp.data(), n * DIM);
                st.readReqs += n;
                st.bytesRead += n * DIM;
            }
        }
        st.msRead = nowMs() - t1;

        // ---------- 3. 打分 ----------
        double t2 = nowMs();
        std::vector<std::pair<float, int> > all;
        all.reserve(st.candidates);
        for (size_t s = 0; s < S; ++s) {
            const std::vector<float>& mins = shards_[s].mins();
            const std::vector<float>& scales = shards_[s].scales();
            std::vector<float> weight(DIM);
            float base = 0.0f;
            for (int d = 0; d < DIM; ++d) {
                weight[d] = query[d] * scales[d];
                base += query[d] * mins[d];
            }
            const size_t n = rowsPerShard[s].size();
            for (size_t k = 0; k < n; ++k) {
                const uint8_t* code = &codes[s][k * DIM];
                float sum = base;
                for (int d = 0; d < DIM; ++d) {
                    sum += weight[d] * static_cast<float>(code[d]);
                }
                const int globalId = static_cast<int>(shards_[s].globalStart() + rowsPerShard[s][k]) + 1;
                all.push_back(std::make_pair(sum, globalId));
            }
        }
        const size_t keep = std::min<size_t>(static_cast<size_t>(topK), all.size());
        std::partial_sort(all.begin(), all.begin() + keep, all.end(),
                          [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                              return a.first > b.first;
                          });
        all.resize(keep);
        out.swap(all);
        st.msScore = nowMs() - t2;
        return true;
    }

private:
    static double nowMs()
    {
        using clk = std::chrono::steady_clock;
        return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
    }


    std::string dataDir_;
    std::vector<Shard> shards_;
    size_t total_ = 0;
    IoUringReader ring_;
};

} // namespace shard

#endif
