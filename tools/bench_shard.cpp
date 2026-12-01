/**
 * @file bench_shard.cpp
 * @brief 分片检索的三种取码模式对照：Resident / Pread / Uring
 *
 * 目的：验证「数据装不进内存」时，io_uring 的跨分片并行读能不能把 IO 藏起来。
 *
 * 用法
 *   ./bench_shard -d data -n 10 -k 200 -r 30
 *     -d 数据目录（下面有 shard_0..3）
 *     -n 每个分片选几个簇
 *     -k topK
 *     -r 每种模式重复几次
 *     -q 可选：query 向量文件（768 float32）；不给就用第 5 条向量当 query
 */
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include "ShardedIndex.h"

// 把某个文件的页缓存全部丢掉（不需要 root，用的是 posix_fadvise）
static void dropFileCache(const std::string& path)
{
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return;
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
}

static double nowMs()
{
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

int main(int argc, char** argv)
{
    std::string dataDir = "data";
    int nprobe = 10;
    int topK = 200;
    int repeats = 30;
    std::string queryFile;
    bool cold = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "-d") dataDir = next();
        else if (a == "-n") nprobe = std::atoi(next().c_str());
        else if (a == "-k") topK = std::atoi(next().c_str());
        else if (a == "-r") repeats = std::atoi(next().c_str());
        else if (a == "-q") queryFile = next();
        else if (a == "-cold") cold = true;
    }

    std::printf("=== 分片检索三模式对照 ===\n");
    std::printf("数据目录 : %s\n", dataDir.c_str());
    std::printf("每片簇数 : %d\n", nprobe);
    std::printf("topK     : %d\n", topK);
    std::printf("重复次数 : %d\n\n", repeats);

    shard::ShardedIndex idx;
    const double tOpen = nowMs();
    if (!idx.open(dataDir, 4)) {
        std::fprintf(stderr, "分片打开失败\n");
        return 1;
    }
    std::printf("分片加载 : %.0f ms（4 片，质心 + 倒排表常驻，码未加载）\n", nowMs() - tOpen);
    std::printf("总条数   : %zu\n\n", idx.total());

    // ---- query 向量 ----
    std::vector<float> query(shard::DIM);
    if (!queryFile.empty()) {
        int fd = ::open(queryFile.c_str(), O_RDONLY);
        if (fd < 0 || ::read(fd, query.data(), shard::DIM * sizeof(float))
                          != static_cast<ssize_t>(shard::DIM * sizeof(float))) {
            std::fprintf(stderr, "读 query 失败: %s\n", queryFile.c_str());
            return 1;
        }
        ::close(fd);
    } else {
        // 默认取第 5 条向量（库里 id=5 是「计算机科学」）当 query
        std::string vf = dataDir + "/vectors.bin";
        int fd = ::open(vf.c_str(), O_RDONLY);
        if (fd < 0) {
            std::fprintf(stderr, "打不开 %s\n", vf.c_str());
            return 1;
        }
        off_t off = 4096 + 4 * static_cast<off_t>(shard::DIM) * 4;
        if (::pread(fd, query.data(), shard::DIM * sizeof(float), off)
            != static_cast<ssize_t>(shard::DIM * sizeof(float))) {
            std::fprintf(stderr, "读 query 向量失败\n");
            return 1;
        }
        ::close(fd);
        std::printf("query    : 取全库第 5 条向量（原库 id=5）\n\n");
    }

    // ---- 模式 A 预热 ----
    std::printf("加载常驻模式（把 4 片共约 389 MB 码读进内存）...\n");
    const double tRes = nowMs();
    if (!idx.loadResidentAll()) {
        std::fprintf(stderr, "常驻加载失败\n");
        return 1;
    }
    std::printf("  完成，用时 %.0f ms\n\n", nowMs() - tRes);

    struct Case { shard::CodeSource src; const char* name; };
    const Case cases[] = {
        { shard::CodeSource::Resident, "A. 常驻内存（零 IO）" },
        { shard::CodeSource::Pread,    "B. 按需 pread（串行随机读）" },
        { shard::CodeSource::Uring,    "C. 按需 io_uring（并行随机读）" },
    };

    for (const auto& c : cases) {
        std::vector<std::pair<float, int> > res;
        shard::Stats st;
        double best = 1e18, sum = 0;
        double sPlan = 0, sRead = 0, sScore = 0;
        size_t bytes = 0, reqs = 0, cand = 0;
        double clearCost = 0;

        for (int r = 0; r < repeats; ++r) {
            if (cold && c.src != shard::CodeSource::Resident) {
                // 每轮都把这 4 个分片的 sq8 页缓存踢掉，强制真读盘。
                // 常驻模式本来就不读盘，清缓存对它没意义。
                double tc = nowMs();
                for (int sh = 0; sh < 4; ++sh) {
                    dropFileCache(dataDir + "/shard_" + std::to_string(sh) + "/sq8.bin");
                }
                clearCost += nowMs() - tc;
            }
            if (!idx.search(query.data(), nprobe, topK, c.src, res, st)) {
                std::fprintf(stderr, "%s 查询失败\n", c.name);
                return 1;
            }
            const double total = st.msPlan + st.msRead + st.msScore;
            sum += total;
            if (total < best) {
                best = total;
            }
            sPlan += st.msPlan;
            sRead += st.msRead;
            sScore += st.msScore;
            bytes = st.bytesRead;
            reqs = st.readReqs;
            cand = st.candidates;
        }

        std::printf("%s\n", c.name);
        std::printf("  候选数      : %zu（4 片合计）\n", cand);
        std::printf("  分阶段(mean): 规划 %.2f ms | 读码 %.2f ms | 打分 %.2f ms\n",
                    sPlan / repeats, sRead / repeats, sScore / repeats);
        std::printf("  单次(mean)  : %.2f ms\n", sum / repeats);
        std::printf("  单次(best)  : %.2f ms\n", best);
        if (cold && clearCost > 0) {
            std::printf("  清缓存耗时  : %.1f ms（不计入上面的查询耗时）\n", clearCost / repeats);
        }
        std::printf("  读请求数    : %zu（%zu 字节 = %.1f MB）\n",
                    reqs, bytes, bytes / 1024.0 / 1024.0);
        if (!res.empty()) {
            std::printf("  top1        : score %.4f  globalId %d\n", res[0].first, res[0].second);
        }
        std::printf("\n");
    }

    return 0;
}
