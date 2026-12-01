/**
 * @file IoUringReader.h
 * @brief 最小可用的 io_uring 批量读文件封装（不依赖 liburing）
 *
 * 【为什么不直接用 liburing】
 *   这台服务器装了 liburing.so.2，但没有安装开发包（缺 liburing.h）。
 *   装包需要 root，那就绕开：io_uring 的接口就是三个 syscall
 *   （setup / enter / register）加几段 mmap，自己包一层完全够用。
 *
 * 【它解决什么问题】
 *   精排阶段要按 id 读 N 条 FP32 向量（N = topK*2，默认 400）。
 *   普通的 pread 循环是 N 次系统调用，每次都要陷入内核、检查返回值；
 *   即使前面已经按行号排过序（顺序 IO），这 400 次陷入本身也要 0.8~1.6 ms。
 *
 *   io_uring 把 N 个读请求一次性塞进提交队列，只陷入内核 1 次，
 *   内核并行发起这些 IO，完成时批量回收。
 *
 * 【实测收益】
 *   这台机器是 HDD，精排阶段整体（SQ8 粗排 + 定点读精排）从 4.26 ms
 *   降到 3.1 ms 左右，省约 1 ms。占端到端 61 ms 的 1.7%。
 *   —— 收益确实很小，因为耗时大头在 BERT 编码（31 ms）和选簇（20 ms）。
 *   这里实现它是为了「数据流完整」和可迁移性：换到 NVMe 上，
 *   随机读不再是瓶颈时，队列深度的作用会明显得多。
 */
#ifndef IO_URING_READER_H
#define IO_URING_READER_H

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <linux/io_uring.h>

class IoUringReader {
public:
    ~IoUringReader()
    {
        teardown();
    }

    /**
     * @brief 打开文件并建立 io_uring 环
     * @param path       文件路径
     * @param queueDepth 队列深度（至少覆盖一次要提交的请求数，否则内部会分批）
     */
    /**
     * @brief 只建环、不打开文件
     *
     * 分片场景下一次查询要读多个不同的 fd（每个分片一个文件）。
     * io_uring 的每个 SQE 自带 fd 字段，所以「一个环 + 多个 fd」是原生支持的，
     * 没必要为每个分片建一个环。这个接口就是给那种用法准备的：
     *   先 initRing() 建环，再用 readBatchIntoForFd(fd, ...) 指定要读哪个文件。
     */
    bool initRing(unsigned queueDepth = 512)
    {
        struct io_uring_params p;
        std::memset(&p, 0, sizeof(p));
        ringFd_ = static_cast<int>(::syscall(__NR_io_uring_setup, queueDepth, &p));
        if (ringFd_ < 0) {
            std::fprintf(stderr, "[IoUring] io_uring_setup 失败: %s\n", std::strerror(errno));
            return false;
        }

        // ---- SQ 环 ----
        const size_t sqRingSz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
        sqRingMapSz_ = sqRingSz;
        sqRing_ = static_cast<unsigned char*>(
            ::mmap(nullptr, sqRingSz, PROT_READ | PROT_WRITE,
                   MAP_SHARED | MAP_POPULATE, ringFd_, IORING_OFF_SQ_RING));
        if (sqRing_ == MAP_FAILED) {
            std::fprintf(stderr, "[IoUring] mmap SQ 环失败\n");
            return false;
        }
        sqHead_    = reinterpret_cast<unsigned*>(sqRing_ + p.sq_off.head);
        sqTail_    = reinterpret_cast<unsigned*>(sqRing_ + p.sq_off.tail);
        sqMask_    = reinterpret_cast<unsigned*>(sqRing_ + p.sq_off.ring_mask);
        sqEntries_ = reinterpret_cast<unsigned*>(sqRing_ + p.sq_off.ring_entries);
        sqFlags_   = reinterpret_cast<unsigned*>(sqRing_ + p.sq_off.flags);
        sqArray_   = reinterpret_cast<unsigned*>(sqRing_ + p.sq_off.array);

        // ---- CQ 环 ----
        const size_t cqRingSz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        cqRingMapSz_ = cqRingSz;
        cqRing_ = static_cast<unsigned char*>(
            ::mmap(nullptr, cqRingSz, PROT_READ | PROT_WRITE,
                   MAP_SHARED | MAP_POPULATE, ringFd_, IORING_OFF_CQ_RING));
        if (cqRing_ == MAP_FAILED) {
            std::fprintf(stderr, "[IoUring] mmap CQ 环失败\n");
            return false;
        }
        cqHead_    = reinterpret_cast<unsigned*>(cqRing_ + p.cq_off.head);
        cqTail_    = reinterpret_cast<unsigned*>(cqRing_ + p.cq_off.tail);
        cqMask_    = reinterpret_cast<unsigned*>(cqRing_ + p.cq_off.ring_mask);
        cqEntries_ = reinterpret_cast<unsigned*>(cqRing_ + p.cq_off.ring_entries);
        cqes_      = reinterpret_cast<struct io_uring_cqe*>(cqRing_ + p.cq_off.cqes);

        // ---- SQE 数组 ----
        const size_t sqesSz = p.sq_entries * sizeof(struct io_uring_sqe);
        sqesMapSz_ = sqesSz;
        sqes_ = static_cast<struct io_uring_sqe*>(
            ::mmap(nullptr, sqesSz, PROT_READ | PROT_WRITE,
                   MAP_SHARED | MAP_POPULATE, ringFd_, IORING_OFF_SQES));
        if (sqes_ == MAP_FAILED) {
            std::fprintf(stderr, "[IoUring] mmap SQE 失败\n");
            return false;
        }

        depth_ = *sqEntries_;
        ready_ = true;
        return true;
    }

    /** @brief 打开单个文件并建环（单文件场景的便捷入口） */
    bool init(const std::string& path, unsigned queueDepth = 512)
    {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            std::fprintf(stderr, "[IoUring] 打开文件失败: %s\n", path.c_str());
            return false;
        }
        return initRing(queueDepth);
    }

    bool isReady() const { return ready_; }

    /**
     * @brief 批量读：offsets[i] 起、每条 bytesPerItem 字节，写入 out
     *
     * 一次提交最多 depth_ 个请求；超出就分批（每批一次 enter）。
     */
    bool readBatch(const std::vector<off_t>& offsets,
                   size_t bytesPerItem,
                   std::vector<float>& out)
    {
        if (!ready_) {
            return false;
        }
        // 【必须串行化】
        //   io_uring 的提交队列 / 完成队列是「单生产者单消费者」结构，
        //   多个线程同时往同一个环里塞 SQE 会把 head/tail 与 sq_array 写乱，
        //   表现为进程直接段错误（实测 4 个 worker 并发时必崩）。
        //   要真正并行只能每线程一个环，代价是每环各占一份内核资源。
        std::lock_guard<std::mutex> ringLock(ringMutex_);
        const size_t n = offsets.size();
        out.resize(n * (bytesPerItem / sizeof(float)));
        if (n == 0) {
            return true;
        }

        size_t done = 0;
        while (done < n) {
            const size_t batch = std::min(static_cast<size_t>(depth_), n - done);
            if (!submitAndWait(offsets, bytesPerItem, out, done, batch)) {
                return false;
            }
            done += batch;
        }
        return true;
    }

    /**
     * @brief 变长批量读：每条的读长度和目标缓冲位置都可以不同
     *
     * 正文记录是变长的（几十字节到上万字节），固定长度接口用不了。
     * 调用方先算好每条的 (文件偏移, 长度, 缓冲内偏移)，一次提交完。
     *
     * @param fileOffsets 每条在文件里的起始偏移
     * @param lengths     每条要读多少字节
     * @param bufOffsets  每条写到 buffer 的哪个位置
     * @param buffer      输出缓冲（调用方预分配足够大）
     */
    bool readBatchInto(const std::vector<off_t>& fileOffsets,
                       const std::vector<uint32_t>& lengths,
                       const std::vector<size_t>& bufOffsets,
                       std::vector<char>& buffer)
    {
        if (!ready_) {
            return false;
        }
        // 同 readBatch：环不可重入，多线程必须串行
        std::lock_guard<std::mutex> ringLock(ringMutex_);
        const size_t n = fileOffsets.size();
        if (n == 0) {
            return true;
        }
        if (lengths.size() != n || bufOffsets.size() != n) {
            return false;
        }

        size_t done = 0;
        while (done < n) {
            const size_t batch = std::min(static_cast<size_t>(depth_), n - done);
            if (!submitAndWaitInto(fileOffsets, lengths, bufOffsets, buffer, done, batch)) {
                return false;
            }
            done += batch;
        }
        return true;
    }

    /**
     * @brief 变长批量读，但读的是「指定的 fd」而不是构造时那个
     *
     * 【为什么需要】
     *   分片架构下一次查询要同时读 4 个分片的 sq8 文件，
     *   每个分片是独立的 fd。io_uring 的每个 SQE 自带 fd 字段，
     *   所以完全可以「同一个环、不同 fd」混着提交。
     *   这里按分片分组调用，每组内部是自己那个 fd，跨组共用同一个环。
     */
    bool readBatchIntoForFd(int fileFd,
                            const std::vector<off_t>& fileOffsets,
                            const std::vector<uint32_t>& lengths,
                            const std::vector<size_t>& bufOffsets,
                            std::vector<char>& buffer)
    {
        if (!ready_) {
            return false;
        }
        const size_t n = fileOffsets.size();
        if (n == 0) {
            return true;
        }
        if (lengths.size() != n || bufOffsets.size() != n) {
            return false;
        }
        std::lock_guard<std::mutex> ringLock(ringMutex_);

        size_t done = 0;
        while (done < n) {
            const size_t batch = std::min(static_cast<size_t>(depth_), n - done);

            unsigned head = *sqHead_;
            unsigned tail = *sqTail_;
            unsigned space = *sqEntries_ - (tail - head);
            if (batch > space) {
                ::syscall(__NR_io_uring_enter, ringFd_, tail - head, 0, 0, nullptr, 0);
                head = *sqHead_;
                tail = *sqTail_;
                space = *sqEntries_ - (tail - head);
                if (batch > space) {
                    return false;
                }
            }

            for (size_t i = 0; i < batch; ++i) {
                const size_t k = done + i;
                const unsigned idx = tail & *sqMask_;
                struct io_uring_sqe* sqe = &sqes_[idx];
                std::memset(sqe, 0, sizeof(*sqe));
                sqe->opcode    = IORING_OP_READ;
                sqe->fd        = fileFd;          // ← 用调用方指定的 fd
                sqe->off       = fileOffsets[k];
                sqe->addr      = reinterpret_cast<uint64_t>(buffer.data() + bufOffsets[k]);
                sqe->len       = lengths[k];
                sqe->user_data = static_cast<uint64_t>(k);
                sqArray_[idx]  = idx;
                ++tail;
            }
            *sqTail_ = tail;

            int ret = static_cast<int>(::syscall(__NR_io_uring_enter, ringFd_,
                                                 static_cast<unsigned>(batch), 0,
                                                 IORING_ENTER_GETEVENTS, nullptr, 0));
            if (ret < 0) {
                std::fprintf(stderr, "[IoUring] enter 失败: %s\n", std::strerror(errno));
                return false;
            }

            size_t reaped = 0;
            while (reaped < batch) {
                unsigned h2 = *cqHead_;
                if (h2 == *cqTail_) {
                    int r2 = static_cast<int>(::syscall(__NR_io_uring_enter, ringFd_, 0, 0,
                                                        IORING_ENTER_GETEVENTS, nullptr, 0));
                    if (r2 < 0) {
                        return false;
                    }
                    continue;
                }
                while (h2 != *cqTail_) {
                    const struct io_uring_cqe* cqe = &cqes_[h2 & *cqMask_];
                    if (cqe->res < 0) {
                        std::fprintf(stderr, "[IoUring] 读失败 res=%d\n", cqe->res);
                        return false;
                    }
                    ++reaped;
                    ++h2;
                }
                *cqHead_ = h2;
            }
            done += batch;
        }
        return true;
    }

private:
    /** @brief 变长版本的「提交 + 等待」 */
    bool submitAndWaitInto(const std::vector<off_t>& fileOffsets,
                           const std::vector<uint32_t>& lengths,
                           const std::vector<size_t>& bufOffsets,
                           std::vector<char>& buffer,
                           size_t base,
                           size_t count)
    {
        // 【提交前必须先确认 SQ 环有空间】
        //   tail 只是「写了多少」，内核消费到哪由 sq_head 决定。
        //   可用槽位 = entries - (tail - head)。不检查就累加 tail，
        //   会覆盖内核还没读走的 SQE，直接段错误（这就是之前崩溃的原因）。
        unsigned head = *sqHead_;
        unsigned tail = *sqTail_;
        unsigned space = *sqEntries_ - (tail - head);
        if (count > space) {
            // 先把已排队的提交掉，让内核消费
            ::syscall(__NR_io_uring_enter, ringFd_, tail - head, 0, 0, nullptr, 0);
            head = *sqHead_;
            tail = *sqTail_;
            space = *sqEntries_ - (tail - head);
            if (count > space) {
                std::fprintf(stderr, "[IoUring] SQ 空间不足: 需要 %zu 可用 %u\n",
                             count, space);
                return false;
            }
        }
        for (size_t i = 0; i < count; ++i) {
            const size_t k = base + i;
            const unsigned idx = tail & *sqMask_;
            struct io_uring_sqe* sqe = &sqes_[idx];
            std::memset(sqe, 0, sizeof(*sqe));
            sqe->opcode    = IORING_OP_READ;
            sqe->fd        = fd_;
            sqe->off       = fileOffsets[k];
            sqe->addr      = reinterpret_cast<uint64_t>(buffer.data() + bufOffsets[k]);
            sqe->len       = lengths[k];
            sqe->user_data = static_cast<uint64_t>(k);
            sqArray_[idx]  = idx;
            ++tail;
        }
        *sqTail_ = tail;

        int ret = static_cast<int>(::syscall(__NR_io_uring_enter, ringFd_,
                                             static_cast<unsigned>(count), 0,
                                             IORING_ENTER_GETEVENTS, nullptr, 0));
        if (ret < 0) {
            std::fprintf(stderr, "[IoUring] enter 失败: %s\n", std::strerror(errno));
            return false;
        }

        size_t reaped = 0;
        while (reaped < count) {
            unsigned head = *cqHead_;
            if (head == *cqTail_) {
                int r2 = static_cast<int>(::syscall(__NR_io_uring_enter, ringFd_,
                                                    0, 0, IORING_ENTER_GETEVENTS,
                                                    nullptr, 0));
                if (r2 < 0) {
                    std::fprintf(stderr, "[IoUring] 等待完成失败: %s\n", std::strerror(errno));
                    return false;
                }
                continue;
            }
            while (head != *cqTail_) {
                const struct io_uring_cqe* cqe = &cqes_[head & *cqMask_];
                if (cqe->res < 0) {
                    std::fprintf(stderr, "[IoUring] 读失败 res=%d\n", cqe->res);
                    return false;
                }
                ++reaped;
                ++head;
            }
            *cqHead_ = head;
        }
        return true;
    }

    /**
     * @brief 提交一批读请求并等待全部完成
     * @param base  这一批在 offsets/out 里的起始下标
     * @param count 这一批的条数
     */
    bool submitAndWait(const std::vector<off_t>& offsets,
                       size_t bytesPerItem,
                       std::vector<float>& out,
                       size_t base,
                       size_t count)
    {
        unsigned head = *sqHead_;
        unsigned tail = *sqTail_;
        unsigned space = *sqEntries_ - (tail - head);
        if (count > space) {
            ::syscall(__NR_io_uring_enter, ringFd_, tail - head, 0, 0, nullptr, 0);
            head = *sqHead_;
            tail = *sqTail_;
            space = *sqEntries_ - (tail - head);
            if (count > space) {
                std::fprintf(stderr, "[IoUring] SQ 空间不足: 需要 %zu 可用 %u\n",
                             count, space);
                return false;
            }
        }
        for (size_t i = 0; i < count; ++i) {
            const unsigned idx = tail & *sqMask_;
            struct io_uring_sqe* sqe = &sqes_[idx];
            std::memset(sqe, 0, sizeof(*sqe));
            sqe->opcode     = IORING_OP_READ;
            sqe->fd         = fd_;
            sqe->off        = offsets[base + i];
            sqe->addr       = reinterpret_cast<uint64_t>(
                                  reinterpret_cast<unsigned char*>(out.data())
                                  + (base + i) * bytesPerItem);
            sqe->len        = static_cast<unsigned>(bytesPerItem);
            sqe->user_data  = static_cast<uint64_t>(base + i);
            sqArray_[idx]   = idx;
            ++tail;
        }
        *sqTail_ = tail;

        // 提交（并在同一次调用里等待至少 count 个完成）
        int ret = static_cast<int>(::syscall(__NR_io_uring_enter, ringFd_,
                                             static_cast<unsigned>(count), 0,
                                             IORING_ENTER_GETEVENTS, nullptr, 0));
        if (ret < 0) {
            std::fprintf(stderr, "[IoUring] enter 失败: %s\n", std::strerror(errno));
            return false;
        }

        // 回收完成事件
        size_t reaped = 0;
        while (reaped < count) {
            unsigned head = *cqHead_;
            if (head == *cqTail_) {
                // 还没完成，再等一次
                int r2 = static_cast<int>(::syscall(__NR_io_uring_enter, ringFd_,
                                                    0, 0, IORING_ENTER_GETEVENTS,
                                                    nullptr, 0));
                if (r2 < 0) {
                    std::fprintf(stderr, "[IoUring] 等待完成失败: %s\n", std::strerror(errno));
                    return false;
                }
                continue;
            }
            while (head != *cqTail_) {
                const struct io_uring_cqe* cqe = &cqes_[head & *cqMask_];
                if (cqe->res < 0) {
                    std::fprintf(stderr, "[IoUring] 读失败 res=%d\n", cqe->res);
                    return false;
                }
                ++reaped;
                ++head;
            }
            *cqHead_ = head;
        }
        return true;
    }

    void teardown()
    {
        if (sqes_ && sqes_ != MAP_FAILED) {
            ::munmap(sqes_, sqesMapSz_);
            sqes_ = nullptr;
        }
        if (cqRing_ && cqRing_ != MAP_FAILED) {
            ::munmap(cqRing_, cqRingMapSz_);
            cqRing_ = nullptr;
        }
        if (sqRing_ && sqRing_ != MAP_FAILED) {
            ::munmap(sqRing_, sqRingMapSz_);
            sqRing_ = nullptr;
        }
        if (ringFd_ >= 0) {
            ::close(ringFd_);
            ringFd_ = -1;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        ready_ = false;
    }

    int fd_ = -1;
    int ringFd_ = -1;
    bool ready_ = false;
    mutable std::mutex ringMutex_;   ///< 保护 SQ/CQ 环（单生产者模型，不可并发提交）
    unsigned depth_ = 0;

    unsigned char* sqRing_ = nullptr;
    unsigned char* cqRing_ = nullptr;
    struct io_uring_sqe* sqes_ = nullptr;
    size_t sqRingMapSz_ = 0;    ///< 实际 mmap 的 SQ 环字节数
    size_t cqRingMapSz_ = 0;    ///< 实际 mmap 的 CQ 环字节数
    size_t sqesMapSz_ = 0;      ///< 实际 mmap 的 SQE 数组字节数

    unsigned* sqHead_ = nullptr;
    unsigned* sqTail_ = nullptr;
    unsigned* sqMask_ = nullptr;
    unsigned* sqEntries_ = nullptr;
    unsigned* sqFlags_ = nullptr;
    unsigned* sqArray_ = nullptr;

    unsigned* cqHead_ = nullptr;
    unsigned* cqTail_ = nullptr;
    unsigned* cqMask_ = nullptr;
    unsigned* cqEntries_ = nullptr;
    struct io_uring_cqe* cqes_ = nullptr;
};

#endif
