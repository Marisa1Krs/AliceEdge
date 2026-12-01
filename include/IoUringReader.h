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
    bool init(const std::string& path, unsigned queueDepth = 512)
    {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            std::fprintf(stderr, "[IoUring] 打开文件失败: %s\n", path.c_str());
            return false;
        }

        struct io_uring_params p;
        std::memset(&p, 0, sizeof(p));
        ringFd_ = static_cast<int>(::syscall(__NR_io_uring_setup, queueDepth, &p));
        if (ringFd_ < 0) {
            std::fprintf(stderr, "[IoUring] io_uring_setup 失败: %s\n", std::strerror(errno));
            return false;
        }

        // ---- SQ 环 ----
        const size_t sqRingSz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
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

private:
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
        unsigned tail = *sqTail_;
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
            ::munmap(sqes_, (*sqEntries_) * sizeof(struct io_uring_sqe));
            sqes_ = nullptr;
        }
        if (cqRing_ && cqRing_ != MAP_FAILED) {
            ::munmap(cqRing_, (*cqEntries_) * sizeof(struct io_uring_cqe)
                              + 64 * 1024);
            cqRing_ = nullptr;
        }
        if (sqRing_ && sqRing_ != MAP_FAILED) {
            ::munmap(sqRing_, 64 * 1024);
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
    unsigned depth_ = 0;

    unsigned char* sqRing_ = nullptr;
    unsigned char* cqRing_ = nullptr;
    struct io_uring_sqe* sqes_ = nullptr;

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
