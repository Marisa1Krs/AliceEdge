/**
 * @file V2Content.h
 * @brief 阶段 2：把「回表取正文」从 SQLite 换成扁平文件 + io_uring
 *
 * 【SQLite 回表慢在哪】
 *   给定 200 个 id，SQLite 要做：从 B+ 树根往下找页 → 读音量 → 解出行格式 →
 *   逐字段拷贝。实测 200 行约 2.97 ms。更关键的是**它没有异步 API**，
 *   调用的 worker 线程只能阻塞等待，这段时间什么都干不了。
 *
 * 【换成什么】
 *   两个扁平文件，各自按需要选「内存」还是「磁盘」：
 *
 *   meta   : title + url，530k 条共 50 MB —— 全量读进内存，查表 O(1)，不走磁盘。
 *            能进内存的数据不该走 io_uring。
 *
 *   content: 正文，530k 条共 1 GB —— 装不下内存，按需读。
 *            这里用 io_uring 一次提交 200 个变长读请求，worker 不必逐条阻塞。
 *
 * 【长度怎么来的（关键技巧）】
 *   content.idx 里存的是每条记录的起始偏移。那么第 i 条的长度可以直接算：
 *       len_i = offset_{i+1} - offset_i - 4        （最后一条用文件大小兜底）
 *   所以不需要先读 4 字节长度头再读正文（那样要两轮往返），
 *   一次 io_uring 请求就能读到「4B 长度 + 正文」的完整记录。
 *
 * 文件格式（小端，4096 字节头）：
 *   content.bin : [magic "AECTNT\0\0"][ver][dim][count]...[第 i 条: uint32 len + 正文]
 *   content.idx : [magic "AECIDX\0\0"][ver][dim][count]...[第 i 条: uint64 offset]
 *   meta.bin    : [magic "AEMETA\0\0"][ver][dim][count]...[第 i 条: uint32 tLen + title + uint32 uLen + url]
 *   meta.idx    : [magic "AEMIDX\0\0"][ver][dim][count]...[第 i 条: uint64 offset]
 */
#ifndef V2_CONTENT_H
#define V2_CONTENT_H

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

#include "IoUringReader.h"

namespace v2 {

/**
 * @brief 把字符串里的非法 UTF-8 字节替换成 '?'
 *
 * 【为什么需要】
 *   JSON 序列化（nlohmann::json）遇到非法 UTF-8 会直接抛异常，
 *   而异常没被捕获时整个进程 terminate。实测一次坏的正文就能让服务崩掉。
 *
 *   正常路径下正文本身是合法的（源头是 UTF-8 文本），
 *   但只要读取环节有一处偏差（偏移错、短读、截断），就可能切出半个汉字，
 *   于是最后一层防线必须在这里 —— 宁可显示问号，也不能让进程死。
 *
 *   做法是标准的 UTF-8 状态机：逐字节判断是首字节还是续字节、
 *   期望的续字节个数、以及是否落在合法码点区间。
 */
inline void sanitizeUtf8(std::string& s)
{
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        size_t need = 0;
        unsigned int cp = 0;
        if (c < 0x80) {
            ++i;
            continue;
        } else if ((c & 0xE0) == 0xC0) {
            need = 1;
            cp = c & 0x1F;
        } else if ((c & 0xF0) == 0xE0) {
            need = 2;
            cp = c & 0x0F;
        } else if ((c & 0xF8) == 0xF0) {
            need = 3;
            cp = c & 0x07;
        } else {
            s[i] = '?';
            ++i;
            continue;
        }
        bool ok = (i + need < n);
        if (ok) {
            for (size_t k = 1; k <= need; ++k) {
                const unsigned char cc = static_cast<unsigned char>(s[i + k]);
                if ((cc & 0xC0) != 0x80) {
                    ok = false;
                    break;
                }
                cp = (cp << 6) | (cc & 0x3F);
            }
        }
        // 过短编码 / 代理区 / 超出 U+10FFFF 都算非法
        if (ok) {
            if ((need == 1 && cp < 0x80) || (need == 2 && cp < 0x800)
                || (need == 3 && cp < 0x10000)
                || (cp >= 0xD800 && cp <= 0xDFFF) || cp > 0x10FFFF) {
                ok = false;
            }
        }
        if (ok) {
            i += need + 1;
        } else {
            s[i] = '?';
            ++i;
        }
    }
}

constexpr size_t CONTENT_HEADER = 4096;

inline bool readMagicOk(const unsigned char* hdr, const char* magic, size_t len)
{
    return std::memcmp(hdr, magic, len) == 0;
}

// ============================================================
// 在 io_uring 上做「变长批量读」
//
// IoUringReader::readBatch 只支持每条等长；正文是变长的，所以单独加一个。
// ============================================================
inline bool readBatchVariable(IoUringReader& ring,
                              const std::vector<off_t>& fileOffsets,
                              const std::vector<uint32_t>& lengths,
                              const std::vector<size_t>& bufOffsets,
                              std::vector<char>& buffer)
{
    const size_t n = fileOffsets.size();
    if (n == 0) {
        return true;
    }
    if (lengths.size() != n || bufOffsets.size() != n) {
        return false;
    }
    return ring.readBatchInto(fileOffsets, lengths, bufOffsets, buffer);
}

// ============================================================
// ContentFile：正文，io_uring 按需读
// ============================================================
class ContentFile {
public:
    ~ContentFile()
    {
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }

    bool open(const std::string& binPath, const std::string& idxPath)
    {
        fd_ = ::open(binPath.c_str(), O_RDONLY);
        if (fd_ < 0) {
            std::fprintf(stderr, "[ContentFile] 打不开 %s\n", binPath.c_str());
            return false;
        }
        struct stat st;
        if (::fstat(fd_, &st) != 0) {
            return false;
        }
        fileSize_ = static_cast<uint64_t>(st.st_size);

        unsigned char hdr[CONTENT_HEADER];
        if (::pread(fd_, hdr, sizeof(hdr), 0) != static_cast<ssize_t>(sizeof(hdr))) {
            return false;
        }
        if (!readMagicOk(hdr, "AECTNT", 6)) {
            std::fprintf(stderr, "[ContentFile] magic 不匹配\n");
            return false;
        }
        int32_t count = 0;
        std::memcpy(&count, hdr + 16, 4);
        if (count <= 0) {
            return false;
        }
        n_ = static_cast<size_t>(count);

        // ---- 读索引（4 MB，常驻内存）----
        int ifd = ::open(idxPath.c_str(), O_RDONLY);
        if (ifd < 0) {
            std::fprintf(stderr, "[ContentFile] 打不开 %s\n", idxPath.c_str());
            return false;
        }
        unsigned char ihdr[CONTENT_HEADER];
        if (::pread(ifd, ihdr, sizeof(ihdr), 0) != static_cast<ssize_t>(sizeof(ihdr))
            || !readMagicOk(ihdr, "AECIDX", 6)) {
            ::close(ifd);
            return false;
        }
        offsets_.resize(n_);
        const size_t idxBytes = n_ * sizeof(uint64_t);
        ssize_t got = ::pread(ifd, offsets_.data(), idxBytes, CONTENT_HEADER);
        ::close(ifd);
        if (got != static_cast<ssize_t>(idxBytes)) {
            std::fprintf(stderr, "[ContentFile] 索引读取不完整\n");
            return false;
        }
        return true;
    }

    bool isOpen() const { return fd_ >= 0 && n_ > 0; }
    size_t size() const { return n_; }
    uint64_t fileSize() const { return fileSize_; }

    /** @brief 第 i 条（0-based）在文件里的偏移与总长（含 4B 长度头） */
    bool locate(size_t i, uint64_t& off, uint32_t& totalLen) const
    {
        if (i >= n_) {
            return false;
        }
        const uint64_t start = offsets_[i];
        const uint64_t next = (i + 1 < n_) ? offsets_[i + 1] : fileSize_;
        if (next <= start + 4) {
            return false;
        }
        off = start;
        totalLen = static_cast<uint32_t>(next - start);
        return true;
    }

    /**
     * @brief 批量读正文（优先 io_uring，不可用时退回 pread）
     * @param ids    1-based 文档 id
     * @param out    输出正文（不含 4 字节长度头）
     * @param ring   io_uring 读器，可为 nullptr（那就走 pread）
     */
    bool readMany(const std::vector<int>& ids,
                  std::vector<std::string>& out,
                  IoUringReader* ring) const
    {
        const size_t n = ids.size();
        out.assign(n, std::string());
        if (!isOpen() || n == 0) {
            return false;
        }

        std::vector<off_t> fileOffsets;
        std::vector<uint32_t> lengths;
        std::vector<size_t> bufOffsets;
        fileOffsets.reserve(n);
        lengths.reserve(n);
        bufOffsets.reserve(n);

        size_t total = 0;
        for (size_t k = 0; k < n; ++k) {
            const int id = ids[k];
            if (id <= 0 || static_cast<size_t>(id) > n_) {
                return false;
            }
            uint64_t off = 0;
            uint32_t totalLen = 0;
            if (!locate(static_cast<size_t>(id) - 1, off, totalLen)) {
                return false;
            }
            fileOffsets.push_back(static_cast<off_t>(off));
            lengths.push_back(totalLen);
            bufOffsets.push_back(total);
            total += totalLen;
        }

        std::vector<char> buf(total);
        bool ok = false;
        if (ring != nullptr && ring->isReady()) {
            ok = ring->readBatchInto(fileOffsets, lengths, bufOffsets, buf);
        }
        if (!ok) {
            // 回退：逐条 pread
            for (size_t k = 0; k < n; ++k) {
                ssize_t got = ::pread(fd_, &buf[bufOffsets[k]], lengths[k], fileOffsets[k]);
                if (got != static_cast<ssize_t>(lengths[k])) {
                    return false;
                }
            }
        }

        // 每条前面 4 字节是正文长度，按它切出真正的正文
        for (size_t k = 0; k < n; ++k) {
            const char* p = &buf[bufOffsets[k]];
            uint32_t len = 0;
            std::memcpy(&len, p, 4);
            if (4u + len > lengths[k]) {
                len = lengths[k] - 4u;   // 防御：文件损坏时截断而不是越界
            }
            out[k].assign(p + 4, len);
            // 防御：读取环节若有偏差会切出半个汉字，JSON 序列化会因此抛异常
            sanitizeUtf8(out[k]);
        }
        return true;
    }

private:
    int fd_ = -1;
    uint64_t fileSize_ = 0;
    size_t n_ = 0;
    std::vector<uint64_t> offsets_;
};

// ============================================================
// MetaStore：title + url，全量装内存
//
// 50 MB，换来 O(1) 查表。这里刻意不用 io_uring ——
// 能进内存的数据走磁盘路径纯属多余。
// ============================================================
class MetaStore {
public:
    bool load(const std::string& binPath, const std::string& idxPath)
    {
        FILE* fp = std::fopen(binPath.c_str(), "rb");
        if (!fp) {
            std::fprintf(stderr, "[MetaStore] 打不开 %s\n", binPath.c_str());
            return false;
        }
        unsigned char hdr[CONTENT_HEADER];
        if (std::fread(hdr, 1, sizeof(hdr), fp) != sizeof(hdr)
            || !readMagicOk(hdr, "AEMETA", 6)) {
            std::fclose(fp);
            return false;
        }
        int32_t count = 0;
        std::memcpy(&count, hdr + 16, 4);
        n_ = static_cast<size_t>(count);

        std::fseek(fp, 0, SEEK_END);
        const long total = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        data_.resize(static_cast<size_t>(total));
        if (std::fread(data_.data(), 1, data_.size(), fp) != data_.size()) {
            std::fclose(fp);
            return false;
        }
        std::fclose(fp);

        int ifd = ::open(idxPath.c_str(), O_RDONLY);
        if (ifd < 0) {
            return false;
        }
        unsigned char ihdr[CONTENT_HEADER];
        if (::pread(ifd, ihdr, sizeof(ihdr), 0) != static_cast<ssize_t>(sizeof(ihdr))
            || !readMagicOk(ihdr, "AEMIDX", 6)) {
            ::close(ifd);
            return false;
        }
        offsets_.resize(n_);
        const size_t idxBytes = n_ * sizeof(uint64_t);
        ssize_t got = ::pread(ifd, offsets_.data(), idxBytes, CONTENT_HEADER);
        ::close(ifd);
        return got == static_cast<ssize_t>(idxBytes);
    }

    bool isLoaded() const { return n_ > 0 && !data_.empty(); }
    size_t size() const { return n_; }
    size_t bytes() const { return data_.size(); }

    /** @brief 取第 id 条（1-based）的 title 与 url */
    bool get(int id, std::string& title, std::string& url) const
    {
        if (id <= 0 || static_cast<size_t>(id) > n_) {
            return false;
        }
        const size_t i = static_cast<size_t>(id) - 1;
        const uint64_t start = offsets_[i];
        const uint64_t end = (i + 1 < n_) ? offsets_[i + 1] : data_.size();
        if (end <= start + 8) {
            return false;
        }
        const char* p = data_.data() + start;
        uint32_t tLen = 0;
        std::memcpy(&tLen, p, 4);
        if (start + 4 + tLen + 4 > end) {
            return false;
        }
        title.assign(p + 4, tLen);
        sanitizeUtf8(title);
        uint32_t uLen = 0;
        std::memcpy(&uLen, p + 4 + tLen, 4);
        if (start + 8 + tLen + uLen > end) {
            return false;
        }
        url.assign(p + 8 + tLen, uLen);
        sanitizeUtf8(url);
        return true;
    }

private:
    std::vector<char> data_;
    std::vector<uint64_t> offsets_;
    size_t n_ = 0;
};

} // namespace v2

#endif
