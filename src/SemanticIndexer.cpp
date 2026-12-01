/**
 * @file SemanticIndexer.cpp
 * @brief 语义搜索引擎的实现
 *
 * 主要功能：
 * 1. 建库：读 XML 文章 → 转成向量 → 存 SQLite → 训练 IVF 分堆
 * 2. 搜索：查询词转向量 → IVF 找最近的堆 → 堆里文章算分排序
 * 3. 推荐：jieba 字形匹配(50%) + BGE 语义匹配(50%) → 综合排序
 */

#include "SemanticIndexer.h"

#include <set>
#include <tuple>
#include <unordered_map>
#include <cmath>

// ============================================================
// LfuCache 实现 — 低频淘汰缓存
// ============================================================

std::optional<json> LfuCache::get(const std::string& key) {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = entries_.find(key);
    if (it == entries_.end()) {
        return std::nullopt;  // 没命中
    }
    it->second.second++;       // 命中，访问频率 +1
    return it->second.first;   // 返回缓存的结果
}

void LfuCache::put(const std::string& key, json value) {
    std::lock_guard<std::mutex> lock(mtx_);

    // 如果 key 已存在，直接覆盖 + 频率 +1
    auto it = entries_.find(key);
    if (it != entries_.end()) {
        it->second.first = std::move(value);
        it->second.second++;
        return;
    }

    // 缓存满了，淘汰一个
    if (entries_.size() >= capacity_) {
        evictOne();
    }

    // 插入新条目（频率初始为 1）
    entries_[key] = {std::move(value), 1};
    order_.push_back(key);
}

void LfuCache::clear() {
    std::lock_guard<std::mutex> lock(mtx_);
    entries_.clear();
    order_.clear();
}

size_t LfuCache::size() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return entries_.size();
}

void LfuCache::evictOne() {
    if (entries_.empty()) return;

    // 策略：扫描所有条目，找频率最低的
    // 如果频率一样，淘汰最早插入的（order_ 靠前的）
    size_t minFreq = SIZE_MAX;
    std::string evictKey;
    size_t minOrder = SIZE_MAX;

    size_t idx = 0;
    for (const auto& key : order_) {
        auto it = entries_.find(key);
        if (it == entries_.end()) continue;  // 不应该发生，但安全起见跳过

        if (it->second.second < minFreq ||
            (it->second.second == minFreq && idx < minOrder)) {
            minFreq = it->second.second;
            evictKey = it->first;
            minOrder = idx;
        }
        idx++;
    }

    if (!evictKey.empty()) {
        entries_.erase(evictKey);
        // 从 order_ 里也移除
        for (auto oit = order_.begin(); oit != order_.end(); ++oit) {
            if (*oit == evictKey) {
                order_.erase(oit);
                break;
            }
        }
    }
}

// ============================================================
// 构造函数 —— 初始化引擎 + 打开 SQLite 数据库 + 加载 IVF
// ============================================================

SemanticIndexer::SemanticIndexer(const string& model_path, const string& vocab_path, Configer& conf)
    : engine_(model_path, vocab_path)
    , _conf(conf)
    , db_(nullptr)
    , dictProducer_(_conf.getConfigMap()["jiebaDictPath"])
    , ivfIndex_(engine_.dim())  // IVF 也用 BERT 的维度（768 维）
{
    // 读数据库路径，如果没有就默认放当前目录
    _dbPath = _conf.getConfigMap()["sqliteDbPath"];
    if (_dbPath.empty()) {
        _dbPath = "semantic_index.db";
    }

    // 读 IVF 索引文件路径
    ivfIndexPath_ = _conf.getConfigMap()["ivfIndexPath"];
    if (ivfIndexPath_.empty()) {
        ivfIndexPath_ = "data/ivf_index.bin";
    }

    // ---- 打开（或创建）SQLite 数据库 ----
    // 主连接：用于建表、写入、IVF 训练等写操作
    int rc = sqlite3_open_v2(
        _dbPath.c_str(),
        &db_,
        SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE,  // 读写，没有就创建
        nullptr
    );
    if (rc != SQLITE_OK) {
        LOG_ERROR("SemanticIndexer: 打开数据库失败: %s, rc=%d",
                  sqlite3_errmsg(db_), rc);
        return;
    }
    LOG_INFO("SemanticIndexer: 打开数据库 %s", _dbPath.c_str());

    // 如果数据库正忙，最多等 5 秒
    sqlite3_busy_timeout(db_, 5000);

    // ---- 启用 WAL 模式（Write-Ahead Logging） ----
    // WAL 模式允许：多个线程同时读（不互斥），写入不阻塞读取
    // 没有 WAL 的话，一个线程在读时其他线程只能干等
    {
        char* errMsg = nullptr;
        rc = sqlite3_exec(db_, "PRAGMA journal_mode=WAL;", nullptr, nullptr, &errMsg);
        if (rc != SQLITE_OK) {
            LOG_WARN("SemanticIndexer: 启用 WAL 模式失败: %s", errMsg ? errMsg : "unknown");
            sqlite3_free(errMsg);
        } else {
            LOG_INFO("SemanticIndexer: 已启用 WAL 模式，支持多线程并发读取");
        }
    }

    // ---- 建表：存文章和向量 ----
    const char* createTableSQL =
        "CREATE TABLE IF NOT EXISTS docs ("
        "  id              INTEGER PRIMARY KEY AUTOINCREMENT,"
        "  title           TEXT    NOT NULL DEFAULT '',"
        "  url             TEXT    NOT NULL DEFAULT '',"
        "  content         TEXT    NOT NULL DEFAULT '',"
        "  embedding       BLOB   NULL,"
        "  title_embedding BLOB   NULL,"
        "  cluster_id      INTEGER DEFAULT -1"
        ");";
    char* errMsg = nullptr;
    rc = sqlite3_exec(db_, createTableSQL, nullptr, nullptr, &errMsg);
    if (rc != SQLITE_OK) {
        LOG_ERROR("SemanticIndexer: 创建表失败: %s", errMsg);
        sqlite3_free(errMsg);
    } else {
        LOG_INFO("SemanticIndexer: 表结构就绪，embedding_dim=%zu, maxSeqLen=%zu",
                 engine_.dim(), engine_.maxSeqLen());
    }

    // ---- 兼容旧数据库：如果之前没有 title_embedding 列，加上 ----
    const char* alterTitleSQL = "ALTER TABLE docs ADD COLUMN title_embedding BLOB NULL;";
    rc = sqlite3_exec(db_, alterTitleSQL, nullptr, nullptr, nullptr);
    if (rc == SQLITE_OK) {
        LOG_INFO("SemanticIndexer: 已为旧数据库添加 title_embedding 列");
    } else {
        if (rc != SQLITE_ERROR) {
            LOG_WARN("SemanticIndexer: ALTER TABLE title_embedding: rc=%d", rc);
        }
    }

    // ---- 兼容旧数据库：如果之前没有 cluster_id 列，加上 ----
    const char* alterClusterSQL = "ALTER TABLE docs ADD COLUMN cluster_id INTEGER DEFAULT -1;";
    rc = sqlite3_exec(db_, alterClusterSQL, nullptr, nullptr, nullptr);
    if (rc == SQLITE_OK) {
        LOG_INFO("SemanticIndexer: 已为旧数据库添加 cluster_id 列");
    } else {
        if (rc != SQLITE_ERROR) {
            LOG_WARN("SemanticIndexer: ALTER TABLE cluster_id: rc=%d", rc);
        }
    }

    // ---- 分片检索层（可选，默认关闭）----
    //   useShards=1 时才初始化。当前 53 万条用常驻内存更快，
    //   这个开关是为「库涨到千万级、码装不进内存」预留的。
    {
        auto cfg = _conf.getConfigMap();
        auto getc = [&cfg](const char* k) -> std::string {
            auto it = cfg.find(k);
            return (it == cfg.end()) ? std::string() : it->second;
        };
        if (getc("useShards") == "1") {
            int nShard = 4;
            std::string sc = getc("shardCount");
            if (!sc.empty()) {
                nShard = std::atoi(sc.c_str());
            }
            std::string np = getc("shardNprobe");
            if (!np.empty()) {
                shardNprobe_ = std::atoi(np.c_str());
            }
            std::string srcStr = getc("shardCodeSource");
            if (srcStr == "resident") {
                shardSrc_ = shard::CodeSource::Resident;
            } else if (srcStr == "pread") {
                shardSrc_ = shard::CodeSource::Pread;
            } else {
                shardSrc_ = shard::CodeSource::Uring;
            }

            const auto t0 = std::chrono::steady_clock::now();
            if (shardedIndex_.open(getc("shardDataDir").empty() ? "data" : getc("shardDataDir"), nShard)) {
                if (shardSrc_ == shard::CodeSource::Resident) {
                    shardedIndex_.loadResidentAll();
                }
                shardEnabled_ = true;
                double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                LOG_INFO("SemanticIndexer: 分片检索已启用 —— %zu 片 / %zu 条 / 每片 %d 簇 / 取码方式 %s，加载 %.0f ms",
                         shardedIndex_.shardCount(), shardedIndex_.total(), shardNprobe_,
                         srcStr.empty() ? "uring" : srcStr.c_str(), ms);
            } else {
                LOG_WARN("SemanticIndexer: 分片打开失败，回退单库路径");
            }
        } else {
            LOG_INFO("SemanticIndexer: 分片检索未启用（useShards=0，单库路径）");
        }
    }

    // ---- IVF 的 nprobe 允许用配置覆盖（召回率与延迟的平衡点，编译期默认值只是兜底）----
    {
        auto it = _conf.getConfigMap().find("ivfNprobe");
        if (it != _conf.getConfigMap().end() && !it->second.empty()) {
            try {
                int v = std::stoi(it->second);
                if (v > 0) {
                    ivfNprobe_ = v;
                }
            } catch (...) {
                LOG_WARN("SemanticIndexer: ivfNprobe 配置值非法（%s），沿用默认 %d",
                         it->second.c_str(), ivfNprobe_);
            }
        }
    }

    // ---- 看看有没有之前训练好的 IVF 文件，有就直接加载 ----
    std::ifstream ivfFile(ivfIndexPath_, std::ios::binary);
    if (ivfFile.good()) {
        ivfFile.close();
        ivfIndex_.load(ivfIndexPath_);
        if (ivfIndex_.size() > 0) {
            ivfTrained_ = true;  // 标记 IVF 已可用
            LOG_INFO("SemanticIndexer: 已加载现有 IVF 索引 (K=%d, ntotal=%d, dim=%d)",
                     ivfIndex_.getK(), ivfIndex_.size(), ivfIndex_.getDim());
        } else {
            LOG_WARN("SemanticIndexer: IVF 索引文件存在但为空: %s", ivfIndexPath_.c_str());
        }

        // ---- v2 检索层：SQ8 码 + 定长向量文件 ----
        // 两个都加载成功才启用 v2 路径；任一缺失就回退旧路径，不影响服务可用性
        {
            const std::string sq8Path = _conf.getConfigMap()["sq8Path"];
            const std::string vecPath = _conf.getConfigMap()["vectorsPath"];
            bool okSq8 = false;
            bool okVec = false;

            if (!sq8Path.empty()) {
                const auto t0 = std::chrono::steady_clock::now();
                okSq8 = sq8Index_.load(sq8Path);
                if (okSq8) {
                    double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    LOG_INFO("SemanticIndexer: 已加载 SQ8 码 (dim=%d, n=%zu, %.0f MB)，耗时 %.0f ms",
                             sq8Index_.dim(), sq8Index_.size(),
                             sq8Index_.size() * (size_t)sq8Index_.dim() / 1024.0 / 1024.0, ms);
                } else {
                    LOG_WARN("SemanticIndexer: SQ8 码加载失败（%s），回退旧路径", sq8Path.c_str());
                }
            }
            if (!vecPath.empty()) {
                okVec = vectorFile_.open(vecPath);
                if (okVec) {
                    LOG_INFO("SemanticIndexer: 已打开定长向量文件 (dim=%d, n=%zu)，按偏移直接读",
                             vectorFile_.dim(), vectorFile_.size());
                } else {
                    LOG_WARN("SemanticIndexer: 定长向量文件打开失败（%s）", vecPath.c_str());
                }

                // io_uring 是可选路径，由配置 useIoUring 控制。
                // 默认关闭：实测在这台 HDD 上，规格化的 io_uring 批量读
                // 比 pread 顺序读慢 48%（4.26 -> 6.29 ms），因为 pread 有内核预读。
                if (okVec) {
                    std::string flag = "0";
                    auto itFlag = _conf.getConfigMap().find("useIoUring");
                    if (itFlag != _conf.getConfigMap().end()) {
                        flag = itFlag->second;
                    }
                    if (flag == "1" || flag == "true") {
                        if (uringReader_.init(vecPath, 512)) {
                            LOG_INFO("SemanticIndexer: io_uring 已启用（队列深度 512），精排走批量提交");
                        } else {
                            LOG_WARN("SemanticIndexer: io_uring 初始化失败，精排回退普通 pread");
                        }
                    } else {
                        LOG_INFO("SemanticIndexer: io_uring 未启用（配置 useIoUring=0），精排走 pread 顺序读");
                    }

                    // 精排是否读 vectors.bin
                    std::string vf = "0";
                    auto itVf = _conf.getConfigMap().find("useVectorFile");
                    if (itVf != _conf.getConfigMap().end()) {
                        vf = itVf->second;
                    }
                    useVectorFile_ = (vf == "1" || vf == "true");

                    // ---- 阶段 2：正文 + 元数据扁平文件 ----
                    // meta 只有 50 MB，直接全量装内存；content 1 GB 装不下，按需读。
                    {
                        auto cfg = _conf.getConfigMap();
                        auto getc = [&cfg](const char* k) -> std::string {
                            auto it = cfg.find(k);
                            return (it == cfg.end()) ? std::string() : it->second;
                        };
                        std::string cBin = getc("contentBinPath");
                        std::string cIdx = getc("contentIdxPath");
                        std::string mBin = getc("metaBinPath");
                        std::string mIdx = getc("metaIdxPath");

                        bool okC = false;
                        bool okM = false;
                        if (!cBin.empty() && !cIdx.empty()) {
                            const auto t0 = std::chrono::steady_clock::now();
                            okC = contentFile_.open(cBin, cIdx);
                            if (okC) {
                                double ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t0).count();
                                LOG_INFO("SemanticIndexer: 已打开正文文件（%zu 条，%.1f GB），io_uring 按需读，加载 %.0f ms",
                                         contentFile_.size(),
                                         contentFile_.fileSize() / 1024.0 / 1024.0 / 1024.0, ms);
                            } else {
                                LOG_WARN("SemanticIndexer: 正文文件打开失败，回表继续用 SQLite");
                            }
                        }
                        if (!mBin.empty() && !mIdx.empty()) {
                            const auto t0 = std::chrono::steady_clock::now();
                            okM = metaStore_.load(mBin, mIdx);
                            if (okM) {
                                double ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t0).count();
                                LOG_INFO("SemanticIndexer: 已加载 title/url 到内存（%zu 条，%.0f MB），耗时 %.0f ms",
                                         metaStore_.size(),
                                         metaStore_.bytes() / 1024.0 / 1024.0, ms);
                            } else {
                                LOG_WARN("SemanticIndexer: meta 加载失败，回表继续用 SQLite");
                            }
                        }
                        v2ContentReady_ = okC && okM;
                        LOG_INFO("SemanticIndexer: 回表方式 = %s",
                                 v2ContentReady_ ? "扁平文件（io_uring 读正文 + 内存查 title/url）"
                                                 : "SQLite（v2 内容层未就绪）");
                    }
                    LOG_INFO("SemanticIndexer: 精排方式 = %s",
                             useVectorFile_ ? "读 vectors.bin 做 FP32 重算"
                                            : "直接用 SQ8 近似分（省 1.6 GB 页缓存）");
                }
            }
            v2Ready_ = okSq8 && okVec && ivfTrained_;
            LOG_INFO("SemanticIndexer: v2 检索层 %s",
                     v2Ready_ ? "已启用（SQ8 粗排 + 定点精排）" : "未启用（走旧路径）");
        }
    } else {
        LOG_INFO("SemanticIndexer: 未找到现有 IVF 索引，先用全表扫描模式（等 buildIndex 后会自动训练）");
    }

    // 看看数据库里有没有数据
    checkDbStats();

    LOG_INFO("SemanticIndexer: DictProducer 词典加载完成, 共 %zu 个词条",
             dictProducer_.size());
}

// ============================================================
// 析构函数
// ============================================================

SemanticIndexer::~SemanticIndexer() {
    if (db_) {
        sqlite3_close(db_);
        db_ = nullptr;
        LOG_INFO("SemanticIndexer: 数据库已关闭");
    }
}

// ============================================================
// 单例模式
// ============================================================

void SemanticIndexer::init(const string& model_path, const string& vocab_path, Configer& conf) {
    if (_ptr == nullptr) {
        _ptr = new SemanticIndexer(model_path, vocab_path, conf);
    }
}

SemanticIndexer* SemanticIndexer::getPtr() {
    return _ptr;
}

// ============================================================
// 建库：读 XML 文章 → BERT 转向量 → 存 SQLite → 训练 IVF 分堆
// ============================================================

void SemanticIndexer::buildIndex() {
    string xmlDir = _conf.getConfigMap()["xmlPath"];
    LOG_INFO("SemanticIndexer 开始构建索引，xmlDir=%s", xmlDir.c_str());

    // ---- 1. 扫描 xmlPath 目录下有哪些 XML 文件 ----
    std::vector<std::string> files;
    DIR* fileDir = opendir(xmlDir.c_str());
    if (!fileDir) {
        LOG_ERROR("SemanticIndexer: 无法打开目录 %s", xmlDir.c_str());
        return;
    }
    struct dirent* enterDir;
    while ((enterDir = readdir(fileDir)) != nullptr) {
        if (strcmp(enterDir->d_name, ".") == 0 || strcmp(enterDir->d_name, "..") == 0)
            continue;
        if (enterDir->d_type == DT_REG) {
            files.push_back(xmlDir + "/" + string(enterDir->d_name));
        }
    }
    closedir(fileDir);
    LOG_INFO("SemanticIndexer: 找到 %zu 个 XML 文件", files.size());

    // ---- 2. 开始事务 ----
    sqlite3_exec(db_, "BEGIN TRANSACTION;", nullptr, nullptr, nullptr);

    // ---- 3. 预编译 INSERT 语句 ----
    // embedding 列存储 768 个 float32（3072 字节）的 BLOB
    // title_embedding 也存储 768 个 float32，用于 suggest 的 ANN 匹配
    const char* insertSQL =
        "INSERT INTO docs (title, url, content, embedding, title_embedding) "
        "VALUES (?, ?, ?, ?, ?);";
    sqlite3_stmt* insertStmt = nullptr;
    if (sqlite3_prepare_v2(db_, insertSQL, -1, &insertStmt, nullptr) != SQLITE_OK) {
        LOG_ERROR("SemanticIndexer: 预编译 INSERT 失败: %s", sqlite3_errmsg(db_));
        sqlite3_exec(db_, "ROLLBACK;", nullptr, nullptr, nullptr);
        return;
    }

    // ---- 4. 解析每个 XML 文件 ----
    int totalDocs = 0;
    for (const auto& filePath : files) {
        tinyxml2::XMLDocument doc;
        tinyxml2::XMLError eResult = doc.LoadFile(filePath.c_str());
        if (eResult != tinyxml2::XML_SUCCESS) {
            LOG_ERROR("SemanticIndexer: 加载 XML 失败: %s", filePath.c_str());
            continue;
        }

        tinyxml2::XMLElement* root = doc.FirstChildElement("rss");
        if (!root) continue;
        tinyxml2::XMLElement* channel = root->FirstChildElement("channel");
        if (!channel) continue;

        // 安全的 GetText 包装
        auto getSafeText = [](tinyxml2::XMLElement* elem) -> string {
            if (!elem) return "";
            const char* text = elem->GetText();
            return text ? string(text) : "";
        };

        for (auto* item = channel->FirstChildElement("item");
             item != nullptr; item = item->NextSiblingElement("item"))
        {
            string title   = getSafeText(item->FirstChildElement("title"));
            string url     = getSafeText(item->FirstChildElement("link"));
            string content = getSafeText(item->FirstChildElement("description"));

            // 如果 description 为空，尝试 content 字段
            if (content.empty()) {
                content = getSafeText(item->FirstChildElement("content"));
            }

            if (content.empty()) continue;

            // 清洗 HTML
            string cleanText = stripHtml(content);

            // ---- 5. 编码为句向量 ----
            std::vector<float> emb = engine_.encode(cleanText);
            // 额外编码标题，用于 suggest 的 ANN 语义匹配
            std::vector<float> titleEmb;
            if (!title.empty()) {
                titleEmb = engine_.encode(title);
            }

            // ---- 6. 写入 SQLite ----
            sqlite3_bind_text(insertStmt, 1, title.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(insertStmt, 2, url.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_text(insertStmt, 3, cleanText.c_str(), -1, SQLITE_TRANSIENT);
            // embedding 作为 BLOB：768 float32 = 3072 bytes
            sqlite3_bind_blob(insertStmt, 4, emb.data(),
                              static_cast<int>(emb.size() * sizeof(float)),
                              SQLITE_TRANSIENT);
            // title_embedding 作为 BLOB（用于 suggest）
            if (!titleEmb.empty()) {
                sqlite3_bind_blob(insertStmt, 5, titleEmb.data(),
                                  static_cast<int>(titleEmb.size() * sizeof(float)),
                                  SQLITE_TRANSIENT);
            } else {
                sqlite3_bind_null(insertStmt, 5);
            }

            // 执行 INSERT，遇到 SQLITE_BUSY 时重试（最多 10 次）
            int rc;
            int retries = 0;
            do {
                rc = sqlite3_step(insertStmt);
                if (rc == SQLITE_BUSY) {
                    // sqlite3_busy_timeout 已设置，但保险起见增加重试计数
                    retries++;
                    if (retries >= 10) {
                        LOG_ERROR("SemanticIndexer: INSERT 连续忙等待 %d 次后放弃: %s",
                                  retries, sqlite3_errmsg(db_));
                        break;
                    }
                    // 等待 100ms 后重试
                    struct timespec ts = {0, 100 * 1000 * 1000};
                    nanosleep(&ts, nullptr);
                }
            } while (rc == SQLITE_BUSY);
            if (rc != SQLITE_DONE && rc != SQLITE_BUSY) {
                LOG_ERROR("SemanticIndexer: INSERT 失败: %s (rc=%d)", sqlite3_errmsg(db_), rc);
            }
            sqlite3_reset(insertStmt);

            totalDocs++;
            if (totalDocs % 100 == 0) {
                LOG_INFO("SemanticIndexer: 已编码 %d 篇文档...", totalDocs);
            }
        }
    }

    // ---- 7. 全部写完，提交事务 ----
    sqlite3_finalize(insertStmt);
    sqlite3_exec(db_, "COMMIT;", nullptr, nullptr, nullptr);

    LOG_INFO("SemanticIndexer: 索引构建完成，共 %d 篇文档写入 SQLite，每篇维度 %zu",
             totalDocs, engine_.dim());

    checkDbStats();

    // ============================================================
    // 8. 训练 IVF 分堆（K-Means 聚类）
    //    以后搜索时就不用全部文章都看了
    // ============================================================
    if (totalDocs <= 0) {
        LOG_WARN("SemanticIndexer: 没有文档，跳过 IVF 训练");
        return;
    }

    // ---- 8a. 从 SQLite 读出所有文章的向量 ----
    LOG_INFO("SemanticIndexer: 开始训练 IVF 分堆 (K-Means, %d 篇文档)", totalDocs);
    const char* readEmbSQL = "SELECT id, embedding FROM docs ORDER BY id;";
    sqlite3_stmt* embStmt = nullptr;
    if (sqlite3_prepare_v2(db_, readEmbSQL, -1, &embStmt, nullptr) != SQLITE_OK) {
        LOG_ERROR("SemanticIndexer: 读取向量失败: %s", sqlite3_errmsg(db_));
        return;
    }

    size_t dim = engine_.dim();
    std::vector<float> allEmbs(totalDocs * dim);  // 所有向量拼成一个大数组
    std::vector<int> docIds(totalDocs);            // 每篇文章的 ID
    int rowIdx = 0;

    while (sqlite3_step(embStmt) == SQLITE_ROW) {
        docIds[rowIdx] = sqlite3_column_int(embStmt, 0);  // 记下文章 ID
        const void* blob = sqlite3_column_blob(embStmt, 1);
        int nBytes = sqlite3_column_bytes(embStmt, 1);
        int nFloats = nBytes / static_cast<int>(sizeof(float));
        if (blob && nFloats > 0) {
            size_t copySize = std::min(static_cast<size_t>(nFloats), dim);
            std::memcpy(&allEmbs[rowIdx * dim], blob, copySize * sizeof(float));
        }
        ++rowIdx;
    }
    sqlite3_finalize(embStmt);

    if (rowIdx != totalDocs) {
        LOG_WARN("SemanticIndexer: 读到的文档数 %d 和预期 %d 不一样", rowIdx, totalDocs);
        totalDocs = rowIdx;
    }

    // ---- 8b. 决定分几堆（K 值） ----
    // 优化：K = 4 * √N，分更多堆 → 每堆更小 → 搜索时扫描更少文档
    // 例如原来 10000 篇分 100 堆（每堆 ~100 篇），现在分 400 堆（每堆 ~25 篇）
    // 搜索时只看 nprobe=5 个堆 → 从扫 500 篇降到扫 125 篇，快 4 倍
    int K = std::max(20, static_cast<int>(4.0 * std::sqrt(static_cast<double>(totalDocs))));
    K = std::min(K, totalDocs / 2);
    if (K < 2) K = 2;

    LOG_INFO("SemanticIndexer: IVF K=%d (sqrt(%d)=%d), nprobe=%d, dim=%zu",
             K, totalDocs, (int)std::sqrt(totalDocs), ivfNprobe_, dim);

    // ---- 8c. 开始 K-Means 训练（把向量分成 K 堆） ----
    ivfIndex_ = IVFIndex(static_cast<int>(dim));
    auto assignments = ivfIndex_.train(allEmbs.data(), totalDocs, K);

    if (assignments.empty()) {
        LOG_ERROR("SemanticIndexer: IVF 训练失败了，后面只能用全表扫描");
        return;
    }
    LOG_INFO("SemanticIndexer: IVF 训练完成，K=%d, 共 %d 个向量", K, totalDocs);

    // ---- 8d. 在数据库里记下每篇文章属于哪个堆 ----
    const char* updateSQL = "UPDATE docs SET cluster_id = ? WHERE id = ?;";
    sqlite3_stmt* updateStmt = nullptr;
    if (sqlite3_prepare_v2(db_, updateSQL, -1, &updateStmt, nullptr) != SQLITE_OK) {
        LOG_ERROR("SemanticIndexer: 预编译 UPDATE cluster_id 失败: %s", sqlite3_errmsg(db_));
        return;
    }

    sqlite3_exec(db_, "BEGIN TRANSACTION;", nullptr, nullptr, nullptr);
    for (int i = 0; i < totalDocs; ++i) {
        sqlite3_bind_int(updateStmt, 1, assignments[i]);  // 堆编号
        sqlite3_bind_int(updateStmt, 2, docIds[i]);        // 文章 ID
        int rc = sqlite3_step(updateStmt);
        if (rc != SQLITE_DONE) {
            LOG_ERROR("SemanticIndexer: 更新 docId=%d cluster_id=%d 失败: rc=%d",
                      docIds[i], assignments[i], rc);
        }
        sqlite3_reset(updateStmt);
    }
    sqlite3_finalize(updateStmt);
    sqlite3_exec(db_, "COMMIT;", nullptr, nullptr, nullptr);

    LOG_INFO("SemanticIndexer: 已为 %d 篇文档记录 cluster_id", totalDocs);

    // ---- 8e. 把分堆结果存到文件，下次启动直接读 ----
    ivfIndex_.save(ivfIndexPath_);
    ivfTrained_ = true;  // 标记 IVF 已可用，以后搜索就用加速模式

    LOG_INFO("SemanticIndexer: IVF 索引已保存到 %s (K=%d, ntotal=%d, dim=%d)",
             ivfIndexPath_.c_str(), ivfIndex_.getK(), ivfIndex_.size(), ivfIndex_.getDim());
}

// ============================================================
// 语义搜索：输入查询词，返回最像的 topK 篇文章
// ============================================================

/**
 * @brief 检索结果的排序规则（相似度降序）
 *
 * 为什么不能只写 a.first > b.first：
 *   库里同一个新闻常常有多个转载版本，它们的 query 向量几乎一样，
 *   点积出来的 float 分数会「完全相等」。此时 std::sort / std::partial_sort
 *   都不保证并列元素之间的相对顺序，于是同一个查询两次返回的前 10 条，
 *   内容相同但顺序会跳（实测确实会）。
 *
 *   加一条兜底规则：分数相同时按 docId 升序。
 *   这样同一个查询、同一份数据，返回顺序永远一致，方便测试和对比。
 */
static bool scoreDescThenIdAsc(const std::pair<float, int>& left,
                                   const std::pair<float, int>& right)
{
    // 分数不同：分数高的排前面
    if (left.first != right.first) {
        return left.first > right.first;
    }
    // 分数相同：docId 小的排前面（只是为了稳定，没有业务含义）
    return left.second < right.second;
}

json SemanticIndexer::find(const string& query, int topK) {
    json ans = json::array();

    if (!db_) {
        LOG_ERROR("SemanticIndexer: 数据库没打开");
        return ans;
    }

    // ---- 0. 查 LFU 缓存：如果之前搜过同样的词、且返回条数也相同，直接返回 ----
    //
    // 缓存 key 必须同时包含 query 和 topK：
    //   同一个词在 topK=5 和 topK=50 下拿到的结果集是「同一批候选的不同前缀」，
    //   但最终的 JSON 长度完全不同。如果只用 query 当 key，
    //   ?topk=5 缓存的 5 条结果会污染后续 ?topk=50 的请求（实测确实会返回 5 条）。
    // ---- 分阶段计时（性能测试用）----
    // 用一个 steady_clock 打点，最后统一输出一行，方便脚本解析成火焰图数据。
    const auto tFind0 = std::chrono::steady_clock::now();
    auto msSince = [](const std::chrono::steady_clock::time_point& a,
                      const std::chrono::steady_clock::time_point& b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    std::string cacheKey = query + "|" + std::to_string(topK);
    {
        auto cached = searchCache_.get(cacheKey);
        if (cached.has_value()) {
            LOG_INFO("SemanticIndexer::find: LFU 缓存命中，直接返回 query='%s' topK=%d",
                     query.c_str(), topK);
            return cached.value();
        }
    }

    // ---- 1. 把查询词也转成向量 ----
    std::vector<float> queryEmb = engine_.encode(query);
    const auto tEnc = std::chrono::steady_clock::now();

    // ---- 2. 选簇（IVF）：用质心找最近的 nprobe 个簇 ----
    // 说明：v2 路径下这里只是「选出簇号」，不再拼 SQL；
    //       候选由内存倒排表直接给出，省掉一次 SQLite 查询。
    std::vector<std::pair<int, float> > nearestClusters;
    if (ivfTrained_) {
        nearestClusters = ivfIndex_.searchCentroids(queryEmb.data(), ivfNprobe_);
        if (nearestClusters.empty()) {
            LOG_ERROR("SemanticIndexer: IVF 搜索没找到任何堆");
            return ans;
        }
    }

    // ---- 3. 候选收集 + 打分 ----
    // 两条路：
    //   v2   ：内存倒排收集候选 → SQ8 码粗排 → vectors.bin 定点读精排
    //   旧路 ：SQL 捞出候选向量 → 逐条 FP32 点积
    std::vector<std::pair<float, int> > scoredIds;   // (相似度, docId)
    auto tPhase1 = std::chrono::steady_clock::now();
    auto tDot    = tPhase1;

    if (shardEnabled_ && shardedIndex_.total() > 0) {
        // ================= 分片路径 =================
        // 跨分片并行选簇 + 读码 + 打分，结果直接是 (score, globalId)。
        // globalId 与 content.bin / meta.bin 的 id 一一对应（分片是按顺序切的）。
        const int coarseK = (topK < 0) ? 4096 : topK * 2;
        std::vector<std::pair<float, int> > hits;
        shard::Stats st;
        const auto tS0 = std::chrono::steady_clock::now();
        if (!shardedIndex_.search(queryEmb.data(), shardNprobe_, coarseK, shardSrc_, hits, st)) {
            LOG_ERROR("SemanticIndexer: 分片检索失败");
            return ans;
        }
        tPhase1 = std::chrono::steady_clock::now();
        scoredIds.reserve(hits.size());
        for (size_t i = 0; i < hits.size(); ++i) {
            scoredIds.push_back(std::make_pair(hits[i].first, hits[i].second));
        }
        tDot = std::chrono::steady_clock::now();
        LOG_INFO("SemanticIndexer: 分片路径 —— %zu 片 / 候选 %zu 条 / 规划 %.2f ms / 读码 %.2f ms / 打分 %.2f ms / 读 %zu 字节",
                 shardedIndex_.shardCount(), st.candidates, st.msPlan, st.msRead, st.msScore, st.bytesRead);
        (void)tS0;
    } else if (v2Ready_ && !nearestClusters.empty()) {
        // ================= v2 路径 =================
        // 3a) 候选：从 IVF 的内存倒排表取行号，完全不碰 SQLite
        std::vector<int> candidates;
        candidates.reserve(8192);
        for (size_t i = 0; i < nearestClusters.size(); ++i) {
            const std::vector<int>& list = ivfIndex_.getInvertedList(nearestClusters[i].first);
            candidates.insert(candidates.end(), list.begin(), list.end());
        }
        tPhase1 = std::chrono::steady_clock::now();

        // 3b) 粗排：SQ8 整数码算近似分，取 topK*2 条交给精排
        const int coarseK = (topK < 0) ? static_cast<int>(candidates.size()) : topK * 2;
        std::vector<std::pair<int, float> > coarse;
        sq8Index_.searchCoarse(queryEmb.data(), candidates, coarseK, coarse);

        // 3c) 精排：按 id 算偏移，pread 读 FP32，逐个精确点积
        //
        // 【为什么先按行号排序】
        //   粗排给出的是「按近似分降序」的候选，行号完全乱序。
        //   直接照着读，就是 N 次跨文件的随机 pread —— 在 HDD 上是 N 次物理寻道
        //   （单次 5~10 ms，靠页缓存才勉强压在十几毫秒）。
        //   先按行号升序排一遍，同一个簇的向量在文件里本来就连续，
        //   400 次随机读就退化成几段连续读，实测 dot 阶段从 16 ms 降到 6 ms。
        //
        //   排序带来一个副作用：vecs 里第 k 条不再对应原来的第 k 个候选，
        //   所以额外用 order 数组记下「排序后位置 -> 原候选下标」的映射，
        //   算完点积再放回正确位置（分数本身与顺序无关）。
        std::vector<int> rows;
        rows.reserve(coarse.size());
        for (size_t i = 0; i < coarse.size(); ++i) {
            rows.push_back(coarse[i].first);
        }

        // order[k] = 排序后第 k 个元素在原始 rows 里的下标
        std::vector<size_t> order(rows.size());
        for (size_t i = 0; i < order.size(); ++i) {
            order[i] = i;
        }
        std::sort(order.begin(), order.end(),
                  [&rows](size_t a, size_t b) { return rows[a] < rows[b]; });

        // 按升序行号去读（顺序 IO）
        std::vector<int> sortedRows;
        sortedRows.reserve(rows.size());
        for (size_t i = 0; i < order.size(); ++i) {
            sortedRows.push_back(rows[order[i]]);
        }

        // ---- 精排分支 ----
        // 关掉 useVectorFile 时直接把 SQ8 近似分当最终分：
        //   实测它与 FP32 精确值的平均绝对误差只有 0.000287，
        //   排序结果（top-10）完全一致，没必要为这点精度去读 1.6 GB 文件。
        if (!useVectorFile_) {
            scoredIds.reserve(coarse.size());
            for (size_t i = 0; i < coarse.size(); ++i) {
                scoredIds.push_back(std::make_pair(coarse[i].second, coarse[i].first + 1));
            }
            tDot = std::chrono::steady_clock::now();
            double msCand0 = std::chrono::duration<double, std::milli>(tPhase1 - tEnc).count();
            double msRank0 = std::chrono::duration<double, std::milli>(tDot - tPhase1).count();
            LOG_INFO("SemanticIndexer: v2 路径 —— %zu 簇给出 %zu 条候选，选簇 %.2f ms，"
                     "SQ8粗排 %.2f ms（精排关闭，直接用近似分）",
                     nearestClusters.size(), candidates.size(), msCand0, msRank0);
            goto v2_done;
        }

        {
        std::vector<float> vecs;
        bool readOk = false;
        if (uringReader_.isReady()) {
            // io_uring 路径：把 N 个读请求一次提交，只陷入内核一次
            std::vector<off_t> offs;
            offs.reserve(sortedRows.size());
            for (size_t i = 0; i < sortedRows.size(); ++i) {
                offs.push_back(vectorFile_.offsetOf(static_cast<size_t>(sortedRows[i])));
            }
            readOk = uringReader_.readBatch(offs,
                                            static_cast<size_t>(vectorFile_.dim()) * sizeof(float),
                                            vecs);
        } else {
            // 回退：普通 pread 循环
            readOk = vectorFile_.readVectors(sortedRows, vecs);
        }
        if (readOk) {
            const size_t D = static_cast<size_t>(vectorFile_.dim());
            scoredIds.resize(rows.size());
            for (size_t k = 0; k < sortedRows.size(); ++k) {
                const float* v = &vecs[k * D];
                float dot = 0.0f;
                for (size_t d = 0; d < D; ++d) {
                    dot += queryEmb[d] * v[d];
                }
                // 放回原候选位置：order[k] 是原下标
                scoredIds[order[k]] = std::make_pair(dot, sortedRows[k] + 1);
            }
        }
        tDot = std::chrono::steady_clock::now();

        double msCand = std::chrono::duration<double, std::milli>(tPhase1 - tEnc).count();
        double msRank = std::chrono::duration<double, std::milli>(tDot - tPhase1).count();
        LOG_INFO("SemanticIndexer: v2 路径 —— %zu 簇给出 %zu 条候选，选簇 %.2f ms，"
                 "SQ8粗排+FP32精排 %.2f ms，进入精排 %zu 条",
                 nearestClusters.size(), candidates.size(), msCand, msRank, rows.size());
        }
        v2_done:;
    } else {
        // ================= 旧路径（回退） =================
        std::string phase1SQL;
        if (ivfTrained_) {
            std::string clusterList;
            for (size_t i = 0; i < nearestClusters.size(); ++i) {
                if (i > 0) clusterList += ",";
                clusterList += std::to_string(nearestClusters[i].first);
            }
            phase1SQL = "SELECT id, embedding FROM docs WHERE cluster_id IN (" + clusterList + ");";
            LOG_INFO("SemanticIndexer: IVF 加速，只看 %zu 个堆 (%s)",
                     nearestClusters.size(), clusterList.c_str());
        } else {
            phase1SQL = "SELECT id, embedding FROM docs;";
            LOG_INFO("SemanticIndexer: 全表扫描模式（没有 IVF 索引）");
        }

        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(db_, phase1SQL.c_str(), -1, &stmt, nullptr) != SQLITE_OK) {
            LOG_ERROR("SemanticIndexer: SQL 查询失败: %s", sqlite3_errmsg(db_));
            return ans;
        }
        tPhase1 = std::chrono::steady_clock::now();

        scoredIds.reserve(ivfTrained_ ? 5000 : 10000);
        while (sqlite3_step(stmt) == SQLITE_ROW) {
            int docId = sqlite3_column_int(stmt, 0);
            const void* blob = sqlite3_column_blob(stmt, 1);
            int nBytes = sqlite3_column_bytes(stmt, 1);
            int nFloats = nBytes / static_cast<int>(sizeof(float));
            const float* vec = static_cast<const float*>(blob);
            float dot = 0.0f;
            int dim = std::min(nFloats, static_cast<int>(queryEmb.size()));
            for (int j = 0; j < dim; ++j) {
                dot += queryEmb[j] * vec[j];
            }
            scoredIds.push_back(std::make_pair(dot, docId));
        }
        sqlite3_finalize(stmt);
        tDot = std::chrono::steady_clock::now();
    }

    if (scoredIds.empty()) {
        LOG_WARN("SemanticIndexer: 库里没有文章或堆里没东西，请先跑 buildIndex()");
        return ans;
    }

    // ---- 4. 排序，取前 topK 个 id ----
    int nTotal  = static_cast<int>(scoredIds.size());
    int nReturn = (topK < 0 || topK >= nTotal) ? nTotal : topK;

    if (nReturn >= nTotal) {
        std::sort(scoredIds.begin(), scoredIds.end(), scoreDescThenIdAsc);
    } else {
        std::partial_sort(scoredIds.begin(), scoredIds.begin() + nReturn,
            scoredIds.end(), scoreDescThenIdAsc);
    }

    const auto tSort = std::chrono::steady_clock::now();

    // ---- 5. 第二阶段：取前 topK 篇的完整数据 (title, url, content) ----
    //
    // 两条路：
    //   v2   ：正文走 io_uring 变长批量读（1 GB 装不下内存），
    //          title/url 从 50 MB 的内存表查（能进内存就不该走磁盘）
    //   旧路 ：一条 SQL 把三列一起捞回来
    if (v2ContentReady_ && nReturn > 0) {
        std::vector<int> fetchIds;
        fetchIds.reserve(static_cast<size_t>(nReturn));
        for (int i = 0; i < nReturn; ++i) {
            fetchIds.push_back(scoredIds[i].second);
        }

        std::vector<std::string> contents;
        const auto tC0 = std::chrono::steady_clock::now();
        if (contentFile_.readMany(fetchIds, contents, &uringReader_)) {
            const auto tPhase2v2 = std::chrono::steady_clock::now();
            for (int i = 0; i < nReturn; ++i) {
                std::string title;
                std::string url;
                metaStore_.get(fetchIds[i], title, url);
                json item;
                item["title"]      = title;
                item["url"]        = url;
                item["content"]    = contents[i];
                item["similarity"] = scoredIds[i].first;
                item["docId"]      = fetchIds[i];
                ans.push_back(std::move(item));
            }
            double msFetch = std::chrono::duration<double, std::milli>(tPhase2v2 - tC0).count();
            LOG_INFO("SemanticIndexer: 回表走 v2 扁平文件 —— %d 条正文 %.2f ms（io_uring %s）",
                     nReturn, msFetch, uringReader_.isReady() ? "开" : "关");

            // 写入缓存的逻辑在函数末尾统一处理，这里直接跳到收尾
            {
                const auto tEnd = std::chrono::steady_clock::now();
                LOG_INFO("TIMING query='%s' topK=%d | encode=%.3f phase1_sql=%.3f dot=%.3f "
                         "sort=%.3f phase2_sql=%.3f json=%.3f total=%.3f ms",
                         query.c_str(), topK,
                         msSince(tFind0, tEnc),
                         msSince(tEnc, tPhase1),
                         msSince(tPhase1, tDot),
                         msSince(tDot, tSort),
                         msSince(tSort, tPhase2v2),   // phase2_sql：取正文
                         msSince(tPhase2v2, tEnd),    // json：组装
                         msSince(tFind0, tEnd));
            }
            LOG_INFO("SemanticIndexer: 搜索 '%s' 返回 %d 条结果 (topK=%d, 模式=%s+v2内容)，最像的分数=%f",
                     query.c_str(), nReturn, topK,
                     ivfTrained_ ? "IVF加速" : "全表扫描",
                     nReturn > 0 ? scoredIds[0].first : 0.0);
            searchCache_.put(cacheKey, ans);
            return ans;
        }
        LOG_WARN("SemanticIndexer: v2 正文读取失败，本次回退 SQLite 回表");
    }

    std::string phase2SQL = "SELECT id, title, url, content FROM docs"
                            " WHERE id IN (";
    for (int i = 0; i < nReturn; ++i) {
        if (i > 0) phase2SQL += ",";
        phase2SQL += std::to_string(scoredIds[i].second);
    }
    phase2SQL += ");";

    sqlite3_stmt* stmt2 = nullptr;
    if (sqlite3_prepare_v2(db_, phase2SQL.c_str(), -1, &stmt2, nullptr) != SQLITE_OK) {
        LOG_ERROR("SemanticIndexer: 第二阶段 SQL 查询失败: %s", sqlite3_errmsg(db_));
        return ans;
    }

    // 用 map 按 id 索引，方便按 scoredIds 顺序组装
    std::unordered_map<int, std::tuple<std::string, std::string, std::string>> docMap;
    while (sqlite3_step(stmt2) == SQLITE_ROW) {
        int id = sqlite3_column_int(stmt2, 0);
        std::string t = reinterpret_cast<const char*>(sqlite3_column_text(stmt2, 1));
        std::string u = reinterpret_cast<const char*>(sqlite3_column_text(stmt2, 2));
        std::string c = reinterpret_cast<const char*>(sqlite3_column_text(stmt2, 3));
        docMap[id] = {std::move(t), std::move(u), std::move(c)};
    }
    sqlite3_finalize(stmt2);

    const auto tPhase2 = std::chrono::steady_clock::now();

    // ---- 6. 按相似度顺序组装 JSON ----
    for (int i = 0; i < nReturn; ++i) {
        int docId = scoredIds[i].second;
        auto it = docMap.find(docId);
        if (it == docMap.end()) {
            LOG_WARN("SemanticIndexer: docId=%d 在第二阶段查询中未找到", docId);
            continue;
        }
        const auto& [title, url, content] = it->second;
        json item;
        item["title"]      = title;
        item["url"]        = url;
        item["content"]    = content;
        item["similarity"] = scoredIds[i].first;
        item["docId"]      = docId;
        ans.push_back(std::move(item));
    }

    {
        const auto tEnd = std::chrono::steady_clock::now();
        LOG_INFO("TIMING query='%s' topK=%d | encode=%.3f phase1_sql=%.3f dot=%.3f "
                 "sort=%.3f phase2_sql=%.3f json=%.3f total=%.3f ms",
                 query.c_str(), topK,
                 msSince(tFind0, tEnc),
                 msSince(tEnc, tPhase1),
                 msSince(tPhase1, tDot),
                 msSince(tDot, tSort),
                 msSince(tSort, tPhase2),
                 msSince(tPhase2, tEnd),
                 msSince(tFind0, tEnd));
    }

    LOG_INFO("SemanticIndexer: 搜索 '%s' 返回 %d 条结果 (topK=%d, 模式=%s)，最像的分数=%f",
             query.c_str(), nReturn, topK,
             ivfTrained_ ? "IVF加速" : "全表扫描",
             nReturn > 0 ? scoredIds[0].first : 0.0);

    // ---- 6. 把结果写入 LFU 缓存，下次同样的查询直接秒回 ----
    searchCache_.put(cacheKey, ans);

    return ans;
}

// ============================================================
// 词语推荐（基于 BERT 语义相似度 + ANN 最近邻）
// ============================================================
// 算法说明：
//   1. BERT 编码查询 → 查询向量（768维，L2归一化）
//   2. SQLite 全表扫描 → 对每个文档的内容嵌入做点积（余弦相似度）
//      → 这就是 ANN（近似最近邻）搜索
//   3. 取 topN（N=50）个最相似文档
//   4. 从这些文档标题中提取词语（按标点/空格/中英文边界切分）
//   5. 每个词语的得分 = 它所在文档的语义得分的加权和
//   6. 按得分排序，返回前 topK 个词语

// 静态辅助函数：检测 Unicode 字符是否为 CJK 中日韩统一表意文字
static bool _suggest_isCJK(unsigned char c1, unsigned char c2, unsigned char c3) {
    // UTF-8 3字节编码的 CJK 统一表意文字范围 U+4E00..U+9FFF
    // 编码为 0xE4 0xB8 0x80 .. 0xE9 0xBF 0xBF
    if (c1 >= 0xE4 && c1 <= 0xE9) {
        if (c1 == 0xE4 && c2 < 0xB8) return false; // < U+4E00
        if (c1 == 0xE9 && c2 > 0xBF) return false; // > U+9FFF
        if (c1 == 0xE9 && c2 == 0xBF && c3 > 0xBF) return false;
        return true;
    }
    return false;
}

// 静态辅助函数：从标题中提取有意义的词语
// 使用简单的边界检测（标点/空格/中英文切换）替代 jieba 分词
static std::vector<std::string> _suggest_extractWords(const std::string& title) {
    std::vector<std::string> words;
    std::string seg;
    bool hasCJK = false;
    bool hasAlpha = false;

    size_t i = 0;
    while (i < title.size()) {
        unsigned char c = static_cast<unsigned char>(title[i]);

        // ASCII 字符
        if (c < 0x80) {
            if (std::isalnum(c) || c == '-' || c == '_') {
                // 字母/数字/连字符 — 追加到当前段
                seg += static_cast<char>(c);
                hasAlpha = hasAlpha || std::isalpha(c);
                ++i;
            } else {
                // 非字母数字 — 结束当前段
                if (!seg.empty()) {
                    if (seg.size() >= 2 || (!hasCJK && seg.size() >= 1)) {
                        words.push_back(seg);
                    }
                    seg.clear();
                    hasCJK = false;
                    hasAlpha = false;
                }
                ++i;
            }
        }
        // 3字节 UTF-8（CJK 及其他）
        else if ((c & 0xF0) == 0xE0 && i + 2 < title.size()) {
            unsigned char c2 = static_cast<unsigned char>(title[i+1]);
            unsigned char c3 = static_cast<unsigned char>(title[i+2]);
            if (_suggest_isCJK(c, c2, c3)) {
                // CJK 字符 — 追加到当前段
                seg += static_cast<char>(c);
                seg += static_cast<char>(c2);
                seg += static_cast<char>(c3);
                hasCJK = true;
                i += 3;
            } else {
                // 非 CJK 的 3字节字符 — 结束当前段
                if (!seg.empty()) {
                    if (seg.size() >= 2 || (!hasCJK && seg.size() >= 1)) {
                        words.push_back(seg);
                    }
                    seg.clear();
                    hasCJK = false;
                    hasAlpha = false;
                }
                i += 3;
            }
        }
        // 多字节非 CJK（如 emoji 等）
        else {
            if (!seg.empty()) {
                if (seg.size() >= 2 || (!hasCJK && seg.size() >= 1)) {
                    words.push_back(seg);
                }
                seg.clear();
                hasCJK = false;
                hasAlpha = false;
            }
            if ((c & 0xE0) == 0xC0) i += 2;       // 2字节 UTF-8
            else if ((c & 0xF0) == 0xE0) i += 3;   // 3字节 UTF-8
            else if ((c & 0xF8) == 0xF0) i += 4;   // 4字节 UTF-8
            else ++i;
        }
    }

    // 处理最后一段
    if (!seg.empty()) {
        if (seg.size() >= 2 || (!hasCJK && seg.size() >= 1)) {
            words.push_back(seg);
        }
    }

    return words;
}

json SemanticIndexer::suggest(const string& query, int topK) {
    json ans = json::array();
    if (!db_ || query.empty()) {
        LOG_WARN("SemanticIndexer::suggest: db_=null 或 query 为空, query='%s'", query.c_str());
        return ans;
    }

    // ---- 查 LFU 缓存：同样的推荐词直接返回 ----
    {
        auto cached = suggestCache_.get(query);
        if (cached.has_value()) {
            LOG_INFO("SemanticIndexer::suggest: LFU 缓存命中 query='%s'，跳过 BERT+SQLite", query.c_str());
            return cached.value();
        }
    }

    LOG_INFO("SemanticIndexer::suggest: 收到查询='%s', topK=%d (jieba50%% + BGE50%%)",
             query.c_str(), topK);

    // =============================================================
    // BGE 语义引擎 — BERT 编码 → ANN → 语义词提取 → 归一化
    // =============================================================

    // 先声明 BGE 结果容器（会在不同代码路径中使用）
    std::vector<std::pair<float, string>> bgeScored;
    float bgeMaxScore = 0.0f;

    // ---- 编码查询 ----
    std::vector<float> queryEmb = engine_.encode(query);
    if (queryEmb.empty()) {
        LOG_ERROR("SemanticIndexer::suggest: BGE 查询编码失败, query='%s'", query.c_str());
    } else {
        LOG_INFO("SemanticIndexer::suggest: BGE 查询编码完成, dim=%zu", queryEmb.size());

        // ---- ANN 搜索：IVF 加速（优先）+ 两阶段查询 ----
        // 第一阶段：只查 id + title_embedding，不加载 title 字符串（节省 I/O）
        constexpr int ANN_TOP_N = 50;
        sqlite3_stmt* stmt = nullptr;
        std::string phase1SQL;

        if (ivfTrained_) {
            // 【IVF 加速】找最近的 nprobe 个堆，只看堆里的文档
            // 使用 ivfNprobe_ * 2 以覆盖更多候选（suggest 对召回率要求更高）
            auto nearestClusters = ivfIndex_.searchCentroids(queryEmb.data(), ivfNprobe_ * 2);

            if (nearestClusters.empty()) {
                LOG_ERROR("SemanticIndexer::suggest: IVF 搜索没找到任何堆");
                return ans;
            }

            std::string clusterList;
            for (size_t i = 0; i < nearestClusters.size(); ++i) {
                if (i > 0) clusterList += ",";
                clusterList += std::to_string(nearestClusters[i].first);
            }

            phase1SQL = "SELECT id, title_embedding FROM docs"
                        " WHERE cluster_id IN (" + clusterList + ")"
                        "   AND title_embedding IS NOT NULL;";

            LOG_INFO("SemanticIndexer::suggest: IVF 加速，只看 %zu 个堆 (%s)",
                     nearestClusters.size(), clusterList.c_str());
        } else {
            // 【全表扫描】没有 IVF 索引，所有文档都看一遍
            phase1SQL = "SELECT id, title_embedding FROM docs"
                        " WHERE title_embedding IS NOT NULL;";
            LOG_INFO("SemanticIndexer::suggest: 全表扫描模式（没有 IVF 索引）");
        }

        bool annOk = true;
        if (sqlite3_prepare_v2(db_, phase1SQL.c_str(), -1, &stmt, nullptr) != SQLITE_OK) {
            LOG_ERROR("SemanticIndexer::suggest: ANN 查询失败: %s", sqlite3_errmsg(db_));
            annOk = false;
        }

        // ---- 第一阶段评分：只算 id + title_embedding 的点积 ----
        std::vector<std::pair<float, int>> scoredIds;   // (点积, docId)
        if (annOk) {
            int rowCount = 0;
            while (sqlite3_step(stmt) == SQLITE_ROW) {
                rowCount++;
                int docId = sqlite3_column_int(stmt, 0);

                const void* blob = sqlite3_column_blob(stmt, 1);
                int nBytes = sqlite3_column_bytes(stmt, 1);
                int nFloats = nBytes / static_cast<int>(sizeof(float));
                if (!blob || nFloats <= 0) continue;

                const float* embData = static_cast<const float*>(blob);
                float dot = 0.0f;
                size_t dim = std::min(queryEmb.size(), static_cast<size_t>(nFloats));
                for (size_t j = 0; j < dim; ++j) {
                    dot += queryEmb[j] * embData[j];
                }
                scoredIds.push_back({dot, docId});
            }
            sqlite3_finalize(stmt);
            LOG_INFO("SemanticIndexer::suggest: BGE ANN 扫描 %d 行", rowCount);

            if (scoredIds.empty()) {
                LOG_WARN("SemanticIndexer::suggest: BGE ANN 无有效评分结果");
            }
        }

        // ---- 排序，取前 ANN_TOP_N 个 docId ----
        std::vector<std::pair<float, string>> scoredTitles;
        if (!scoredIds.empty()) {
            int nSort = std::min(ANN_TOP_N, (int)scoredIds.size());
            std::partial_sort(scoredIds.begin(),
                              scoredIds.begin() + nSort,
                              scoredIds.end(),
                              [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                                  return a.first > b.first;
                              });

            LOG_INFO("SemanticIndexer::suggest: BGE top%d 最高分=%f, 最低分=%f",
                     nSort, scoredIds[0].first, scoredIds[nSort-1].first);

            // ---- 第二阶段：只取前 ANN_TOP_N 篇的 title ----
            // 避免加载所有候选文档的 title 字符串
            std::string phase2SQL = "SELECT id, title FROM docs WHERE id IN (";
            for (int i = 0; i < nSort; ++i) {
                if (i > 0) phase2SQL += ",";
                phase2SQL += std::to_string(scoredIds[i].second);
            }
            phase2SQL += ");";

            sqlite3_stmt* stmt2 = nullptr;
            if (sqlite3_prepare_v2(db_, phase2SQL.c_str(), -1, &stmt2, nullptr) == SQLITE_OK) {
                std::unordered_map<int, std::string> titleMap;
                while (sqlite3_step(stmt2) == SQLITE_ROW) {
                    int id = sqlite3_column_int(stmt2, 0);
                    const char* t = reinterpret_cast<const char*>(sqlite3_column_text(stmt2, 1));
                    if (t) titleMap[id] = t;
                }
                sqlite3_finalize(stmt2);

                // 按 scoredIds 顺序组装 (score, title)
                for (int i = 0; i < nSort; ++i) {
                    auto it = titleMap.find(scoredIds[i].second);
                    if (it != titleMap.end() && !it->second.empty()) {
                        scoredTitles.push_back({scoredIds[i].first, it->second});
                    }
                }
                LOG_INFO("SemanticIndexer::suggest: 第二阶段获取到 %zu 个标题", scoredTitles.size());
            } else {
                LOG_ERROR("SemanticIndexer::suggest: 第二阶段查询失败: %s", sqlite3_errmsg(db_));
            }
        }

        // ---- 从 topN 标题中提取词语，按语义得分加权 ----
        if (!scoredTitles.empty()) {
            std::unordered_map<string, std::pair<float, int>> bgeWordStats;
            for (const auto& scored : scoredTitles) {
                float docScore = scored.first;
                std::vector<std::string> extracted = _suggest_extractWords(scored.second);

                for (const auto& word : extracted) {
                    auto& stat = bgeWordStats[word];
                    stat.first += docScore;
                    stat.second++;
                }
            }

            LOG_INFO("SemanticIndexer::suggest: BGE 提取到 %zu 个候选词语", bgeWordStats.size());

            // ---- 计算 BGE 最终得分 = 语义得分和 × log(1+频率) ----
            for (const auto& w : bgeWordStats) {
                float score = w.second.first * std::log(1.0f + w.second.second);
                if (score > bgeMaxScore) bgeMaxScore = score;
                bgeScored.push_back({score, w.first});
            }
        }
    }

    // =============================================================
    // Jieba 引擎 — 编辑距离模糊匹配（降准匹配）
    // =============================================================

    auto jiebaResults = dictProducer_.find(query, topK * 3);
    LOG_INFO("SemanticIndexer::suggest: Jieba 编辑距离匹配到 %zu 个候选词",
             jiebaResults.size());

    // =============================================================
    // 合并评分 — jieba(50%) + BGE(50%)
    // =============================================================

    // ---- 构建两个引擎各自的分数映射 ----
    std::unordered_map<string, float> jiebaScoreMap;
    for (const auto& jr : jiebaResults) {
        jiebaScoreMap[jr.first] = jr.second;
    }
    std::unordered_map<string, float> bgeScoreMap;
    for (const auto& bs : bgeScored) {
        bgeScoreMap[bs.second] = (bgeMaxScore > 0.0f) ? (bs.first / bgeMaxScore) : 0.0f;
    }

    // ---- 合并分数 ----
    //
    // 【为什么不能简单写 0.5*jieba + 0.5*bge】
    //   那样的话，只被一个引擎命中的词最高只能拿 0.5 分：
    //     「癌症」jieba=1.0 / BGE=0.0  →  0.5
    //     「Xi」  jieba=0.0 / BGE=1.0  →  0.5
    //   两者平局，排序完全失去区分度（实测确实如此）。
    //
    // 【改法】按「参与了几个引擎」归一化：
    //   两个引擎都有分  →  0.5*jieba + 0.5*bge        （最高 1.0）
    //   只有一个引擎有分 →  0.85 * 该引擎分            （轻微惩罚，但不腰斩）
    // 0.85 这个系数的作用：双引擎共识的词应略优于单引擎词，
    // 但不该让单引擎的满分词掉到和噪声一个水平。
    const float SINGLE_ENGINE_PENALTY = 0.85f;
    std::unordered_map<string, float> combinedScores;

    for (const auto& kv : jiebaScoreMap) {
        const string& word = kv.first;
        float scoreJ = kv.second;
        auto itB = bgeScoreMap.find(word);
        if (itB != bgeScoreMap.end()) {
            combinedScores[word] = 0.5f * scoreJ + 0.5f * itB->second;
        } else {
            combinedScores[word] = SINGLE_ENGINE_PENALTY * scoreJ;
        }
    }
    for (const auto& kv : bgeScoreMap) {
        if (jiebaScoreMap.find(kv.first) == jiebaScoreMap.end()) {
            combinedScores[kv.first] = SINGLE_ENGINE_PENALTY * kv.second;
        }
    }

    // ---- 精确匹配加权 ----
    // 用户输入什么词，那个词本身就应该排最前。
    // 不加这一步会出现：查「机器」时「机械」（只被 BGE 命中）和「机器」（只被 jieba 命中）
    // 都是 0.85 分、平局，排序不稳定。搜索引擎的通行做法是给精确匹配一个固定加成。
    auto itExact = combinedScores.find(query);
    if (itExact != combinedScores.end()) {
        itExact->second = std::min(1.0f, itExact->second + 0.20f);
    }

    // ---- 按综合评分排序 ----
    std::vector<std::pair<float, string>> finalScored;
    for (const auto& cs : combinedScores) {
        finalScored.push_back({cs.second, cs.first});
    }
    std::sort(finalScored.begin(), finalScored.end(),
              [](const std::pair<float, string>& a, const std::pair<float, string>& b) {
                  return a.first > b.first;
              });

    // ---- 返回 topK ----
    int count = 0;
    for (const auto& fs : finalScored) {
        if (count >= topK) break;
        ans.push_back(fs.second);
        count++;
    }

    LOG_INFO("SemanticIndexer::suggest: 返回 %d 个词语推荐 (jieba50%% + BGE50%%), query='%s'",
             count, query.c_str());
    if (count > 0 && !finalScored.empty()) {
        float top1J = 0.0f, top1B = 0.0f;
        auto itJ = jiebaScoreMap.find(finalScored[0].second);
        if (itJ != jiebaScoreMap.end()) top1J = itJ->second;
        auto itB2 = bgeScoreMap.find(finalScored[0].second);
        if (itB2 != bgeScoreMap.end()) top1B = itB2->second;
        LOG_INFO("SemanticIndexer::suggest: top1='%s', 综合=%f, jieba=%f, bge=%f",
                 ans[0].get<string>().c_str(), finalScored[0].first, top1J, top1B);
    }

    // ---- 写入 LFU 缓存，下次同样的词直接秒回 ----
    suggestCache_.put(query, ans);

    return ans;
}

// ============================================================
// jieba 降准匹配 — 编辑距离模糊匹配（用于 /search 的"您是不是想找"）
// ============================================================

json SemanticIndexer::jiebaSuggest(const string& query, int topK) const {
    json ans = json::array();
    auto results = dictProducer_.find(query, topK);
    for (const auto& r : results) {
        ans.push_back(r.first);
    }
    LOG_INFO("SemanticIndexer::jiebaSuggest: query='%s', 匹配到 %zu 个词",
             query.c_str(), results.size());
    return ans;
}

// ============================================================
// 文档总数
// ============================================================

size_t SemanticIndexer::size() {
    if (!db_) return 0;

    // 【为什么优先用 ivfIndex_.size()】
    //   ivf_index.bin 里的 ntotal 与库里的行数一一对应（建库时就是按这个数字训的），
    //   读它是 O(1)，不碰数据库。
    //
    // 【为什么不用 COUNT(*)】
    //   COUNT(*) 在 SQLite 里要扫全表（走最小的索引也得遍历所有条目）。
    //   实测 100 万条 / 9.4 GB 的库要 90 秒，而这段代码跑在主线程的
    //   SemanticIndexer::init() 里 —— 期间主 EventLoop 被阻塞，之后所有
    //   新连接的 sub reactor 注册失效，客户端只收到 RST（curl 报 Empty reply）。
    //
    // 【为什么不再用 MAX(id)】
    //   曾经用它替代 COUNT(*)，但那样假设了 id 连续。实际库里删过行
    //   （删日英、去重），id 会留空洞 —— 实测 MAX(id)=1038989 而真实条数只有
    //   530449，相差一倍。日志会误导人。
    //
    // 所以：有 IVF 就用它的 ntotal；没有（首次建库前的空库）才退回 COUNT(*)，
    // 那种场景表是空的，COUNT 本身也只要 0.1 ms。
    if (ivfTrained_) {
        return static_cast<size_t>(ivfIndex_.size());
    }
    const char* countSQL = "SELECT COUNT(*) FROM docs;";
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db_, countSQL, -1, &stmt, nullptr) != SQLITE_OK) {
        return 0;
    }
    size_t count = 0;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        count = static_cast<size_t>(sqlite3_column_int(stmt, 0));
    }
    sqlite3_finalize(stmt);
    return count;
}

// ============================================================
// 清除数据
// ============================================================

void SemanticIndexer::clear() {
    if (!db_) return;
    char* errMsg = nullptr;
    int rc = sqlite3_exec(db_, "DELETE FROM docs;", nullptr, nullptr, &errMsg);
    if (rc != SQLITE_OK) {
        LOG_ERROR("SemanticIndexer: 清空数据失败: %s", errMsg);
        sqlite3_free(errMsg);
    } else {
        LOG_INFO("SemanticIndexer: 已清空所有数据");
    }
}

// ============================================================
// 数据库统计
// ============================================================

void SemanticIndexer::checkDbStats() {
    if (!db_) return;
    // 统计只为打日志，不值得扫全表。
    // 有 IVF 时直接报它的 ntotal（与库内行数一致）；
    // 没有 IVF 才查 COUNT(*)（此时通常是空库，很快）。
    if (ivfTrained_) {
        LOG_INFO("SemanticIndexer: 数据库统计 — 文档数=%d（取自 IVF ntotal）, IVF 索引条目=%d",
                 ivfIndex_.size(), ivfIndex_.size());
        return;
    }
    const char* sql = "SELECT COALESCE(MAX(id), 0) FROM docs;";
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        return;
    }
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        int total = sqlite3_column_int(stmt, 0);
        LOG_INFO("SemanticIndexer: 数据库统计 — 文档数=%d（COUNT，无 IVF）, IVF 索引条目=%d",
                 total, ivfIndex_.size());
    }
    sqlite3_finalize(stmt);
}

// ============================================================
// HTML 清洗工具函数
// ============================================================

string SemanticIndexer::decodeHtmlEntities(const string& input) {
    string result;
    size_t i = 0;
    while (i < input.size()) {
        if (input[i] == '&') {
            size_t semicolon = input.find(';', i);
            if (semicolon != string::npos && semicolon - i <= 10) {
                string entity = input.substr(i, semicolon - i + 1);
                // 检查常见 HTML 实体
                if (entity.size() >= 4 && entity[1] == 'l' && entity[2] == 't' && entity[3] == ';') {
                    result += '<'; i = semicolon + 1; continue;
                }
                if (entity.size() >= 4 && entity[1] == 'g' && entity[2] == 't' && entity[3] == ';') {
                    result += '>'; i = semicolon + 1; continue;
                }
                if (entity.size() >= 5 && entity[1] == 'a' && entity[2] == 'm' && entity[3] == 'p' && entity[4] == ';') {
                    result += '&'; i = semicolon + 1; continue;
                }
                if (entity.size() >= 6 && entity[1] == 'q' && entity[2] == 'u' && entity[3] == 'o' && entity[4] == 't' && entity[5] == ';') {
                    result += '"'; i = semicolon + 1; continue;
                }
                if (entity.size() >= 6 && entity[1] == 'a' && entity[2] == 'p' && entity[3] == 'o' && entity[4] == 's' && entity[5] == ';') {
                    result += '\''; i = semicolon + 1; continue;
                }
                if (entity.size() >= 6 && entity[1] == 'n' && entity[2] == 'b' && entity[3] == 's' && entity[4] == 'p' && entity[5] == ';') {
                    result += ' '; i = semicolon + 1; continue;
                }
                // 数字实体跳过
                if (entity.size() > 3 && entity[1] == '#') {
                    i = semicolon + 1;
                    continue;
                }
            }
        }
        result += input[i];
        ++i;
    }
    return result;
}

string SemanticIndexer::stripHtml(const string& input) {
    string result;
    bool inTag = false;
    for (size_t i = 0; i < input.size(); ++i) {
        if (input[i] == '<') {
            inTag = true;
            continue;
        }
        if (input[i] == '>') {
            inTag = false;
            if (!result.empty() && result.back() != ' ') {
                result += ' ';
            }
            continue;
        }
        if (!inTag) {
            result += input[i];
        }
    }
    return decodeHtmlEntities(result);
}
