# 语义搜索引擎 (BERT + SQ8 粗排 + 扁平文件存储 + jieba 双引擎)

基于 C++17 实现的**语义搜索引擎**，使用 **BERT 模型**进行稠密向量编码，通过**向量点积（余弦相似度）** 进行语义检索。使用 **SQLite** 持久化存储文档和 embedding。网络层采用多 Reactor 模型 + 线程池处理并发请求。

**双引擎词语推荐**: [`/suggest`](#-词语推荐) 端点整合了 **jieba 编辑距离(50%)** + **BGE 语义向量(50%)** 的综合评分，提供更准确的词语联想。

**并发能力**: 编码环节已去掉全局推理锁，8 核机器可以真正并行推理；
回表改成「正文扁平文件 + title/url 常驻内存」，不再依赖 SQLite 的行格式。
实测单机 QPS 从 63.5 提到 **103.9**，端到端 p50 从 57 ms 降到 **50 ms**。

**分片检索层**: 为「库大到内存装不下」预留的架构。单库 53 万条时码只有 389 MB，
全常驻内存即可，分片反而慢 16 倍；但当库涨到千万级（码 7.7 GB），分片 + 按需读 + io_uring
是唯一可行解 —— 实测跨片随机读比 `pread` 串行快 **2.0~4.2 倍**。默认关闭，
配置项 `useShards` 控制。

**SQ8 粗排**: 向量检索从「每次查询把 600 条 FP32 向量从 SQLite 捞出来逐条点积」改为
**内存 SQ8 码粗排** —— 530k × 768 B = 389 MB 常驻内存，4 倍压缩，
与 FP32 精确排序的 top-10 完全一致。实现在 [`include/Sq8Index.h`](include/Sq8Index.h)，
回表则走 [`include/V2Content.h`](include/V2Content.h) 的扁平文件。

> 早期还实现过一条「读 `vectors.bin` 做 FP32 精排」的路径。实测精度提升为零
> （SQ8 与 FP32 的 top-10 完全相同），却要吃 1.6 GB 页缓存、把回表从 0.81 ms 挤到 11.37 ms，
> 因此整条路径已删除。数据保留在[性能基线](#性能基线)里作为记录。

---

## 目录

- [系统架构](#系统架构)
- [项目目录结构](#项目目录结构)
- [代码风格与约定](#代码风格与约定)
- [环境要求](#环境要求)
- [构建与运行](#构建与运行)
- [配置文件](#配置文件)
- [协议与 API](#协议与-api)
- [客户端使用](#客户端使用)
- [核心模块说明](#核心模块说明)
- [性能基线](#性能基线)
- [数据流](#数据流)
- [技术原理](#技术原理)

---

## 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                    客户端 (cli/client)                        │
│        HTTP GET 请求 → JSON 响应（HTTP/1.1）                  │
└──────────────────────┬──────────────────────────────────────┘
                         │ TCP (IPv4)
┌──────────────────────▼──────────────────────────────────────┐
│                    服务端 (src/)                              │
│  ┌─────────────┐  ┌──────────────┐  ┌────────────────┐      │
│  │  TcpServer   │  │  threadpool  │  │   EventLoop     │      │
│  │ (多 Reactor) │─▶│  (线程池)    │  │ (主+子事件循环)  │      │
│  └──────┬───────┘  └──────┬───────┘  └────────────────┘      │
│         │                 │                                   │
│  ┌──────▼─────────────────▼───────┐                          │
│  │    onMessage() HTTP 路由       │                          │
│  │  recvHttp() → parseHttpGet()   │                          │
│  │  /search  → SemanticIndexer     │                          │
│  │  /semantic → SemanticIndexer   │                          │
│  │  /suggest → SemanticIndexer     │                          │
│  └─────────────────────────────────┘                          │
│                                                              │
│  ┌────────────────────────────────────────────────────────┐  │
│  │            SemanticIndexer (核心模块)                    │  │
│  │  ┌──────────────────┐  ┌────────────────────┐         │  │
│  │  │ BertInferEngine   │  │     SQLite3 DB    │         │  │
│  │  │ (ONNX Runtime)    │  │ docs表(id,title,  │         │  │
│  │  │ model.onnx +      │  │ url,content,      │         │  │
│  │  │ tokenizer.json    │  │ embedding BLOB,   │         │  │
│  │  └──────────────────┘  │ title_embedding,   │         │  │
│  │  ┌──────────────────┐  │ cluster_id)        │         │  │
│  │  │ IVFIndex          │  └────────────────────┘         │  │
│  │  │ K-Means 聚类      │                                 │  │
│  │  │ √ 训练: K-Means++ │                                 │  │
│  │  │ √ 搜索: IVF nprobe│                                 │  │
│  │  │ √ 持久化: 二进制   │                                 │  │
│  │  └──────────────────┘                                 │  │
│  │  ┌──────────────────┐                                 │  │
│  │  │ DictProducer      │                                 │  │
│  │  │ (jieba.dict.utf8) │                                 │  │
│  │  │ Levenshtein 编辑   │                                 │  │
│  │  │ 距离 → 降准匹配    │                                 │  │
│  │  └──────────────────┘                                 │  │
│  │  ┌──────────────────────────────────────────────────┐ │  │
│  │  │ 检索层                                            │ │  │
│  │  │  Sq8Index      : 全量 uint8 码常驻内存，粗排打分   │ │  │
│  │  │  V2Content     : 正文/meta 扁平文件，替代 SQLite   │ │  │
│  │  └──────────────────────────────────────────────────┘ │  │
│  └────────────────────────────────────────────────────────┘  │
│                                                              │
│  ┌──────────────────┐  ┌──────────────────────┐              │
│  │  WordPieceTokenizer│ │       Configer        │              │
│  │  (BERT 子词分词)    │ │   (配置解析器)        │              │
│  └──────────────────┘  └──────────────────────┘              │
└───────────────────────────────────────────────────────────────┘
```

### 数据流架构图

```
                          ┌──────────────┐
                          │  HTTP 请求    │
                          │  GET /xxx?q=  │
                          └──────┬───────┘
                                 │ parseHttpGet()
                                 ▼
                          ┌──────────────┐
                          │  路由分发      │
                          │  onMessage()  │
                          └──────┬───────┘
                                 │
              ┌──────────────────┼─────────────────────┐
              │                  │                      │
              ▼                  ▼                      ▼
   ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
   │  /search         │  │  /suggest        │  │  / (帮助)        │
   │  /semantic       │  │                  │  │                  │
   └──────┬───────────┘  └──────┬───────────┘  └──────────────────┘
          │                     │
          │ SemanticIndexer     │ SemanticIndexer::suggest()
          │ ::find()            │
          ▼                     ▼
 ┌──────────────────┐  ┌─────────────────────────────────────┐
 │ BERT 编码层       │  │  ┌─────────────────────────────┐   │
 │ query → 768维向量  │  │  │ BGE 引擎 (BERT)             │   │
 └────────┬─────────┘  │  │  query → 768维向量            │   │
          │            │  │  SELECT title_embedding       │   │
          ▼            │  │  dot product → top50          │   │
 ┌──────────────────┐  │  │  提取词语 → 归一化 score_bge  │   │
 │ IVF + SQLite 检索   │  │  └─────────────────────────────┘   │
 │ ① searchCentroids  │  │              +                     │
 │ ② cluster_id IN () │  │  ┌─────────────────────────────┐   │
 │ ③ dot product      │  │  │ jieba 引擎 (DictProducer)   │   │
 │ ④ sort Top-10      │  │  │  load jieba.dict.utf8        │   │
 └────────┬─────────┘  │  │  首字 + 长度过滤             │   │
          │            │  │  Levenshtein 编辑距离        │   │
          ▼            │  │  → score_jieba ∈ [0,1]      │   │
 ┌──────────────────┐  │  └─────────────────────────────┘   │
 │ JSON 裸数组       │  │              +                     │
 │ [{title, url,    │  │  ┌─────────────────────────────┐   │
 │   content,score}] │  │  │ 融合评分                      │   │
 └──────────────────┘  │  │  final = 0.5×score_jieba     │   │
                       │  │        + 0.5×score_bge       │   │
                       │  │  sort Top-10                 │   │
                       │  └─────────────────────────────┘   │
                       └──────────┬─────────────────────────┘
                                  │
                                  ▼
                       ┌──────────────────┐
                       │ JSON 文本数组     │
                       │ ["词1","词2",...] │
                       └──────────────────┘
```

---

## 项目目录结构

```
search-engine/
├── cli/                          # 客户端
│   ├── client.cpp                # TCP 客户端实现
│   ├── html/
│   │   ├── cli.html              # Web 客户端（前端页面，25 KB）
│   │   └── img/                  # 页面用图（favicon / 立绘 / 头像，约 1 MB）
│   └── CMakeLists.txt
├── config/
│   └── serch.conf                # 主配置文件（所有可调参数）
├── data/
│   ├── semantic_index.db         # SQLite 数据库（自动创建，存储文档+向量）
│   └── yuliao/
│       ├── xml/                  # RSS/XML 原始语料（分频道）
│       └── stop_words_zh.txt     # 中文停用词表
├── dict/                         # jieba 词典文件
├── docs/
│   └── img/                      # 性能报告图（V1 / V2 / V3 / 分片 / 100 万条）
│       └── src/                  # 生成这些图的 HTML 源（Chrome headless 截图）
│   └── jieba.dict.utf8           # jieba 词典（35 万词条）
├── model/                        # BERT 模型文件
│   ├── model.onnx                # ONNX 格式 BERT 模型
│   ├── tokenizer.json            # HuggingFace Tokenizer 配置
│   ├── vocab.txt                 # 词表（备用）
│   ├── config.json               # 模型配置
│   └── onnxruntime_lib/          # ONNX Runtime 预编译库
│       ├── include/              # C/C++ API 头文件
│       └── lib/                  # .so 动态库文件
├── include/                      # 头文件（声明）
│   ├── Acceptor.h                # 连接接收器
│   ├── Configer.h                # 配置解析器
│   ├── DictProducer.h            # jieba 词典加载 + 编辑距离模糊匹配
│   │                            # - 加载 jieba.dict.utf8（35万词条）
│   │                            # - find() 首字过滤 + Levenshtein 编辑距离
│   ├── EventLoop.h               # 事件循环
│   ├── InetAddress.h             # IP 地址封装
│   ├── InferEngine.h             # BERT 推理引擎
│   │                            # - BertInferEngine 类：ONNX Runtime 封装
│   │                            # - encodeSingle() / encodeBatch()
│   ├── IVFIndex.h                # IVF 倒排文件索引（K-Means 聚类加速）
│   │                            # - K-Means++ 初始化（固定种子 42）
│   │                            # - 迭代训练（最多 50 轮）直到收敛
│   │                            # - 空簇处理（分裂噪声扰动）
│   │                            # - nprobe 搜索（查询最近 nprobe 个簇）
│   │                            # - 二进制持久化（load/save）
│   ├── mylog.h                   # 日志系统
│   ├── PageLib.h                 # 网页库
│   ├── SemanticIndexer.h         # 语义索引器
│   │                            # - SQLite 存储文档+embedding
│   │                            # - buildIndex() / find() / suggest() / size()
│   │                            # - suggest(): jieba(50%) + BGE(50%) 双引擎
│   │                            # - find(): IVF 加速（K-Means 聚类过滤）
│   ├── sqlite3.h                 # SQLite3 C API 头文件（amalgamation）
│   ├── Socket.h / SockIO.h       # Socket 封装
│   ├── Task.h                    # 任务封装
│   ├── taskQueue.h               # 线程安全任务队列
│   ├── TcpConnetion.h            # TCP 连接封装
│   ├── TcpServer.h               # TCP 服务器（Reactor）
│   ├── threadpool.h              # 线程池
│   ├── WordPieceTokenizer.hpp    # BERT 子词分词器（header-only）
│   │                            # - 加载 tokenizer.json
│   │                            # - tokenize() / convert_tokens_to_ids()
│   └── json/                     # JSON 库（nlohmann）
├── src/                          # 源文件（实现）
│   ├── main.cpp                  # 入口，HTTP 路由，初始化+启动
│   ├── Configer.cpp              # 配置解析实现
│   ├── DictProducer.cpp          # DictProducer 实现
│   ├── InferEngine.cpp           # BertInferEngine 实现
│   ├── IVFIndex.cpp              # IVFIndex 实现（K-Means 训练+搜索+持久化）
│   ├── SemanticIndexer.cpp       # SemanticIndexer 实现
│   ├── TcpServer.cpp             # 服务器网络层
│   ├── TcpConnetion.cpp          # 连接管理
│   ├── threadpool.cpp            # 线程池实现
│   └── ...                       # 其他网络组件
├── log/                          # 运行时日志输出
├── build/                        # 编译输出目录
├── CMakeLists.txt                # 顶级 CMake 配置
└── README.md                     # 本文件
```

---

## 代码风格与约定

### 命名（统一小驼峰 / 大驼峰，不用 snake_case）

| 类别 | 规则 | 示例 |
|------|------|------|
| 类 / 结构体 | 大驼峰 PascalCase | `BertInferEngine`、`SemanticIndexer`、`IVFIndex` |
| 函数 / 方法 | 小驼峰 camelCase | `buildIndex()`、`searchCentroids()`、`encodeSingle()`、`computeInferLen()` |
| 成员变量 | 小驼峰 + 尾部下划线 | `engine_`、`db_`、`ivfIndex_`、`inferMutex_` |
| 局部变量 | 小驼峰 | `queryEmb`、`realLen`、`inferLen`、`tokens` |
| 常量 | 全大写下划线 | `BERT_MAX_SEQ_LEN`、`BERT_HIDDEN_SIZE` |

> `snake_case`（如 `encode_single`、`find_config_file`）属于早期写法，已在 2026-11 统一改为驼峰。
> 新增代码请遵循上表，不要混用。
>
> **唯一例外：[`include/WordPieceTokenizer.hpp`](include/WordPieceTokenizer.hpp)**
> 这个文件是从 GitHub 上游原封不动引入的第三方实现，内部保留上游的 `snake_case`
> （`tokenize_full`、`wordpiece_tokenize` 等），目的是将来上游更新时能直接 diff。
> 项目只通过 `tokenize_full()` 一个入口使用它，耦合面很小。
> 如果你看到这个文件里有下划线命名，那是**有意为之**，不是漏改。

### 注释

- 函数头写 `@brief / @param / @return`
- 注释解释「**为什么这么做**」，而不是复述「这行在做什么」
- 遇到魔法数字、上限值、阈值，必须在旁边写清「这个值从哪来、能不能更小」

### 并发

- 能不引入锁就不引入；必须引入时，注释里写清「保护什么、代价是什么」
- 共享可变状态（如 ORT Session、SQLite 连接）一律显式串行化，不靠「大概不会同时调用」

### 构建

- C++17 标准；压测前必须显式 `cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-O2 -march=native" ..`
- 当前 `CMakeLists.txt` 强制 `Debug`，这是历史遗留，压测前务必覆盖

---

## 环境要求

| 组件 | 版本 |
|------|------|
| 操作系统 | Linux (Ubuntu 18.04+) |
| 编译器 | GCC 7.0+（需要 C++17 支持） |
| CMake | 3.10+ |
| tinyxml2 | 用于 XML 解析（编译时链接） |
| SQLite3 | 运行时 libsqlite3.so（动态链接） |
| ONNX Runtime | 预编译版 1.25.1（已包含在 `model/onnxruntime_lib/`） |

### 安装依赖

```bash
# Ubuntu / Debian
sudo apt-get install build-essential cmake libtinyxml2-dev libsqlite3-dev
```

> 如果没有 root 权限，可以使用系统自带的 `libsqlite3.so.0` 运行时库，并提供 `sqlite3.h` 头文件（已包含在 `include/sqlite3.h`）。

---

## 构建与运行

### 1. 编译

```bash
cd search-engine
mkdir -p build && cd build
cmake ..
make -j$(nproc)
```

编译产物：
- `build/server` — 服务端可执行程序
- `build/cli/client` — 客户端可执行程序

### 2. 配置

编辑 [`config/serch.conf`](config/serch.conf) 确保以下路径正确：

```ini
modelPath:  /home/marisa/code1/VectorDB/model/model.onnx   # BERT ONNX 模型
vocabPath:  /home/marisa/code1/VectorDB/model/tokenizer.json # Tokenizer 配置
sqliteDbPath: /home/marisa/code1/VectorDB/data/semantic_index.db  # SQLite 数据库
xmlPath:    /home/marisa/code1/search-engine/data/yuliao/xml  # XML 语料目录
```

**首次运行前需要确保：**
- BERT 模型文件 [`model.onnx`](model/model.onnx) 和 [`tokenizer.json`](model/tokenizer.json) 存在
- XML 语料库在 [`xmlPath`](config/serch.conf) 指向的目录下

### 3. 运行服务端

```bash
cd build
LD_LIBRARY_PATH=../model/onnxruntime_lib/lib ./server
```

> 需设置 `LD_LIBRARY_PATH` 包含 ONNX Runtime 动态库路径。

启动过程：
1. 加载配置 & 初始化日志
2. **启动 TCP 服务器 & 线程池**（此时 `g_serverReady = false`，客户端连接会被拒绝并提示"正在初始化"）
3. 初始化 BERT 推理引擎（加载 model.onnx 到 ONNX Runtime）
4. 打开/创建 SQLite 数据库，检查 `docs` 表中是否有数据
5. **无数据时**：遍历 XML 语料 → BERT 编码为 768 维向量 → 写入 SQLite
6. **已有数据时**：跳过建库，直接提供服务
7. `g_serverReady = true`，开始正常处理客户端请求

### 4. 运行客户端

```bash
cd build
./cli/client <服务器IP> <端口>
# 默认连接 192.168.159.129:8080
# 示例：./cli/client 127.0.0.1 8080
```

---

## 配置文件

配置文件 [`config/serch.conf`](config/serch.conf) 采用 `key:value` 格式，支持 `#` 注释（行首注释和内联注释）。

### 完整配置项

> 与搜索返回条数相关的一项：`searchTopK`（默认 200）。正整数表示返回前 N 条，
> `-1` 表示返回全部候选；客户端可用 URL 参数 `?topk=N` 覆盖单次请求。

```ini
# ==================== 路径配置 ====================
xmlPath:           # XML 语料库目录
modelPath:         # BERT ONNX 模型文件路径
vocabPath:         # HuggingFace tokenizer.json 路径
sqliteDbPath:      # SQLite 数据库文件路径
sq8Path:           # v2：SQ8 量化码文件（粗排用，全量常驻内存）
contentBinPath:    # 阶段 2：正文扁平文件（1 GB，装不下内存，按需读）
contentIdxPath:    # 阶段 2：正文索引（4 MB，记录每条起始偏移，常驻内存）
metaBinPath:       # 阶段 2：title + url 扁平文件（50 MB）
metaIdxPath:       # 阶段 2：meta 索引（4 MB）
jiebaDictPath:     # jieba 词典文件路径（dict/jieba.dict.utf8）
logPath:           # 日志文件路径
ivfIndexPath:      # IVF 索引文件路径（二进制持久化，自动创建）

# ==================== 网络配置 ====================
serverIp:          # 监听 IP 地址
serverPort:        # 监听端口号
subEventLoopCount: # 子 EventLoop 数量（多 Reactor 模型）

# ==================== 线程池配置 ====================
threadPoolThreadCount: # 工作线程数
threadPoolQueueSize:   # 任务队列最大长度

# ==================== v2 检索层（可选） ====================
useShards:         # 分片检索开关（0=单库，默认；1=分片）
shardCount:        # 分片数
shardDataDir:      # 分片数据根目录（下面有 shard_0..N）
shardNprobe:       # 每个分片选几个簇
shardCodeSource:   # 取码方式：resident | pread | uring

# ==================== 日志配置 ====================
logBufferSize:     # 日志缓冲区大小（条目数）
logLevel:          # 日志级别：0=DEBUG 1=INFO 2=WARN 3=ERROR
```

---

## 协议与 API

### 通信协议

- **传输层**: TCP
- **应用层**: HTTP/1.1
- **编码**: UTF-8（URL 中的非 ASCII 字符需 Percent-Encoding）
- **请求格式**: HTTP GET 请求
- **响应格式**: HTTP 响应，`Content-Type: application/json; charset=utf-8`

### API 端点

#### 1. 语义搜索

**端点**: `GET /search?q=<关键词>` 或 `GET /semantic?q=<关键词>`

两个端点功能完全相同，均使用 BERT 语义搜索。

**可选参数**:

| 参数 | 说明 | 示例 |
|------|------|------|
| `q` / `query` / `keywords` | 查询关键词（三选一，需 URL 编码） | `q=%E7%99%8C%E7%97%87` |
| `topk` / `limit` | 返回条数。正整数表示返回前 N 条；`-1` 表示返回全部候选 | `topk=50` |
| （不传 `topk`） | 使用配置文件 `searchTopK` 的值，默认 **200** | — |

> 几个约定：
> - `topk` 上限 10000，超出这个范围的值会被忽略、沿用配置默认值（防止一次请求把响应体撑爆）
> - `topk=0`、负数、非数字同样会被忽略，回落到配置默认值
> - 同一个 query 在不同 `topk` 下的结果会各自缓存（缓存 key 是 `query|topk`），互不污染

**请求示例**:

```
GET /search?q=%E7%99%8C%E7%97%87 HTTP/1.1
Host: 127.0.0.1:8080
Connection: keep-alive
Accept: application/json
```

**响应示例**:

```json
[
    {
        "title": "文章标题",
        "url": "原文链接",
        "content": "摘要文本...",
        "score": 0.8923
    },
    {
        "title": "另一篇相关文章",
        "url": "https://example.com/article2",
        "content": "摘要文本...",
        "score": 0.7641
    }
]
```

**实现**: [`SemanticIndexer::find()`](include/SemanticIndexer.h)

**搜索模式**（根据是否已训练 IVF 自动选择）：

| 模式 | 条件 | 性能 | 说明 |
|------|------|------|------|
| **IVF 加速** | IVF 索引文件存在 | O(K×dim + N×nprobe/K×dim) | K-Means 聚类过滤，仅扫描 nprobe 个最近簇 |
| **全表扫描（降级）** | IVF 未训练或无文件 | O(N×dim) | 暴力遍历所有文档（首次建库回退） |

搜索流程（IVF 加速模式）：
1. 用 BERT 将查询编码为 768 维向量
2. 调用 [`IVFIndex::searchCentroids()`](include/IVFIndex.h) 找到最近的 nprobe 个簇
3. 仅从这些簇中 `SELECT ... WHERE cluster_id IN (...)` 读取文档
4. 计算查询向量与各文档向量的点积（余弦相似度）
5. 按相似度降序排列，取前 `topk` 条返回（`topk` 来自 URL 参数或配置 `searchTopK`；`-1` 表示全部候选）

---

#### 2. 词语推荐

**端点**: `GET /suggest?q=<关键词>`

返回相关的词语推荐列表，使用 **双引擎综合评分**。

**请求示例**:

```
GET /suggest?q=%E6%90%9C%E7%B4%A2%E5%BC%95 HTTP/1.1
Host: 127.0.0.1:8080
Connection: keep-alive
Accept: application/json
```

**响应示例**:

```json
["搜索引擎", "搜索引擎优化", "搜索引擎营销", "搜索技术", "搜索算法"]
```

**双引擎评分机制**:

| 引擎 | 方法 | 分数占比 | 说明 |
|------|------|---------|------|
| **jieba 编辑距离** | [`DictProducer::find()`](include/DictProducer.h) | 50% | 从 jieba 词典（35 万词条）中找首字母匹配、长度相近的词，计算 Levenshtein 编辑距离 → 相似度 |
| **BGE 语义向量 + IVF** | [`SemanticIndexer::suggest()`](include/SemanticIndexer.h) | 50% | BERT 编码查询 → IVF 聚类加速（只查最近 N 堆）→ 两阶段 SQL（先 id+embedding 评分，再取 title 提取词语）→ 归一化 |

**综合评分**: `final_score = 0.5 × score_jieba + 0.5 × score_bge`

最终按综合评分降序排列，返回 Top-10 推荐词。

**性能优化说明**（v2.0）：
- **IVF 加速**：suggest 的语义搜索现在与 find() 共享 IVF 聚类索引，只扫描距离最近的 `nprobe × 2` 个堆中的文档，而非全表扫描。对于 10,000 篇文档，扫描量从 10,000 行降至约 250 行 — **加速约 40 倍**。
- **两阶段查询**：第一阶段只加载 `id + title_embedding`（BLOB）计算点积评分；第二阶段仅对排序后的前 50 篇读取 `title` 字符串。SQLite I/O 减少约 80%。
- **LFU 缓存**：每次 recommend 结果缓存 500 条，重复查询直接回。

---

#### 3. 根路径（帮助信息）

**端点**: `GET /`

返回可用 API 端点的 JSON 描述。

---

### 状态码

| 状态码 | 含义 |
|--------|------|
| 200 OK | 请求成功 |
| 503 Service Unavailable | 服务器正在初始化（BERT 模型加载或索引构建中） |

### 查询示例

| `curl` 命令 | 描述 |
|-------------|------|
| `curl "http://127.0.0.1:8080/search?q=慢性病"` | 语义搜索 |
| `curl "http://127.0.0.1:8080/semantic?q=癌症治疗"` | 语义搜索（同功能） |
| `curl "http://127.0.0.1:8080/suggest?q=搜索"` | 词语推荐（双引擎） |
| `curl "http://127.0.0.1:8080/"` | 查看 API 帮助 |

> **语义搜索 vs 关键词搜索**：搜索"癌症"时也能找到"肿瘤"相关的文档，因为 BERT 将两者编码到了语义空间的相近位置。
>
> **词语推荐**：/suggest 返回 jieba(50%) + BGE(50%) 综合评分的推荐词，支持模糊匹配（如输入"搜索引"可得到"搜索引擎"）。

---

## 客户端使用

客户端提供交互式命令行界面，基于 HTTP 协议与服务端通信。

```bash
./cli/client 192.168.159.129 8080
```

服务端同时提供一个网页界面：浏览器打开 `http://<服务器IP>:8080/` 即可。

**页面与图片是分开的**：`cli/html/cli.html` 只有 25 KB，favicon、魔理沙立绘、标题头像
放在 `cli/html/img/` 下，页面里用相对路径引用（`src="img/marisa-mascot.png"`），
由服务端的路由 `GET /img/<文件名>` 提供，带 `Cache-Control: max-age=86400`。
早期这三个图是 base64 内嵌在 HTML 里的，导致单文件 1.3 MB、每次打开都要重传一遍。

```text
cli/html/
├── cli.html            25 KB   页面本体（启动时读入内存）
└── img/
    ├── favicon.png      210 KB
    ├── marisa-mascot.png 634 KB  右下角立绘
    └── marisa-avatar.png 136 KB  标题旁头像
```

两点注意：

- **改 `cli.html` 需要重启服务** —— 页面在启动时读进内存缓存（`g_staticHtmlContent`），
  改完不重启看到的还是旧的。
- **换图不用重启** —— `/img/` 每次请求现读磁盘，直接覆盖 `img/` 下的文件即可生效。

### 交互命令

| 命令 | 功能 |
|------|------|
| `<关键词>` | 词语推荐（双引擎），发送 `GET /suggest?q=<关键词>` |
| `/search <关键词>` | 语义搜索，发送 `GET /search?q=<关键词>` |
| `/semantic <关键词>` | 语义搜索（同功能），发送 `GET /semantic?q=<关键词>` |
| `/qps [关键词]` | 执行 20 秒 QPS 压测（HTTP，默认关键词"搜索引擎"） |
| `/help` 或 `/h` | 显示帮助 |
| `/quit` 或 `/exit` 或 `/q` | 退出客户端 |

### 输出格式

响应以格式化 JSON 输出，外壳为 `===` 分隔线。

---

## 核心模块说明

### [`SemanticIndexer`](include/SemanticIndexer.h) — 语义索引器（核心模块）

- **实现文件**: [`include/SemanticIndexer.h`](include/SemanticIndexer.h)（声明） + [`src/SemanticIndexer.cpp`](src/SemanticIndexer.cpp)（实现）
- **数据存储**: 使用 SQLite 数据库存储文档和 768 维稠密向量
- **`buildIndex()`**: 遍历 XML 语料 → BERT 编码 → 事务批量写入 SQLite → **训练 IVF K-Means 聚类 → 更新 cluster_id → 持久化 IVF 文件**
- **`find()`**: BERT 编码查询 → **IVF 加速**（searchCentroids → cluster_id 过滤 → 向量点积 → TopK）或全表扫描降级
- **`suggest()`**: **双引擎综合评分** — jieba 编辑距离(50%) + BGE 语义向量(50%) → **IVF 加速 ANN**（与 find() 共享聚类索引）+ **两阶段 SQL**（先 id+embedding 评分，再取 title 提取词语）→ 按综合分 TopK 返回
- **内部包含 [`DictProducer`](include/DictProducer.h)**：加载 jieba 词典，提供 Levenshtein 编辑距离匹配
- **内部包含 [`IVFIndex`](include/IVFIndex.h)**：K-Means 聚类加速向量检索
- **单例模式**: 通过 `init()` + `getPtr()` 全局访问

### [`IVFIndex`](include/IVFIndex.h) — IVF 分堆搜索（K-Means 聚类加速）

- **实现文件**: [`include/IVFIndex.h`](include/IVFIndex.h)（声明） + [`src/IVFIndex.cpp`](src/IVFIndex.cpp)（实现）
- **核心思路**: 把所有文章向量分成 K 堆，搜的时候只看最近的几堆，不用全看

**简单说就是"分堆找东西"**：

假设有一万篇文章，每篇都有一个 768 维的向量。搜的时候如果一篇篇比，太慢了。

**K-Means 分堆过程**:
1. **挑几个"组长"**：先随便挑 K 个点当"组长"（第一个随机挑，后面的尽量挑离已有点远的，这样组更分散）
2. **组员归队**：每篇文章去找离它最近的组长，加入这个组
3. **重选组长**：每个组算一个新组长（组内所有文章的平均位置）
4. **反复调整**：重复第 2-3 步，直到没人换组为止（最多 50 轮）
5. **特殊情况**：如果某个组没人了，从隔壁组复制一个队长加点随机抖动

**搜索时（nprobe）**：
- 查询词转成向量
- 先算跟 K 个组长的距离，找出最近的几个组（默认 5 个）
- 只看这几个组里的文章，不用全部扫描
- 原来要看 N 篇 → 现在只看 N × nprobe / K 篇，快很多

**存到文件**：
- 训练好的分组信息可以存到文件里，下次启动直接读
- 文件内容：[维度 | 组数 | 总数 | 组长坐标 | 每篇文章的归属]
- 文件路径在 [`config/serch.conf`](config/serch.conf) 的 `ivfIndexPath` 里配置

### [`Sq8Index.h`](include/Sq8Index.h) — SQ8 量化粗排

- **实现文件**: [`include/Sq8Index.h`](include/Sq8Index.h)
- **解决什么问题**: 53 万条 FP32 向量是 1.6 GB，一次查询的工作集 27 MB，远超 CPU 的 L3。
  瓶颈不是算力而是内存带宽 —— 实测 8,850 条候选要 52 ms。
  压成 uint8 后工作集 6.8 MB，能进 L3，点积降到 9 ms。
- **加载 `sq8.bin` 到内存，用整数码算近似点积**
  - 数学推导：库向量 `x[d] ≈ min[d] + code[d] * scale[d]`，所以
    `dot ≈ Σ q[d]*min[d] + Σ q[d]*scale[d]*code[d]`
  - `Σ q[d]*min[d]` 记作 `base`，`q[d]*scale[d]` 记作 `weight[d]`，两者只与 query 有关、循环外算一次
  - 每条候选只需 768 次「float × uint8」乘加
  - **实测精度**：与 FP32 精确值的余弦 `0.99997`，平均绝对误差 `0.000287`，全库 top-10 完全一致
- **`sq8.bin` 由 `export_v2.py` 从库导出**（脚本在语料生产侧，不进本仓库）

### [`V2Content.h`](include/V2Content.h) — 正文与元数据的扁平存储（阶段 2）

- **实现文件**: [`include/V2Content.h`](include/V2Content.h)（两个类）
- **解决什么问题**: SQLite 回表要给 200 个 id 各走一遍「B+ 树找页 → 解行格式 → 拷贝字段」，
  实测 2.97 ms；而且 SQLite 没有异步 API，worker 只能阻塞等
- **`MetaStore`**: title + url，530k 条共 **50 MB**，启动时全量读进内存，查表 O(1)
  - 这里刻意不用 io_uring —— **能进内存的数据不该走磁盘路径**
- **`ContentFile`**: 正文，530k 条共 **1 GB**，装不下内存，按需读
  - 长度技巧：索引里只存每条起始偏移，`len_i = offset_{i+1} - offset_i`，
    所以不需要「先读长度头再读正文」两轮往返
  - 实测回表 **2.97 ms → 0.39 ms**
- **`sanitizeUtf8()`**: 把非法 UTF-8 字节替换成 `?`
  - 必要性：JSON 序列化遇到非法 UTF-8 会抛异常，未捕获时整个进程 terminate
  - 实测一次坏的正文就能让服务崩掉，这层防线必须有

### [`ShardedIndex.h`](include/ShardedIndex.h) — 分片检索（可选，默认关闭）

- **实现文件**: [`include/ShardedIndex.h`](include/ShardedIndex.h)
- **解决的问题**: 库涨到千万级后，向量码 7.7 GB 装不进内存，只能按需从磁盘读。
  单文件按需读会让查询退化成上万次串行随机读；分片后可以按片并行。
- **分片方式**: 每片 13 万条，各自有独立的 IVF（K=500，质心 1.97 MB）和 sq8 文件（97 MB）。
  质心常驻内存（4 片共 8 MB），码按需读。
- **三种取码模式**（用于对照实验）:

  | 模式 | 做法 | 内存 |
  |---|---|---|
  | `resident` | 启动时把全部码读进内存 | 389 MB |
  | `pread` | 每次查询按行号逐条 `pread`（串行随机读） | 8 MB |
  | `uring` | 按分片分组、一次批量提交给 io_uring（并行随机读） | 8 MB |

- **一个必须注意的点**: 簇内行号是**散落**的（聚类按语义分，与存储顺序无关），
  实测平均连续段长度 = 1.0 条。想靠合并连续段减少读次数是徒劳的，
  2650 条候选就是 2650 次随机读 —— 这正是异步并行的价值所在。

### [`IoUringReader`](include/IoUringReader.h) — io_uring 批量读（可选，默认关闭）

- **实现文件**: [`include/IoUringReader.h`](include/IoUringReader.h)
- **不依赖 liburing**：本机只装了 `liburing.so.2`，没有开发包（缺 `liburing.h`）且无 root。
  io_uring 的接口本质就是 `io_uring_setup` / `io_uring_enter` 两个 syscall 加几段 mmap，自己包一层即可
- **做什么**: 把 N 个 `pread` 请求一次性塞进提交队列，只陷入内核 1 次，内核并行发起、批量回收
- **实测为什么默认关闭（两个独立原因）**:
  1. **定长批量读（精排读向量）**：整体从 `4.26 ms` 变慢到 `6.29 ms`。
     每请求固定开销约是 `pread` 的 2 倍（`12 µs` vs `6 µs`）：
     `pread` 是 `syscall → vfs_read → 拷贝`，io_uring 多了
     `SQE 构造 → enter → 建 kiocb → 完成队列 → 用户态回收` 一整套状态机。
     数据全在页缓存时，这 2 ms 就是纯亏。
  2. **变长批量读（`readBatchInto`，回表读正文）**：实现有 bug，读出的正文会从中间截断，
     JSON 序列化时报 `invalid UTF-8 byte`。已停用，回表走 `pread`。
     这条路径的环管理（SQ 空间检查、短读处理）还没写对。
- **并发限制**: io_uring 的 SQ/CQ 环是「单生产者单消费者」结构，
  多个线程同时提交会把 `head/tail` 与 `sq_array` 写乱（实测 4 个 worker 并发时直接段错误）。
  已加 `ringMutex_` 串行化提交 —— 要真正并行只能每线程一个环。
- **保守结论**: 在本项目当前的**数据规模**（53 万条，码 389 MB 全在内存）上，
  io_uring 没有可量化的优势。保留实现与配置开关。

- **但有一个场景它确实赢了：分片 + 码不常驻**（见 [`ShardedIndex.h`](include/ShardedIndex.h)）。
  当库大到码装不进内存、必须按需从磁盘读时，一次查询要发起上万次散落的小随机读：

  | 场景 | 读量 | 读请求数 | `pread` 串行 | io_uring 并行 | 加速 |
  |---|---|---|---|---|---|
  | 每片 10 簇 | 7.7 MB | 10,536 | 1776 ms | **420 ms** | **4.2×** |
  | 每片 100 簇 | 83 MB | 113,471 | 1473 ms | **744 ms** | **2.0×** |

  规律：**读得越分散（小范围、多请求），io_uring 优势越大**；
  读得越连续（大范围覆盖），`pread` 的内核预读越能兜底，优势收窄。
  所以判断标准不是「有没有用 io_uring」，而是「这一次查询的 IO 长得像哪种」。

### [`BertInferEngine`](include/InferEngine.h) — BERT 推理引擎

- **实现文件**: [`include/InferEngine.h`](include/InferEngine.h)（声明） + [`src/InferEngine.cpp`](src/InferEngine.cpp)（实现）
- 封装 **ONNX Runtime C++ API**，加载 `model.onnx` 进行 CPU 推理
- **`encode(text)`**: 接收字符串，返回 768 维 L2 归一化向量
- **`encodeBatch(texts)`**: 批量编码（内部仍是逐条推理，不组 batch）
- 内部使用 [`WordPieceTokenizer`](include/WordPieceTokenizer.hpp) 将文本转为 token IDs
- **推理长度按真实 token 数**：输入张量 shape 是 `[1, realLen]`，不再固定 pad 到 512。
  实测短查询 9.5 ms、24 字长句 24.5 ms；改前固定 512 时分别是 570 ms、568 ms
- **线程安全**：内部用一把 `inferMutex_` 把 `OrtSession::Run()` 和共享输入缓冲区串行化。
  多线程调用不会崩，但会排队；要真正并发请「每线程一个 `BertInferEngine` 实例」

### [`DictProducer`](include/DictProducer.h) — jieba 词典加载 + 编辑距离模糊匹配

- **实现文件**: [`include/DictProducer.h`](include/DictProducer.h)（声明） + [`src/DictProducer.cpp`](src/DictProducer.cpp)（实现）
- 加载 `dict/jieba.dict.utf8`（35 万词条），解析 `word freq pos_tag` 格式
- **`find(query, topK)`**: 首字过滤 + 长度过滤 → Levenshtein 编辑距离 → 相似度排序
- **编辑距离算法**: 两行 DP 优化，O(m×n) 时间，O(min(m,n)) 空间
- 为 `/suggest` 提供 jieba 编辑距离评分（50% 权重）

### [`WordPieceTokenizer`](include/WordPieceTokenizer.hpp) — BERT 子词分词器

- 从 `tokenizer.json`（HuggingFace 格式）加载词表和分词配置
- 实现 BERT 标准的 WordPiece 分词算法
- 自动添加 `[CLS]` / `[SEP]` 特殊标记
- 支持中文字符自动加空格（中文不需要分词，按字切分）

### [`Configer`](include/Configer.h) — 配置解析器

- 读取 `serch.conf`，每行 `key:value` 格式
- 跳过 `#` 开头的注释行，支持内联注释
- 提供 `getConfigMap()` 获取键值对映射

### SQLite 集成

- 使用 [`include/sqlite3.h`](include/sqlite3.h)（官方 amalgamation 头文件）和系统 `libsqlite3.so.0` 运行时库
- 建表语句：`CREATE TABLE IF NOT EXISTS docs (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT, url TEXT, content TEXT, embedding BLOB, title_embedding BLOB)`
- `embedding` 列：768 维 content 向量（3072 字节 BLOB），用于 `/search` 文档检索
- `title_embedding` 列：768 维 title 向量（3072 字节 BLOB），用于 `/suggest` 词语推荐
- 使用事务（BEGIN/COMMIT）批量写入提升性能
- `sqlite3_busy_timeout(5000)` + 写入重试循环避免 SQLITE_BUSY

### 网络层

| 组件 | 功能 |
|------|------|
| [`TcpServer`](include/TcpServer.h) | 多 Reactor 模型服务器，组合 Acceptor + 主 EventLoop + EventLoopGroup |
| [`Acceptor`](include/Acceptor.h) | 监听 socket，接受新连接 |
| [`EventLoop`](include/EventLoop.h) | epoll 事件循环，管理 IO 事件；支持主/子两种模式 |
| [`EventLoopGroup`](include/EventLoopGroup.h) | 子 EventLoop 管理器，通过轮询（Round-Robin）分配新连接到子 Reactor |
| [`TcpConnetion`](include/TcpConnetion.h) | 封装 TCP 连接，处理读写；支持 HTTP 请求读取（`recvHttp()`） |
| [`threadpool`](include/threadpool.h) | 线程池，异步处理业务逻辑 |

### [`mylog`](include/mylog.h) — 日志系统

- 双缓冲异步日志，生产者-消费者模型
- 支持 5 个级别：DEBUG / INFO / WARN / ERROR / FATAL
- 通过宏 `LOG_DEBUG` / `LOG_INFO` / `LOG_WARN` / `LOG_ERROR` 调用

---

## 性能基线

> 环境：i7-12650H 8 核 / 3300 MB / HDD / 内核 6.14  
> 语料：维基中文 500,000 + 真实新闻 39,014（去重后 30,449）= **530,449 篇**，768 维  
> 配置：IVF `K=8000`、`nprobe=10`、`searchTopK=200`、`threadPoolThreadCount=4`  
> 测法：40 次**互不相同**的 query（避开 LFU 缓存），先预热 10 次再计时  

下面三代架构的报告都是在**同一份 53 万条语料**上实测的。原图在 [`docs/img/`](docs/img/)，
生成图的 HTML 源在 `docs/img/src/`，改数据后可用 Chrome headless 重出图。

### 三代架构的演进（V1 → V2 → V3）

同一份语料、同一台机器、同一批 query，只有架构不同：

| 版本 | 关键改动 | 端到端 p50 | p90 | 最坏一次 |
|---|---|---|---|---|
| **V1** | 向量留在 SQLite，每次查询读出约 600 条 FP32 逐条点积 | 65.31 ms | 79.43 ms | 252.59 ms |
| **V2** | 53 万条压成 SQ8 码 389 MB 常驻内存，整数点积替代读盘 | 56.87 ms | 62.27 ms | **65.32 ms** |
| **V3** | 去掉全局推理锁；回表改扁平文件（`content.bin` + `meta.bin`） | **50.16 ms** | **55.78 ms** | — |

V3 相对 V1：p50 **−23%**、p90 **−30%**、最坏一次 **−74%**。
吞吐是另一条曲线 —— 同样的 V3 改造把单机 QPS 峰值从 63.5 推到 **103.9**。

### V1：向量留在 SQLite（65.3 ms）

<p align="center"><img src="docs/img/perf-arch-v1-530k.png" width="900" alt="V1：一次语义检索的时间分解"></p>

| 阶段 | avg | p90 | 占端到端 | 说明 |
|---|---|---|---|---|
| HTTP 接入 | 2.5 | — | 4% | EventLoop + 4 线程池 |
| BERT 编码 | 29.6 | 31.4 | **45%** | FP32 单条推理，与库大小无关 |
| 选簇 + 读向量 | 20.4 | 23.6 | **31%** | 8000 质心选 10 簇，再从 SQLite 读约 600 条（1.8 MB） |
| 点积打分 | 11.1 | 22.2 | 17% | 600 × 768 维标量乘加 |
| 排序 topK | 0.15 | 0.23 | — | `partial_sort` |
| 回表取正文 | 0.81 | 1.32 | 1% | 200 行走 SQLite |
| JSON 组装 | 0.69 | 0.85 | 1% | 60 KB / 200 条 |
| 返回响应 | 2.0 | — | 3% | keep-alive，含网络 |
| **端到端** | **65.31** | **79.43** | — | max 252.59 |

三个要点：

1. **BERT 是硬性下限**。29.6 ms 是 FP32 模型单条推理的固定成本，5 万条和 53 万条都是这个数 ——
   存储层优化到 0 也突破不了 29 ms。
2. **1.8 MB 的数据读了 20 ms**。这 20.4 ms 全是 HDD 随机读的代价，正好是 V2 的 SQ8 + 定点读要消掉的东西。
3. **点积的长尾来自簇大小不均**。中位簇 60 条、最大 550 条，撞上大簇扫描量翻好几倍，
   所以 p50 只有 3.9 ms 而 p90 是 22.2 ms。`K` 从 2828 提到 8000 后 p90 从 994 ms 降到 22 ms，长尾基本消失。

### V2：SQ8 常驻内存粗排（56.9 ms）

<p align="center"><img src="docs/img/perf-arch-v2-530k.png" width="900" alt="V2：时间分解与 V1/V2 阶段对照"></p>

同一批 query 的阶段对照（单位 ms）：

| 阶段 | V1 avg | V2 avg | V2 p90 | V2 max | 变化 |
|---|---|---|---|---|---|
| BERT 编码 | 29.62 | 27.59 | 32.32 | 33.19 | −7% |
| IVF 选簇 | 20.42 | 21.01 | 22.72 | 23.25 | — |
| 粗排 + 精排 | 11.14 | **1.86** | 2.35 | 2.70 | **−83%** |
| 排序 topK | 0.15 | 0.13 | 0.14 | 0.24 | — |
| 回表取正文 | 0.81 | 2.97 | 5.54 | 7.93 | **+267%** |
| JSON 组装 | 0.69 | 0.71 | 0.82 | 0.98 | — |
| **端到端** | 65.31 | **56.87** | 62.27 | 65.32 | **−13%** |
| 端到端 p90 | 79.43 | **62.27** | — | — | −22% |
| 端到端 max | 252.59 | **65.32** | — | — | −74% |

**改了什么**：原来每次查询都要从 SQLite 捞 600 条 FP32 向量（1.8 MB）再逐条点积，合计 31.6 ms；
现在 530,449 条向量压成 uint8 码常驻内存（389 MB，4 倍压缩），整数乘加一次扫完，只要 **1.86 ms**。

**代价是 0.0003**：SQ8 重建向量与原 FP32 向量的余弦相似度 0.99997，平均绝对误差 0.000287；
更关键的是全库对比 **top-10 完全重合 10/10**，排序结果一致 —— 所以精排直接沿用近似分就够了，
不必再去读那 1.6 GB 的 `vectors.bin`。

**代价之二藏在回表**：200 条正文仍然从 SQLite 取，0.81 → 2.97 ms（+267%）。
粗排省下的时间被它吃掉一部分，这是 V3 第一个要动的点。

**新瓶颈**：粗排已不是瓶颈，BERT 编码 48% + 选簇 37% 占掉 **85%**。
选簇要扫 8000 个质心 × 768 维 = 24.6 MB，超过 CPU L3 —— 把质心也量化成 SQ8（6.1 MB）能进缓存，
预计压到 5 ms 以内（尚未实施）。

### V3：去锁 + 扁平文件回表（50.2 ms）

<p align="center"><img src="docs/img/perf-arch-v3-530k.png" width="900" alt="V3：三阶段优化后的时间分解、p50 与 QPS 曲线"></p>

#### 整体结果（相对 V2）

| 指标 | V2 | 现在 | 变化 |
|------|-------------|------|------|
| 端到端 p50 | 57.16 ms | **50.16 ms** | −12% |
| 端到端 p90 | 74.49 ms | **55.78 ms** | −25% |
| 单机 QPS 峰值 | 63.5 | **103.9** | **+64%** |
| 回表耗时 | 2.97 ms | **0.39 ms** | −87% |
| BERT 编码 | 27.95 ms | 24.20 ms | −12% |

#### 各阶段耗时（最终配置）

| 阶段 | avg | p50 | p90 | 说明 |
|------|-----|-----|-----|------|
| BERT 编码 | 24.73 | 24.20 | 30.37 | **49%**，去掉推理锁后可并行 |
| IVF 选簇 | 19.14 | 19.75 | 22.63 | **38%**，8000 质心 × 768 维，超 L3 |
| 粗排 + 精排 | 1.75 | 1.70 | 2.28 | SQ8 内存粗排 |
| 回表取正文 | 1.42 | 0.39 | 3.10 | 扁平文件 pread + 内存查 meta |
| 排序 + JSON | 0.86 | 0.82 | 1.04 | — |
| **端到端** | **50.24** | **50.16** | **55.78** | — |

#### 阶段 1：去掉全局推理锁

**问题**：`BertInferEngine::encode()` 内部有一把 `inferMutex_`，把「分词 → 推理 → 池化 → 归一化」
整段串行化。单次推理 `intra_op=2` 线程，锁导致**一次只有一个请求在推理**，
8 核机器实测只跑到 **273%**（2.7 核）。

**改法**：锁存在两个理由，各自解决掉：

1. 三个输入缓冲区是实例成员，多线程会互相覆盖 → **改成 `encodeSingle()` 内的局部变量**
2. 担心 `OrtSession::Run()` 不可重入 → **实测不成立**，ONNX Runtime 文档明确说明
   `InferenceSession::Run()` 线程安全，可被多线程并发调用

**效果**：QPS 63.5 → **90.1**（+42%），单请求延迟不变。

#### 阶段 2：回表从 SQLite 换成扁平文件

**问题**：给 200 个 id 回表，SQLite 要走「B+ 树找页 → 解行格式 → 拷贝字段」，实测 2.97 ms，
且没有异步 API。

**改法**：

- `meta.bin`（title + url，50 MB）：**全量装内存**，查表 O(1)
- `content.bin`（正文，1 GB）：装不下内存，按需 `pread`
- 长度由「下一条 offset − 本条 offset」推算，避免两轮往返

**效果**：回表 2.97 → **0.39 ms**（−87%），端到端 p50 57 → 50 ms。

#### 阶段 3：高并发表现

| 客户端线程 | 阶段 0 QPS | **现在 QPS** | 现在 p50 |
|---|---|---|---|
| 1 | 16.2 | 19.8 | 49.9 ms |
| 2 | 33.8 | 37.0 | 53.6 ms |
| 4 | 35.5 | **63.3** | 63.2 ms |
| 8 | 38.3 | 65.9 | 124.0 ms |
| 16 | 63.5 | **103.9** | 146.7 ms |

阶段 0 时 2→4 线程就撞墙（QPS 35.5），现在到 16 线程还能到 103.9。

### 三个反直觉的实测结论

**1. 定长数组 + 定点读，在内存不足的机器上是负优化（已删除）**

早期实现过「读 `vectors.bin` 做 FP32 精排」。它要 1.6 GB 页缓存，而机器只有 3300 MB，
开启后数据库的页缓存被挤掉，回表从 0.81 ms 恶化到 11.37 ms。而这 1.6 GB 换来的是
0.000287 的精度提升、top-10 排序完全不变。**整条路径已删除**，只留这段记录。

**2. io_uring 在本机没有可量化优势**

定长批量读比 `pread` 慢 48%（每请求固定开销 2 倍）；变长批量读实现有 bug 已停用；
并发提交还会破坏环状态（需加锁串行）。详见 [`IoUringReader`](#includeiouringreaderh--io_uring-批量读可选默认关闭)。

**3. 真正的瓶颈从来不是 IO**

项目 87% 的时间花在「BERT 编码」和「IVF 选簇」两个纯 CPU 环节上。
阶段 0 时 QPS 卡在 36，加线程池（4→16）完全无效 —— 因为卡的是推理锁，不是线程数。
去掉锁之后 QPS 直接翻倍。

### 分片检索的实测（为千万级预留）

**动机**：单库 53 万条的码 389 MB，3.3 GB 内存装得下，查询零磁盘 IO —— 这时 io_uring 没用。
但千万级时码 7.7 GB，必须按需从磁盘读，一次查询退化成上万次散落随机读。

**分片方式**：4 片 × 132,612 条，每片独立 IVF（K=500）+ sq8 文件，质心常驻（共 8 MB），码按需读。

<p align="center"><img src="docs/img/perf-shard-iouring.png" width="900" alt="分片布局、三种取码模式对比与 io_uring 的适用边界"></p>

**三组对照（4 片合计，query 为原库第 5 条向量）**：

每片 10 簇（候选 10,536 条，读 7.7 MB）：

| 模式 | 读码 | 打分 | 总耗时 | 内存 |
|---|---|---|---|---|
| resident | 7.95 ms | 6.87 ms | **16.50 ms** | 389 MB |
| pread | 1775.96 ms | 6.82 ms | **1784.63 ms** | 8 MB |
| **uring** | **420.38 ms** | 6.69 ms | **428.80 ms** | 8 MB |

每片 100 簇（候选 113,471 条，读 83 MB）：

| 模式 | 读码 | 打分 | 总耗时 | 内存 |
|---|---|---|---|---|
| resident | 208.69 ms | 80.71 ms | **296.05 ms** | 389 MB |
| pread | 1472.60 ms | 74.20 ms | **1553.16 ms** | 8 MB |
| **uring** | **744.16 ms** | 75.01 ms | **825.15 ms** | 8 MB |

**结论**：

1. io_uring 在「散落小随机读」上确实有效，**4.2 倍 / 2.0 倍**两种量级
2. 但分片本身的代价更大 —— 要达到单库的召回（14 个测试词命中 10 个），
   每片要选 100 个簇（101,235 条候选），是单库 11,400 条的 **9 倍**。

| | 内存 | 召回 | 延迟 |
|---|---|---|---|
| 单库常驻 | 389 MB | 10/14 | 50 ms |
| 分片 + io_uring | 8 MB | 10/14（需 np=100） | 825 ms |

**用 16.5 倍延迟换 48 倍内存节省。**

3. 所以分片不是「优化」，是「内存约束下的架构妥协」。
   当前 53 万条默认关闭（`useShards:0`），千万级时才是唯一解。

**为什么分片需要 9 倍候选**：每片只对局部 13 万条聚类，语义空间被切碎。
query 的语义邻居被分散到多个片，每片都要展开更多簇才能覆盖到。
这是分布式检索的固有代价（Elasticsearch 的多分片同理）。

### 附：100 万条规模的历史实测

> 语料：中文维基 50 万 + 日文 12.5 万 + 英文 37.5 万 = **100 万条**，库 9.3 GB，
> IVF `K=4000`、`nprobe=50`、FP32 模型。
> 这组数据是 SQ8 方案立项的依据（点积的绝对值随 N 增长）。中日英三库后来已下线，
> 这里只保留报告。

<p align="center"><img src="docs/img/perf-flame-1m.png" width="900" alt="100 万条的分阶段耗时火焰图与并发吞吐"></p>

| topK | encode | 读候选向量 | 点积 | 取正文 | JSON | 端到端 p50 |
|---|---|---|---|---|---|---|
| 10 | 27 | 9 | 54.9 | — | — | 91.7 ms |
| 50 | 27 | 8 | 52.8 | — | — | 88.6 ms |
| 200（线上配置） | 27 | 9 | 52.3 | — | — | 92.1 ms |
| −1（返回全部候选） | 27 | 10 | 54.1 | 35.7 | 24.1 | 154.2 ms |

三个要点：

1. **点积占 58%**：扫 5 个簇约 8,850 条 × 768 维，p50 52.3 ms、p95 67.7 ms。
   这就是后来做 SQ8 的理由 —— 4 倍压缩把这步压到约 13 ms，代价是 0.0006 的量化误差。
2. **BERT 27 ms 是常数**：10 万条和 100 万条都是这个数，占端到端 29%，也是延迟的硬下限。
3. **吞吐随线程线性，延迟同步恶化**：1→8 线程 QPS 12.5 → 40.3，p95 从 218 ms 涨到 868 ms ——
   多线程共用同一个 `sqlite3*` 句柄，实际仍是串行读盘。

### 已知瓶颈（下一步）

| 阶段 | 占端到端 | 原因 | 可优化空间 |
|------|---------|------|-----------|
| BERT 编码 | 49% | FP32 模型 CPU 推理 | 换 GPU / 换小模型 / batch 推理 |
| IVF 选簇 | 38% | 8000 质心 × 768 维 = 24.6 MB，超 L3 | **把质心也量化成 SQ8**（→ 6.1 MB 可进 L3），预计压到 5 ms 以内 |

`intra_op` 与线程池的组合也扫过一轮（`threadPool×intra_op`：4×2、8×2、8×1、16×1），
QPS 差异都在 85~104 之间，当前配置（4×2）在单请求延迟上最优。

## 数据流

### 启动流程

```
main()
  ├─ Configer(confPath)            ← 读取配置文件
  ├─ mylog::init()                 ← 初始化日志
  │
  ├─ TcpServer()                   ← 创建服务器（主 EventLoop + 子 EventLoopGroup）
  ├─ threadpool::start()           ← 启动线程池
  ├─ server->start() (后台线程)     ← 启动 TCP 服务器（主 EventLoop 开始 accept）
  │   ├─ 主 EventLoop accept 新连接
  │   ├─ 轮询（Round-Robin）分配给子 EventLoop
  │   └─ 子 EventLoop 处理 IO 读写
  │
  ├─ [此时 g_serverReady=false]     ← 拒绝连接，提示"正在初始化"
  │
  ├─ SemanticIndexer::init(...)    ← 初始化 BERT 引擎 + SQLite + jieba 词典
  │   ├─ BertInferEngine(model_path, vocab_path)
  │   │   ├─ 加载 ONNX 模型到 Ort::Session
  │   │   └─ 加载 tokenizer.json 初始化 WordPieceTokenizer
  │   ├─ sqlite3_open_v2(db_path)  ← 打开/创建数据库
  │   └─ DictProducer(jiebaDictPath) ← 加载 jieba 词典（35万词条）
  │
  ├─ SemanticIndexer::size() == 0?  ← 检查是否已有数据
  │   └── 是 → buildIndex()
  │       ├─ 遍历 XML 文件
  │       ├─ stripHtml() 清理 HTML
  │       ├─ BertInferEngine::encodeSingle() → 768维向量（content）
  │       ├─ BertInferEngine::encodeSingle() → 768维向量（title）← title_embedding
  │       ├─ BEGIN TRANSACTION
  │       ├─ 逐条 INSERT INTO docs VALUES(?,?,?,?,?,?)
  │       ├─ COMMIT
  │       │
  │       ├─ (IVF 训练) ← 数据写入完成后自动训练
  │       │   ├─ 读取所有 embedding 到内存
  │       │   ├─ K = max(20, 4×√N) ← 自动选择簇数
  │       │   ├─ IVFIndex::train(data, N, K)  ← K-Means++ 训练
  │       │   ├─ UPDATE docs SET cluster_id = ?  ← 更新聚类分配
  │       │   └─ IVFIndex::save(ivfIndexPath)   ← 持久化 IVF
  │
  ├─ g_serverReady = true          ← 服务器就绪，开始处理请求
  └─ serverThread.join()
```

### 搜索流程

```
客户端输入查询
       │
       ▼
TcpServer::onMessage()
       │
       ├─ con->recvHttp()           ← 读取完整 HTTP 请求头（直到 \r\n\r\n）
       ├─ parseHttpGet()            ← 解析路径和 q 参数
       │
       ├─ g_serverReady == false?
       │      └── 是 → 返回 503 Service Unavailable
       │
       ├─ query 为空?
       │      └── 是 → 返回 API 端点帮助信息
       │
       ▼
handleHttpRequest(path, query, con)  ← 线程池异步处理
       │
       ├── path == "/search" 或 "/semantic"?
       │      └── 是 → SemanticIndexer::find()
       │                 ├── BertInferEngine::encodeSingle(query)
       │                 │     ├── WordPieceTokenizer::tokenize()
       │                 │     ├── ONNX Runtime 推理
       │                 │     └── L2 归一化 → 768维向量
       │                 │
       │                 ├── ivfTrained_ == true?       ← 判断 IVF 模式
       │                 │      │
       │                 │      ├── 是 → IVF 加速模式
       │                 │      │   ├── IVFIndex::searchCentroids(query, nprobe)
       │                 │      │   │     └── L2 距离 → partial_sort → 最近 nprobe 个簇
       │                 │      │   ├── SELECT ... WHERE cluster_id IN (c1,c2,...)
       │                 │      │   ├── for each doc:
       │                 │      │   │     score = dot(query_vec, doc_vec)
       │                 │      │   ├── sort by score DESC
       │                 │      │   └── return Top-10 JSON (裸数组)
       │                 │      │
       │                 │      └── 否 → 全表扫描降级
       │                 │          ├── SELECT ... FROM docs   ← 暴力遍历
       │                 │          ├── for each doc:
       │                 │          │     score = dot(query_vec, doc_vec)
       │                 │          ├── sort by score DESC
       │                 │          └── return Top-10 JSON (裸数组)
       │
       ├── path == "/suggest"?
       │      └── 是 → SemanticIndexer::suggest()
       │                 ├── BGE 引擎：
       │                 │   ├── BertInferEngine::encodeSingle(query) → 768维向量
       │                 │   ├── SELECT title_embedding FROM docs
       │                 │   ├── dot product → top50 → 提取词语 → 归一化
       │                 │   └── score_bge ∈ [0, 1]
       │                 ├── jieba 引擎：
       │                 │   ├── DictProducer::find(query, topK*3)
       │                 │   ├── Levenshtein 编辑距离 → 相似度
       │                 │   └── score_jieba ∈ [0, 1]
       │                 ├── 融合: final = 0.5×score_jieba + 0.5×score_bge
       │                 ├── sort by final DESC
       │                 └── return Top-10 文本数组
       │
       └── 其他路径 → 返回 JSON API 帮助信息
       │
       ▼
  buildHttpResponse(json)          ← 包装 HTTP 响应（含 Content-Length 等头）
       │
       ▼
  con->sendInLoop(httpResponse)    ← 发送 HTTP 响应
```

### 训练数据流（语料 ingestion）

下面的流程图展示了原始语料文件如何一步步变成向量数据并训练 IVF 索引的全过程：

```
XML 语料文件（RSS feed）
       │
       ▼
[ 文件扫描阶段 ]
 DirScanner::traverse(data/doc/)
       │
       ├── 遍历 data/doc/ 目录下的所有 .xml/.html 文件
       └── 生成文件路径列表 files[]
       │
       ▼
[ 解析 & 清洗阶段 ]
 stripHtml() 去除 HTML 标签
       │
       ├── 解析 XML 中的 <doc> 节点
       ├── 提取 <title>、<url>、<content> 字段
       └── tinyxml2 解析 + 正则清洗 HTML 标签
       │
       ▼
[ BERT 编码阶段 ]
 BertInferEngine::encodeSingle()
       │
       ├── WordPieceTokenizer::tokenize(text)
       │     └── "慢性病" → [CLS] 慢 性 病 [SEP]
       ├── ONNX Runtime 推理
       │     └── 输入 shape [1, realLen] token_ids → 输出 shape [1, 768]（realLen = 真实 token 数）
       ├── 取最后一层 hidden_state 的均值池化
       │     └── 768维（BERT 输出） → mean pooling 均值池化 → 768维向量
       ├── L2 归一化 → 单位向量
       │
       ├──[content 分支] → content_embedding (768维)
       └──[title 分支]   → title_embedding  (768维)
       │
       ▼
[ SQLite 写入阶段 ]
 事务批量写入（提升性能）
       │
       ├── BEGIN TRANSACTION
       ├── for each doc:
       │     INSERT INTO docs
       │       (title, url, content, embedding, title_embedding, cluster_id)
       │       VALUES (?, ?, ?, ?, ?, NULL)
       │     └── embedding / title_embedding 以 BLOB 形式存 RAW 二进制 float 数组
       ├── COMMIT
       └── 一次事务处理约 500~1000 条，避免 SQLite 频繁 fsync
       │
       ▼
[ IVF 训练阶段 ]
 数据全部写入后，自动开始 K-Means 分堆训练
       │
       ├── 从 SQLite 读取所有 embedding（SELECT embedding FROM docs）
       ├── 确定 K 值：K = max(20, 4 × √N)
       │     └── 例如 N=10000 篇文档 → K = max(20, 400) = 400 堆
       │
       ├── 1. K-Means++ 初始化
       │     ├── 第一个组长：随机选一个数据点（固定种子 seed=42）
       │     └── 后面的组长：离已选组长越远的点越容易被选中
       │
       ├── 2. 分配（E 步）
       │     ├── 每个向量跟所有组长比 L2 距离
       │     └── 归入最近的组
       │
       ├── 3. 更新（M 步）
       │     ├── 每组取所有成员坐标的平均值 → 新组长
       │     └── 如果某组没人（空组），从邻居组复制并加微小噪声
       │
       ├── 4. 迭代 2↔3 直到稳定或达到最大 50 轮
       │
       ├── 5. 构建倒排列表
       │     └── 记录每个组的成员编号
       │
       ├── 6. 回写 SQLite
       │     └── UPDATE docs SET cluster_id = ? WHERE id = ?
       │
       └── 7. 持久化 IVF 文件
             └── IVFIndex::save(ivfIndexPath)
                   ├── 二进制格式：[dim | K | ntotal | centroids | assignments]
                   └── 下次启动直接 load()，无需重新训练
       │
       ▼
[ 服务器就绪 ]
 g_serverReady = true
       └── 开始接受客户端请求
             ├── /search → IVF 加速模式
             └── /suggest → 双引擎推荐
```

**关键说明**：

- **首次启动**：如果 SQLite 是空的（`size() == 0`），会自动执行上面的完整训练流程，这个过程可能需要 1~5 分钟（取决于语料量）。
- **再次启动**：如果已有 IVF 文件，直接 `load()` 跳过训练，秒级启动。
- **增删语料**：当前设计暂不支持增量更新，如果需要添加新语料，删除 `data/` 目录下的数据库文件和 IVF 文件，重启服务即可重建。
- **数据持久化**：embedding 存入 SQLite 后，下次即使没有 IVF 文件也能全表扫描搜索（降级模式），只是速度慢一些。

---

## 技术原理

### 为什么用 BERT 替代 jieba？

| 维度 | jieba + TF-IDF（旧方案） | BERT 语义搜索（新方案） |
|------|------------------------|----------------------|
| **匹配方式** | 关键词字面匹配 | 语义空间向量匹配 |
| **同义词处理** | "电脑"搜不到"计算机" | "电脑"和"计算机"向量距离很近 |
| **上下文理解** | 不支持（每个词独立统计） | 支持（Transformer 双向注意力） |
| **预处理复杂度** | 加载 5+ 个词典文件 → 分词 → 去停用词 → TF-IDF | 直接输入原始文本 |
| **向量维度** | 稀疏（词典大小，数万维） | 稠密（固定 768 维） |
| **检索方式** | 倒排索引 + 集合交集 | 向量点积 + 排序 |

### 为什么用 SQLite 替代文件 I/O？

| 维度 | 旧方案（newripepage.dat） | 新方案（SQLite） |
|------|-------------------------|-----------------|
| **写操作** | `open + lseek + write` 手动管理偏移 | `INSERT INTO docs VALUES(...)` |
| **读操作** | `open + lseek + read` 按偏移量读取 | `SELECT * FROM docs` |
| **并发安全** | 无保障 | ACID 事务隔离 |
| **崩溃恢复** | 文件可能损坏 | WAL 模式 + 原子提交 |
| **元数据** | 无，偏移量需额外记录 | `PRIMARY KEY, COUNT(*), ...` |
| **扩展性** | 新增字段需重写文件格式 | `ALTER TABLE ADD COLUMN` |

### 向量检索的数学原理

1. **BERT 编码器**：将变长文本映射到固定 768 维浮点数向量空间
2. **L2 归一化**：`v = v / ||v||`，使每个向量的欧几里得长度为 1
3. **点积 = 余弦相似度**：当 `||A|| = ||B|| = 1` 时：
   - `cos(θ) = (A·B) / (||A||·||B||) = A·B`
   - 即点积直接等于余弦相似度，无需额外除法
4. **排序**：对所有文档计算 `score = query_emb · doc_emb`，取 TopK 最大值

### IVF + K-Means 分堆搜索（近似最近邻）

搜文章的时候，如果一篇篇比过去，文章越多越慢。

换个思路：**先把文章分成几堆，搜的时候只看最近的几堆**。

**打个比方**：
> 图书馆有一万本书，你想找跟某本书类似的。
> 笨办法：一本本翻，跟所有书都对比一遍。
> IVF 的办法：先把书按内容分到 100 个书架上，搜的时候先看哪个书架最接近你的书，然后只翻这个书架上的书。

**K-Means 分堆的步骤**：

```
输入：一万篇文章的向量，想分成 K 堆，最多调 50 轮
输出：每堆有个"组长"坐标，每篇文章记下属于哪堆

┌────────────────────────────────────────────┐
│ ① 选组长（初始化）                          │
│    - 固定随机种子 42，保证每次分堆结果一样     │
│    - 第一个组长随便挑                        │
│    - 后面的组长尽量挑离已有组长远的            │
│      （这样各堆不会挤在一起）                  │
├────────────────────────────────────────────┤
│ ② 反复调整（最多 50 轮）：                   │
│    a) 分派：每篇文章去找离它最近的组长         │
│       如果某堆没人了 → 从隔壁复制一个加点抖动   │
│    b) 更新：每堆算个新组长（组内文章的平均位置） │
│    c) 检查：如果没人换组了 → 提前结束           │
├────────────────────────────────────────────┤
│ ③ 建目录：记下每篇文章属于哪堆                │
└────────────────────────────────────────────┘
```

**nprobe 搜索过程**：

```
查询词 → 转成向量
      │
      ├── 算向量跟 K 个组长的距离
      ├── 挑最近的 nprobe 个组（默认 5 个）
      │
      ▼
┌────────────────────────────────────────┐
│  只看这 5 个组里的文章                  │
│  看的文章数 ≈ 总数 × 5 / K             │
│  （原来看 10000 篇 → 现在看 ~500 篇）   │
└────────────────────────────────────────┘
      │
      ├── 对这些文章算精确的相似度排序
      └── 返回前 10 条结果

性能对比（一万篇文章，分 100 堆，搜 5 个堆）：
  - 原来：算 10000 次
  - IVF：算 100 次（找堆）+ 500 次（堆里算分）= 600 次
  - 快了大概 16 倍！
```

**重要参数**：

| 参数 | 默认值 | 大白话 |
|------|--------|--------|
| K（堆数） | max(20, 4×√文章数) | 文章越多堆越多，但不能超过总数一半 |
| nprobe | 5 | 搜的时候看几个堆，越多越准但越慢 |
| maxIter | 50 | 最多调几轮，够了就停 |

---

## 许可证

本项目基于 MIT 许可证开源。
