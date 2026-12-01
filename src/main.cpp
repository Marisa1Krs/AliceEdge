#include <iostream>
#include <fstream>
#include <cstdlib>
#include <string>
#include <vector>
#include <thread>
#include <filesystem>
#include "json.hpp"
#include "mylog.h"
#include "Configer.h"
#include "SemanticIndexer.h"
#include "InetAddress.h"
#include "Socket.h"
#include "Acceptor.h"
#include "SockIO.h"
#include "EventLoop.h"
#include "EventLoopGroup.h"
#include "TcpServer.h"
#include "threadpool.h"
#include "Task.h"

TcpServer *server = nullptr;
threadpool *tpool = nullptr;

// 服务器就绪标志：构建语义索引期间为 false，完成后设为 true
// 在构建索引期间，客户端连接将被拒绝并收到提示
volatile bool g_serverReady = false;

// 缓存的静态 HTML 页面内容（启动时从文件加载）
string g_staticHtmlContent;

// 静态图片目录（HTML 同级的 img/），启动时由 htmlPagePath 推导
// 页面里写的是相对路径 <img src="img/marisa-mascot.png">，浏览器会请求 /img/marisa-mascot.png
string g_staticImgDir;

// 语义搜索默认返回条数，启动时从 config/serch.conf 的 searchTopK 读取
//   N > 0  : 返回前 N 条（默认 200，检索结果要够多才方便客户端二次排序/分页）
//   -1     : 返回全部候选（响应体会到 185~357 KB）
// 客户端可以用 URL 参数 ?topk=N 覆盖单次请求
int g_searchTopK = 200;

namespace fs = std::filesystem;
using std::cout;
using std::endl;
using std::string;
using std::vector;
using json = nlohmann::json;

vector<string> splitBySpace(const std::string &input)
{
    vector<string> result;
    string current;

    for (char c : input)
    {
        if (c == ' ')
        {
            if (!current.empty())
            {
                result.push_back(current);
                current.clear();
            }
        }
        else
        {
            current += c;
        }
    }

    if (!current.empty())
    {
        result.push_back(current);
    }

    return result;
}

// ============================================================
// HTTP 协议辅助函数
// ============================================================

// 简易 URL 解码：将 %XX 替换为字符
string urlDecode(const string& input) {
    string result;
    for (size_t i = 0; i < input.size(); ++i) {
        if (input[i] == '%' && i + 2 < input.size()) {
            char hex[3] = {input[i+1], input[i+2], '\0'};
            char* end;
            long code = strtol(hex, &end, 16);
            if (*end == '\0') {
                result += static_cast<char>(code);
                i += 2;
                continue;
            }
        } else if (input[i] == '+') {
            result += ' ';
            continue;
        }
        result += input[i];
    }
    return result;
}

// 解析 HTTP GET 请求，提取路径和查询参数 q
// 输入格式: "GET /search?q=keyword HTTP/1.1\r\n..."
/**
 * @brief 解析 HTTP GET 请求行，取出路径、关键词、返回条数
 *
 * @param request  原始 HTTP 请求文本
 * @param path      [输出] 请求路径，如 /search
 * @param query     [输出] 关键词（q / query / keywords 三种写法都认）
 * @param topK      [输入输出] 进来时是配置里的默认值；如果 URL 带了 topk / limit 就覆盖它
 */
void parseHttpGet(const string& request, string& path, string& query, int& topK) {
    size_t lineEnd = request.find("\r\n");
    if (lineEnd == string::npos) {
        path = "/"; query = "";
        return;
    }
    string reqLine = request.substr(0, lineEnd);

    size_t firstSpace = reqLine.find(' ');
    if (firstSpace == string::npos) { path = "/"; query = ""; return; }
    size_t secondSpace = reqLine.find(' ', firstSpace + 1);
    if (secondSpace == string::npos) { path = "/"; query = ""; return; }

    string uri = reqLine.substr(firstSpace + 1, secondSpace - firstSpace - 1);

    size_t qmark = uri.find('?');
    if (qmark != string::npos) {
        path = uri.substr(0, qmark);
        string queryStr = uri.substr(qmark + 1);
        size_t pos = 0;
        while (pos < queryStr.size()) {
            size_t amp = queryStr.find('&', pos);
            string pair = queryStr.substr(pos, amp == string::npos ? string::npos : amp - pos);
            size_t eq = pair.find('=');
            if (eq != string::npos) {
                string key = pair.substr(0, eq);
                string val = pair.substr(eq + 1);
                // 关键词：支持 q / query / keywords 三种写法，只取第一次出现的
                if ((key == "q" || key == "query" || key == "keywords") && query.empty()) {
                    query = urlDecode(val);
                } else if (key == "topk" || key == "topK" || key == "limit") {
                    // 返回条数：只接受「正整数 N」或「-1 表示全部」
                    //   0、小于 -1 的值、非数字都忽略（沿用配置里的默认值）
                    //   上限 10000，避免 ?topk=99999999 把响应体和服务一起撑爆
                    char* endPtr = NULL;
                    long parsed = std::strtol(val.c_str(), &endPtr, 10);
                    if (endPtr != NULL && *endPtr == '\0' &&
                        (parsed > 0 || parsed == -1) && parsed <= 10000) {
                        topK = static_cast<int>(parsed);
                    }
                }
            }
            if (amp == string::npos) break;
            pos = amp + 1;
        }
    } else {
        path = uri;
    }
}

// 构建 HTTP 响应字符串
string buildHttpResponse(const json& body, int statusCode = 200, const string& statusText = "OK") {
    string bodyStr = body.dump();
    string response = "HTTP/1.1 " + std::to_string(statusCode) + " " + statusText + "\r\n"
                      "Content-Type: application/json; charset=utf-8\r\n"
                      "Content-Length: " + std::to_string(bodyStr.size()) + "\r\n"
                      "Connection: keep-alive\r\n"
                      "Access-Control-Allow-Origin: *\r\n"
                      "\r\n" +
                      bodyStr;
    return response;
}

// 构建 HTTP 响应（支持任意 Content-Type，用于返回 HTML 等非 JSON 内容）
string buildHttpResponse(const string& body, const string& contentType, int statusCode, const string& statusText) {
    string response = "HTTP/1.1 " + std::to_string(statusCode) + " " + statusText + "\r\n"
                      "Content-Type: " + contentType + "\r\n"
                      "Content-Length: " + std::to_string(body.size()) + "\r\n"
                      "Connection: keep-alive\r\n"
                      "Access-Control-Allow-Origin: *\r\n"
                      "\r\n" +
                      body;
    return response;
}

// ============================================================
// 静态图片：GET /img/<文件名> → cli/html/img/<文件名>
// ============================================================
// 为什么把图从 HTML 里拆出来：
//   三张图（favicon 210 KB + 立绘 634 KB + 头像 136 KB）base64 内嵌后 cli.html 有 1.3 MB，
//   每次打开页面都要重传这 1 MB，改一行样式也跟着重传；拆成文件后 HTML 只有 25 KB，
//   图片还能被浏览器缓存（Cache-Control），换图也不用动 HTML。
//
// 为什么只放行图片后缀 + 拒绝路径分隔符：
//   这个接口的唯一职责是给页面供图。白名单之外的扩展名、带 / 或 .. 的文件名一律 404，
//   免得它变成一个能读任意文件的下载器。

// 取文件名的扩展名（小写），用于查 Content-Type
static string extensionOf(const string& name)
{
    size_t dot = name.find_last_of('.');
    if (dot == string::npos || dot + 1 >= name.size()) {
        return "";
    }
    string ext = name.substr(dot + 1);
    for (size_t i = 0; i < ext.size(); ++i) {
        if (ext[i] >= 'A' && ext[i] <= 'Z') {
            ext[i] = static_cast<char>(ext[i] - 'A' + 'a');
        }
    }
    return ext;
}

// 扩展名 → Content-Type；不是图片就返回空串（调用方据此回 404）
static string contentTypeOfImage(const string& name)
{
    string ext = extensionOf(name);
    if (ext == "png")  return "image/png";
    if (ext == "jpg" || ext == "jpeg") return "image/jpeg";
    if (ext == "webp") return "image/webp";
    if (ext == "svg")  return "image/svg+xml";
    if (ext == "gif")  return "image/gif";
    if (ext == "ico")  return "image/x-icon";
    return "";
}

// 文件名是否「干净」：非空、不含目录分隔符、不以点开头、不含 ..
static bool isPlainFileName(const string& name)
{
    if (name.empty() || name.size() > 128) {
        return false;
    }
    if (name[0] == '.') {
        return false;
    }
    if (name.find('/') != string::npos || name.find('\\') != string::npos) {
        return false;
    }
    if (name.find("..") != string::npos) {
        return false;
    }
    return true;
}

// 处理 /img/ 开头的请求
static void serveStaticImage(const string& path, shared_ptr<TcpConnetion> con)
{
    string name = path.substr(5);           // 去掉前缀 "/img/"
    size_t mark = name.find('?');            // 允许 img/logo.png?v=2 这类缓存戳
    if (mark != string::npos) {
        name = name.substr(0, mark);
    }

    string contentType = contentTypeOfImage(name);
    if (g_staticImgDir.empty() || !isPlainFileName(name) || contentType.empty()) {
        json errJson;
        errJson["error"] = "图片不存在";
        con->sendInLoop(buildHttpResponse(errJson, 404, "Not Found"));
        return;
    }

    string fullPath = g_staticImgDir + "/" + name;
    std::ifstream ifs(fullPath.c_str(), std::ios::binary);
    if (!ifs) {
        LOG_WARN("静态图片不存在: %s", fullPath.c_str());
        json errJson;
        errJson["error"] = "图片不存在";
        con->sendInLoop(buildHttpResponse(errJson, 404, "Not Found"));
        return;
    }
    string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

    // 缓存一天：图片是构建期就定死的资源，文件名不变内容就不变
    string response = "HTTP/1.1 200 OK\r\n"
                      "Content-Type: " + contentType + "\r\n"
                      "Content-Length: " + std::to_string(body.size()) + "\r\n"
                      "Cache-Control: public, max-age=86400\r\n"
                      "Connection: keep-alive\r\n"
                      "Access-Control-Allow-Origin: *\r\n"
                      "\r\n" +
                      body;
    con->sendInLoop(response);
}

// ============================================================
// HTTP 请求处理函数：使用语义搜索替代倒排索引
// ============================================================
void handleHttpRequest(const string& path, const string& query, int topK,
                       shared_ptr<TcpConnetion> con)
{
    LOG_INFO("HTTP path=%s, query=%s, topk=%d", path.c_str(), query.c_str(), topK);
    json msgJson;

    if (path == "/search" || path == "/semantic") {
        // 语义搜索（BERT 向量检索）
        if (!query.empty()) {
            // 返回条数由 topK 决定，来源有两个（后者优先）：
            //   1) 配置文件 searchTopK（默认 200）
            //   2) URL 参数 ?topk=N（N 为正数，或 -1 表示返回全部候选）
            //
            // 为什么不写死数字：写死 10 会让调用方拿不到更多结果；
            // 写死 -1 又会一次搬 600~1200 条正文（响应体 185~357 KB，phase2 多花 14 ms）。
            msgJson = SemanticIndexer::getPtr()->find(query, topK);
        } else {
            msgJson["error"] = "请提供搜索关键词，例如 GET /search?q=关键词";
        }
    } else if (path == "/suggest") {
        // 词语推荐 — jieba(50%) + BGE(50%) 综合评分
        if (!query.empty()) {
            msgJson = SemanticIndexer::getPtr()->suggest(query);
        } else {
            msgJson["error"] = "请提供关键词，例如 GET /suggest?q=搜索";
        }
    } else {
        // 根路径或未知路径，返回 API 使用帮助
        json endpoints = json::array();
        json ep1, ep2, ep3;
        ep1["path"] = "/search?q=关键词";
        ep1["description"] = "语义搜索（BERT 引擎 + jieba 降准匹配）";
        ep2["path"] = "/semantic?q=关键词";
        ep2["description"] = "同上，语义搜索";
        ep3["path"] = "/suggest?q=关键词";
        ep3["description"] = "词语推荐 — jieba(50%) + BGE(50%) 综合评分";
        endpoints.push_back(ep1);
        endpoints.push_back(ep2);
        endpoints.push_back(ep3);
        msgJson["usage"] = "搜索引擎 HTTP API — BERT 语义搜索 + jieba 降准匹配";
        msgJson["note"] = "双引擎架构：jieba 编辑距离(50%) + BGE 语义向量(50%)";
        msgJson["endpoints"] = endpoints;
    }

    string httpResp = buildHttpResponse(msgJson);
    con->sendInLoop(httpResp);
}

void onNewConnet(const shared_ptr<TcpConnetion> &con)
{
    cout << "新链接到来 " << con->getFd() << endl;
}

void onMessage(const shared_ptr<TcpConnetion> &con)
{
    string httpReq = con->recvHttp();

    string path, query;
    // 先放配置里的默认条数，parseHttpGet 若在 URL 里看到 ?topk= 会覆盖它
    int topK = g_searchTopK;
    parseHttpGet(httpReq, path, query, topK);

    // 静态图片 → cli/html/img/（页面里的 <img src="img/xxx.png"> 落到这里）
    // 放在「索引是否就绪」判断之前：图片与语义索引无关，服务器初始化期间也该给图
    if (path.rfind("/img/", 0) == 0) {
        serveStaticImage(path, con);
        return;
    }

    // 根路径 → 返回静态 HTML 页面（即使索引未就绪也可访问前端界面）
    if (path == "/" || path.empty()) {
        if (!g_staticHtmlContent.empty()) {
            string response = buildHttpResponse(g_staticHtmlContent, "text/html; charset=utf-8", 200, "OK");
            con->sendInLoop(response);
        } else {
            json errJson;
            errJson["error"] = "静态页面未加载，请检查 cli/html/cli.html 文件";
            con->sendInLoop(buildHttpResponse(errJson, 500, "Internal Server Error"));
        }
        return;
    }

    // 服务器正在构建语义索引，拒绝处理请求
    if (!g_serverReady) {
        json errJson;
        errJson["error"] = "服务器正在初始化语义索引（BERT 编码中），请稍后再试";
        errJson["status"] = "initializing";
        con->sendInLoop(buildHttpResponse(errJson, 503, "Service Unavailable"));
        LOG_WARN("拒绝请求：服务器正在初始化语义索引");
        return;
    }

    // 无查询参数时返回 API 帮助信息
    if (query.empty()) {
        json helpJson;
        json endpoints = json::array();
        json ep1, ep2;
        ep1["path"] = "/search?q=关键词";
        ep1["description"] = "语义搜索（BERT 模型）";
        ep2["path"] = "/semantic?q=关键词";
        ep2["description"] = "同上，语义搜索";
        endpoints.push_back(ep1);
        endpoints.push_back(ep2);
        helpJson["usage"] = "搜索引擎 HTTP API — 基于 BERT 语义搜索";
        helpJson["note"] = "已移除 jieba 分词、倒排索引、词典构建";
        helpJson["endpoints"] = endpoints;
        con->sendInLoop(buildHttpResponse(helpJson));
        return;
    }

    // 提交任务到线程池处理
    Task *t = new Task();
    t->setTask(std::bind(&handleHttpRequest, path, query, topK, con));
    tpool->addTask(t);
}

void onClose(const shared_ptr<TcpConnetion> &con)
{
    cout << "链接已经关闭" << endl;
}

// ============================================================
// 启动参数处理的小工具
// ============================================================

/**
 * @brief 判断一个文件是否能打开（用来探测"配置文件是否存在"）
 *
 * 为什么不用 std::filesystem：这个判断只需要"能不能打开"，
 * 用 ifstream 一行就够，不引入额外依赖，也不会因为权限问题误判。
 */
static bool fileCanOpen(const string& path)
{
    if (path.empty()) {
        return false;
    }
    std::ifstream probe(path.c_str());
    return probe.is_open();
}

/**
 * @brief 取出一个路径里"目录"的部分
 *
 * 例如 "./build/server"        → "./build"
 *      "/opt/app/build/server"  → "/opt/app/build"
 *      "server"（没有斜杠）      → "."
 */
static string dirnameOf(const string& path)
{
    size_t pos = path.find_last_of('/');
    if (pos == string::npos) {
        return ".";
    }
    if (pos == 0) {
        return "/";
    }
    return path.substr(0, pos);
}

/**
 * @brief 依次尝试若干候选路径，返回第一个能打开的配置文件路径
 *
 * 为什么需要它：
 *   旧代码把配置路径写死成 "config/serch.conf"，这是一个"相对当前工作目录"的路径。
 *   于是出现很别扭的现象：
 *     - 在仓库根目录运行 ./build/server            → 正常
 *     - 进入 build/ 目录运行 ./server              → 报"无法打开配置文件"，然后崩溃
 *   这不是使用者的错，是程序对"工作目录"太敏感。这里改成按顺序找，任何一种常见启动方式都能跑。
 *
 * 查找顺序（越靠前优先级越高）：
 *   1. 命令行显式指定的路径（argc >= 2 时的 argv[1]）
 *   2. 当前目录下的 config/serch.conf              ← 在仓库根目录运行
 *   3. 当前目录上一级的 config/serch.conf           ← 在 build/ 或 build_bench/ 目录运行
 *   4. 可执行文件所在目录的上一级 config/serch.conf  ← 在任何目录用绝对路径启动
 *
 * @return 可用的配置路径；都找不到时返回空字符串
 */
static string findConfigFile(int argc, char* argv[])
{
    // 第 1 优先：命令行指定的路径，使用者说了算
    if (argc >= 2) {
        return argv[1];
    }

    // 第 2、3 优先：相对当前工作目录的常见位置
    vector<string> candidates;
    candidates.push_back("config/serch.conf");
    candidates.push_back("../config/serch.conf");

    // 第 4 优先：从可执行文件的位置往上找（用 ./build/server 启动时命中）
    if (argc >= 1 && argv[0] != NULL) {
        string exeDir = dirnameOf(argv[0]);
        candidates.push_back(exeDir + "/../config/serch.conf");
    }

    for (size_t i = 0; i < candidates.size(); ++i) {
        if (fileCanOpen(candidates[i])) {
            return candidates[i];
        }
    }

    return "";
}

/**
 * @brief 把字符串转成整数；失败时返回默认值，绝不抛异常
 *
 * 旧代码直接写 std::stoi(cfg["logBufferSize"])。一旦配置里少了这个键，
 * cfg["..."] 返回空字符串，stoi("") 会抛 std::invalid_argument，
 * 进程当场被打死，屏幕上只有一句：
 *     terminate called after throwing an instance of 'std::invalid_argument'
 *     what():  stoi
 * 完全看不出是哪个配置项、什么问题。这里换成"打印清楚 + 用默认值继续"。
 *
 * @param text     配置里读到的字符串
 * @param fallback 解析失败时使用的默认值
 * @param keyName 配置项名字（只用于打印报错）
 */
static int toIntOrDefault(const string& text, int fallback, const char* keyName)
{
    if (text.empty()) {
        std::cerr << "[配置] 缺少配置项 " << keyName
                  << "，先使用默认值 " << fallback << std::endl;
        return fallback;
    }

    try {
        return std::stoi(text);
    } catch (const std::exception& e) {
        std::cerr << "[配置] 配置项 " << keyName << " 的值 \"" << text
                  << "\" 不是合法整数，先使用默认值 " << fallback << std::endl;
        return fallback;
    }
}

int main(int argc, char* argv[])
{
    // ============================================================
    // 第 1 步：定位配置文件
    // ============================================================
    string confPath = findConfigFile(argc, argv);
    if (confPath.empty()) {
        std::cerr << "[启动失败] 找不到配置文件 config/serch.conf" << std::endl;
        std::cerr << "  已尝试以下位置：" << std::endl;
        std::cerr << "    1. 命令行参数（本次没有提供）" << std::endl;
        std::cerr << "    2. ./config/serch.conf" << std::endl;
        std::cerr << "    3. ../config/serch.conf" << std::endl;
        std::cerr << "    4. <可执行文件所在目录>/../config/serch.conf" << std::endl;
        std::cerr << "  解决办法（任选一个）：" << std::endl;
        std::cerr << "    a) 先切到仓库根目录（含 config/ 的那一层）再启动：" << std::endl;
        std::cerr << "       cd <仓库根目录> && ./build/server" << std::endl;
        std::cerr << "    b) 直接给出配置文件的绝对路径：" << std::endl;
        std::cerr << "       ./server <仓库根目录>/config/serch.conf" << std::endl;
        std::cerr << "  当前工作目录：" << fs::current_path().string() << std::endl;
        return 1;
    }

    // 解析项目根目录：从配置文件路径反推
    // 约定：配置文件位于 {projectRoot}/config/serch.conf
    // 所以 projectRoot = 配置文件的绝对路径 的父目录 的父目录
    //
    // 这里用 weakly_canonical 把 "./"、"../" 这类相对片段化简掉：
    //   不化简：<仓库根>/build/../config/serch.conf
    //   化简后：<仓库根>/config/serch.conf
    // 化简之后，由配置推导出来的其他路径（log/model/db）也都是干净的绝对路径。
    fs::path configAbsPath = fs::weakly_canonical(fs::absolute(confPath));
    string projectRoot = configAbsPath.parent_path().parent_path().string();

    Configer con(confPath);
    auto& cfg = con.getConfigMap();

    // ============================================================
    // 第 2 步：初始化日志（必须早于任何 LOG_*）
    // ============================================================
    // 注意：mylog::getPtr() 在未初始化时会直接 abort()，
    // 所以 mylog::init() 一定要放在第一条 LOG_INFO 之前。
    {
        string logPathAbs = cfg["logPath"];
        if (!logPathAbs.empty() && logPathAbs[0] != '/') {
            logPathAbs = projectRoot + "/" + logPathAbs;
        }
        int logBufSize = toIntOrDefault(cfg["logBufferSize"], 4096, "logBufferSize");
        int logLevel   = toIntOrDefault(cfg["logLevel"], 1, "logLevel");
        mylog::init(logPathAbs, logBufSize, static_cast<LogLevel>(logLevel));
    }
    LOG_INFO("配置文件: %s", configAbsPath.c_str());
    LOG_INFO("项目根目录: %s", projectRoot.c_str());

    // 将所有已知路径配置项从相对路径转为基于项目根目录的绝对路径
    // 这样后续所有模块（如 SemanticIndexer）从 config map 读取时自动得到绝对路径
    vector<string> pathKeys = {
        "xmlPath", "modelPath", "vocabPath", "sqliteDbPath",
        "ivfIndexPath", "jiebaDictPath", "logPath", "htmlPagePath"
    };
    for (const auto& key : pathKeys) {
        auto it = cfg.find(key);
        if (it != cfg.end() && !it->second.empty() && it->second[0] != '/') {
            it->second = projectRoot + "/" + it->second;
            LOG_INFO("配置路径 [%s] → %s", key.c_str(), it->second.c_str());
        }
    }

    // ============================================================
    // 第 3 步：检查必需配置项，缺了就明确报错退出
    // ============================================================
    // 为什么要有这一步：
    //   配置文件写错（少一行、拼错键名、整个文件找不到）时，旧代码的表现是
    //   继续往下跑，然后在某个 std::stoi("") 或空路径上崩掉，
    //   报错信息与真正的原因毫无关系，非常难查。
    //   这里提前把"必需项"逐个核对一遍，缺哪个就说哪个。
    {
        vector<string> requiredKeys = { "modelPath", "vocabPath", "sqliteDbPath" };
        bool configOk = true;

        for (size_t i = 0; i < requiredKeys.size(); ++i) {
            string key = requiredKeys[i];
            if (cfg[key].empty()) {
                std::cerr << "[配置] 缺少必需配置项: " << key << std::endl;
                configOk = false;
            }
        }

        if (!configOk) {
            std::cerr << "[启动失败] 配置文件不完整：" << configAbsPath.string() << std::endl;
            std::cerr << "  请对照 config/serch.conf 补齐上面列出的配置项后重试。" << std::endl;
            return 1;
        }
    }


    // 加载静态 HTML 页面到内存缓存
    string htmlPath = cfg["htmlPagePath"];
    if (htmlPath.empty()) {
        htmlPath = projectRoot + "/cli/html/cli.html";
    }
    std::ifstream ifs(htmlPath);
    if (ifs) {
        g_staticHtmlContent.assign(
            (std::istreambuf_iterator<char>(ifs)),
            std::istreambuf_iterator<char>()
        );
        LOG_INFO("静态页面已加载: %s (%zu bytes)", htmlPath.c_str(), g_staticHtmlContent.size());
    } else {
        LOG_WARN("静态页面文件不存在: %s，根路径将返回 500 错误", htmlPath.c_str());
    }

    // 图片目录 = HTML 所在目录下的 img/
    g_staticImgDir = dirnameOf(htmlPath) + "/img";
    LOG_INFO("静态图片目录: %s", g_staticImgDir.c_str());

    // ============================================================
    // 语义搜索的默认返回条数（可被 URL 参数 ?topk=N 覆盖）
    // ============================================================
    // 配置项 searchTopK：正整数 N 表示返回前 N 条，-1 表示返回全部候选。
    // 默认 200 —— 检索场景下客户端通常还要做二次过滤/分页，给少了不够用。
    // 值不合法（0、小于 -1、非数字）就回落到 200，并在控制台提示一句。
    g_searchTopK = toIntOrDefault(cfg["searchTopK"], 200, "searchTopK");
    if (g_searchTopK == 0 || g_searchTopK < -1) {
        std::cerr << "[配置] searchTopK 的值 " << g_searchTopK
                  << " 不合法（应为正整数或 -1），改用 200" << std::endl;
        g_searchTopK = 200;
    }
    LOG_INFO("语义搜索默认返回条数 searchTopK=%d（客户端可用 ?topk=N 覆盖）", g_searchTopK);

    // ============================================================
    // 第一阶段：启动 TCP 服务器和线程池
    // ============================================================
    string serverIp = cfg["serverIp"];
    string serverPort = cfg["serverPort"];
    int subLoopCount = toIntOrDefault(cfg["subEventLoopCount"], 4, "subEventLoopCount");

    server = new TcpServer(serverIp, serverPort, subLoopCount);

    int threadCount = toIntOrDefault(cfg["threadPoolThreadCount"], 4, "threadPoolThreadCount");
    int queueSize = toIntOrDefault(cfg["threadPoolQueueSize"], 64, "threadPoolQueueSize");
    tpool = new threadpool(threadCount, queueSize);

    server->setCallBack(onNewConnet, onMessage, onClose);
    tpool->start();

    // 在后台线程中启动 TcpServer
    std::thread serverThread([]() {
        LOG_INFO("TCP 服务器已启动，主 EventLoop 监听新连接（语义索引构建中...）");
        server->start();
    });


    // 新逻辑：
    //   1. 初始化 SemanticIndexer（打开 SQLite 数据库）
    //   2. 如果数据库为空，解析 XML → BERT 编码 → 写入 SQLite
    //   3. 如果已有数据，跳过构建（程序重启后直接使用已有索引）
    // ============================================================
    LOG_INFO("开始初始化语义搜索引擎...");

    string modelPath = cfg["modelPath"];
    string vocabPath = cfg["vocabPath"];
    SemanticIndexer::init(modelPath, vocabPath, con);

    // 检查是否需要构建索引
    if (SemanticIndexer::getPtr()->size() == 0) {
        LOG_INFO("SQLite 数据库为空，开始构建语义索引...");
        SemanticIndexer::getPtr()->buildIndex();
        LOG_INFO("语义索引构建完成");
    } else {
        LOG_INFO("SQLite 数据库已有 %zu 篇文档，跳过索引构建", SemanticIndexer::getPtr()->size());
    }

    // ============================================================
    // 第三阶段：索引构建完成，允许处理客户端请求
    // ============================================================
    g_serverReady = true;
    LOG_INFO("语义索引已就绪，服务器开始处理客户端请求");

    // 主线程等待服务器线程结束
    serverThread.join();
    return 0;
}
