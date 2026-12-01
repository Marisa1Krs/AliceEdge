# 指定CMake的最低版本要求
cmake_minimum_required(VERSION 3.10)
# 必须放在 project() 之前或之后，指定默认构建类型为 Debug
# 【2026-12 修改】原来这里是 set(CMAKE_BUILD_TYPE Debug ... FORCE)
#   FORCE 的意思是「无视命令行传入的值」，所以 -DCMAKE_BUILD_TYPE=Release 也没用，
#   整个项目一直按 Debug（只有 -g，一个 -O 都没有）在跑。
#   现在改成：默认 Release，但允许命令行覆盖（去掉 FORCE）。
#   实测影响：SQ8 粗排扫 875 万次乘加，Debug 要 32 ms，Release+AVX2 后降到几毫秒。
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type: Debug / Release")
endif()
# 强制添加调试信息（即使不小心切换到 Release 也生效）
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g")

# Release 下开启向量化：这台 CPU 支持 AVX2，但编译器默认不会用
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    add_compile_options(-O3 -march=native -funroll-loops -DNDEBUG)
endif()
set(CMAKE_C_FLAGS_DEBUG "${CMAKE_C_FLAGS_DEBUG} -g")
# 项目名称
project(ServerProject)

# 设置C++标准（ONNX Runtime 1.25.1 要求 C++17）
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

# 指定头文件目录
# 所有第三方库头文件统一放在 include/ 下
#   include/              — 项目头文件
#   include/json         — nlohmann/json
#   include/cppjieba     — cppjieba 中文分词（用于 DictProducer 编辑距离匹配）
#   include/limonp       — cppjieba 依赖的基础工具库
include_directories(
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/include/json
    ${PROJECT_SOURCE_DIR}/include/cppjieba
    ${PROJECT_SOURCE_DIR}/include/limonp
    ${PROJECT_SOURCE_DIR}/model/onnxruntime_lib/include  # ONNX Runtime C API
)

# 显式列出所有需要编译的源文件
# 【变更说明】已改为显式列表，替代原来的 aux_source_directory
# 以下文件属于旧版（TF-IDF + 倒排索引）实现，已从构建中移除：
#   - PageLibPreprocessor.cpp（旧版 TF-IDF 倒排索引构建，已被 BGE 向量检索替代）
#   - SplitTool.cpp（旧版分词包装器，现在分词走 WordPieceTokenizer）
#   - WebPage.cpp（旧版网页结构体，依赖旧分词）
#
# 注意：jieba 并没有被移除。DictProducer.cpp 仍然在下面的 SRCS 里，
#   /suggest 的「jieba 编辑距离」评分占 50% 权重，一直在用它。
#   启动日志里能看到 "DictProducer 词典加载完成, 共 348818 个词条"。
set(SRCS
    ${PROJECT_SOURCE_DIR}/src/Acceptor.cpp
    ${PROJECT_SOURCE_DIR}/src/Configer.cpp
    ${PROJECT_SOURCE_DIR}/src/DictProducer.cpp       # jieba 词典加载 + 编辑距离匹配（降准匹配层）
    ${PROJECT_SOURCE_DIR}/src/DirScanner.cpp
    ${PROJECT_SOURCE_DIR}/src/EventLoop.cpp
    ${PROJECT_SOURCE_DIR}/src/EventLoopGroup.cpp
    ${PROJECT_SOURCE_DIR}/src/FileProcessor.cpp
    ${PROJECT_SOURCE_DIR}/src/InetAddress.cpp
    ${PROJECT_SOURCE_DIR}/src/InferEngine.cpp        # BERT 推理引擎
    ${PROJECT_SOURCE_DIR}/src/IVFIndex.cpp            # IVF K-Means 聚类索引（ANN 加速）
    ${PROJECT_SOURCE_DIR}/src/main.cpp
    ${PROJECT_SOURCE_DIR}/src/mylog.cpp
    ${PROJECT_SOURCE_DIR}/src/PageLib.cpp
    ${PROJECT_SOURCE_DIR}/src/SemanticIndexer.cpp    # 语义搜索引擎（含 jieba+BGE 融合 suggest）
    ${PROJECT_SOURCE_DIR}/src/Socket.cpp
    ${PROJECT_SOURCE_DIR}/src/SockIO.cpp
    ${PROJECT_SOURCE_DIR}/src/Task.cpp
    ${PROJECT_SOURCE_DIR}/src/taskQueue.cpp
    ${PROJECT_SOURCE_DIR}/src/TcpConnetion.cpp
    ${PROJECT_SOURCE_DIR}/src/TcpServer.cpp
    ${PROJECT_SOURCE_DIR}/src/threadpool.cpp
)

# 生成可执行程序，名为server
add_executable(server ${SRCS})

# 链接库
# 【变更说明】
# 已添加 sqlite3（替代 newripepage.dat 文件存储）
# 原代码使用 ::write/lseek/read 操作原始文件，现使用 SQLite 的 C API
target_link_libraries(server PRIVATE
    tinyxml2
    onnxruntime        # ONNX Runtime 推理引擎（位于 model/onnxruntime_lib/lib/libonnxruntime.so）
    icuuc              # ICU Unicode 支持（WordPieceTokenizer 需要）
    sqlite3            # SQLite 嵌入式数据库（替代文件 I/O）
)

# 指定 ONNX Runtime 和 SQLite 库文件搜索路径
target_link_directories(server PRIVATE
    ${PROJECT_SOURCE_DIR}/model/onnxruntime_lib/lib
)

# 设置运行时动态库搜索路径
set_target_properties(server PROPERTIES
    INSTALL_RPATH "${PROJECT_SOURCE_DIR}/model/onnxruntime_lib/lib"
    BUILD_RPATH "${PROJECT_SOURCE_DIR}/model/onnxruntime_lib/lib"
)
# ####################################### 客户端子目录 #######################################
add_subdirectory(${PROJECT_SOURCE_DIR}/cli)
# ###########################################################################################
