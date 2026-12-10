cmake_minimum_required(VERSION 3.18)
project(nnsd_client CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# --- Dependencies ---
include(FetchContent)

FetchContent_Declare(
    nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp
    DOWNLOAD_NO_EXTRACT TRUE
    SOURCE_DIR ${CMAKE_BINARY_DIR}/include/nlohmann
)
FetchContent_MakeAvailable(nlohmann_json)

FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

# --- Asio (standalone, header-only — required by Crow) ---
FetchContent_Declare(asio
    GIT_REPOSITORY https://github.com/chriskohlhoff/asio.git
    GIT_TAG        asio-1-30-2
)
FetchContent_MakeAvailable(asio)
set(ASIO_INCLUDE_DIR "${asio_SOURCE_DIR}/asio/include" CACHE PATH "" FORCE)

# --- Crow (HTTP + WebSocket server) ---
FetchContent_Declare(crow
    GIT_REPOSITORY https://github.com/CrowCpp/Crow.git
    GIT_TAG        v1.2.0
)
set(CROW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(CROW_BUILD_TESTS    OFF CACHE BOOL "" FORCE)

# Optional TLS — enable automatically if OpenSSL is present.
find_package(OpenSSL)
if(OPENSSL_FOUND)
    message(STATUS "OpenSSL ${OPENSSL_VERSION} found — TLS support enabled")
    set(CROW_ENABLE_SSL ON CACHE BOOL "" FORCE)
else()
    message(STATUS "OpenSSL not found — building without TLS support")
endif()

FetchContent_MakeAvailable(crow)

# --- hiredis (C Redis client) ---
FetchContent_Declare(hiredis
    GIT_REPOSITORY https://github.com/redis/hiredis.git
    GIT_TAG        v1.2.0
)
set(DISABLE_TESTS ON CACHE BOOL "" FORCE)
# hiredis v1.2.0 declares cmake_minimum_required(VERSION 3.4), which CMake 4.x
# rejects unless we set CMAKE_POLICY_VERSION_MINIMUM to suppress the check.
if(CMAKE_VERSION VERSION_GREATER_EQUAL "4.0")
    set(CMAKE_POLICY_VERSION_MINIMUM "3.5" CACHE STRING "" FORCE)
endif()
FetchContent_MakeAvailable(hiredis)
if(CMAKE_VERSION VERSION_GREATER_EQUAL "4.0")
    unset(CMAKE_POLICY_VERSION_MINIMUM CACHE)
endif()

# --- Main HTTP-server executable ---
add_executable(nnsd_client
    src/main.cpp
    src/BusinessProblem.cpp
    src/HttpServer.cpp
    src/NnsdClient.cpp
    src/DatasetAnalyzer.cpp
    src/HyperSearch.cpp
    src/ModelManager.cpp
    src/RedisStream.cpp
    src/TenantManager.cpp
    src/ServerRegistry.cpp
    src/StateBackend.cpp
    src/NnsdClient.h
    src/HttpServer.h
    src/DatasetAnalyzer.h
    src/HyperSearch.h
    src/ModelManager.h
    src/RedisStream.h
    src/TenantManager.h
    src/ServerRegistry.h
    src/Packet.h
    src/Config.h
)

# --- Standalone MNIST result viewer (X11 GUI) ---
find_package(X11 REQUIRED)
add_executable(mnist_viewer
    src/mnist_viewer_gui.cpp
)
target_include_directories(mnist_viewer PRIVATE ${X11_INCLUDE_DIR})
target_link_libraries(mnist_viewer PRIVATE ${X11_LIBRARIES})

# Copy nnsd_client.conf next to the binary at build time (only if source is newer)
add_custom_command(TARGET nnsd_client POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_SOURCE_DIR}/nnsd_client.conf
        $<TARGET_FILE_DIR:nnsd_client>/nnsd_client.conf
    COMMENT "Copying nnsd_client.conf to build directory"
)
# Initialize a unique local admin credential; never overwrite an existing file.
add_custom_command(TARGET nnsd_client POST_BUILD
    COMMAND ${CMAKE_COMMAND} -DOUTPUT=$<TARGET_FILE_DIR:nnsd_client>/tenants.json
        -P ${CMAKE_SOURCE_DIR}/cmake/InitializeTenants.cmake
    COMMENT "Initializing local tenant configuration if absent"
)
# Copy the web UI directory next to the binary
add_custom_command(TARGET nnsd_client POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_SOURCE_DIR}/www
        $<TARGET_FILE_DIR:nnsd_client>/www
    COMMENT "Copying www/ to build directory"
)
target_include_directories(nnsd_client PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_BINARY_DIR}/include
    ${ASIO_INCLUDE_DIR}
)
target_compile_definitions(nnsd_client PRIVATE ASIO_STANDALONE)
target_link_libraries(nnsd_client PRIVATE Crow::Crow hiredis pthread)

if(OPENSSL_FOUND)
    # CROW_ENABLE_SSL must be visible when Crow headers are compiled into nnsd_client.
    target_compile_definitions(nnsd_client PRIVATE CROW_ENABLE_SSL NNSD_HAVE_TLS)
    target_link_libraries(nnsd_client PRIVATE OpenSSL::SSL OpenSSL::Crypto)
endif()

# --- Unit tests ---
enable_testing()

add_executable(nnsd_tests
    tests/test_packet.cpp
    tests/test_prediction_output.cpp
    tests/test_hyper_search.cpp
    src/HyperSearch.cpp
    tests/test_business_problem.cpp
    src/BusinessProblem.cpp
    tests/test_nnsd_client.cpp
    src/NnsdClient.cpp
)
target_include_directories(nnsd_tests PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_BINARY_DIR}/include
)
target_link_libraries(nnsd_tests PRIVATE GTest::gtest_main pthread)

include(GoogleTest)
gtest_discover_tests(nnsd_tests)
