#include <limits>
#include <gtest/gtest.h>
#include "NnsdClient.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// ---------------------------------------------------------------------------
// Helpers — length-prefix framing (matches updated NnsdClient protocol)
// ---------------------------------------------------------------------------

// Read exactly `len` bytes from fd into buf. Returns false on error.
static bool recvAll(int fd, char* buf, size_t len) {
    size_t got = 0;
    while (got < len) {
        ssize_t n = recv(fd, buf + got, len - got, 0);
        if (n <= 0) return false;
        got += n;
    }
    return true;
}

// Send exactly `len` bytes from buf to fd. Returns false on error.
static bool sendAll(int fd, const char* buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, 0);
        if (n <= 0) return false;
        sent += n;
    }
    return true;
}

// Read one length-prefixed JSON message from fd. Returns empty string on error.
static std::string recvLPMsg(int fd) {
    uint32_t nlen = 0;
    if (!recvAll(fd, reinterpret_cast<char*>(&nlen), 4)) return {};
    uint32_t len = ntohl(nlen);
    std::vector<char> buf(len + 1, '\0');
    if (!recvAll(fd, buf.data(), len)) return {};
    return std::string(buf.data());
}

// Send one length-prefixed JSON message to fd.
static bool sendLPMsg(int fd, const std::string& json) {
    uint32_t nlen = htonl(static_cast<uint32_t>(json.size()));
    return sendAll(fd, reinterpret_cast<const char*>(&nlen), 4) &&
           sendAll(fd, json.c_str(), json.size());
}

// Accept one connection, drain the request, send response, close.
static void serveOne(int serverFd, const Packet& response) {
    sockaddr_in clientAddr{};
    socklen_t   len = sizeof(clientAddr);
    int clientFd = accept(serverFd, reinterpret_cast<sockaddr*>(&clientAddr), &len);
    if (clientFd < 0) return;

    recvLPMsg(clientFd);   // drain the incoming request
    sendLPMsg(clientFd, response.toJSON());
    close(clientFd);
}

// Creates a listening TCP socket on an OS-assigned port. Returns {fd, port}.
static std::pair<int, int> makeTcpServer() {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port        = 0;  // let OS pick
    bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    listen(fd, 5);

    socklen_t len = sizeof(addr);
    getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len);
    return {fd, ntohs(addr.sin_port)};
}

// ---------------------------------------------------------------------------
// NnsdClient — construction
// ---------------------------------------------------------------------------

TEST(NnsdClientConstruct, DefaultPort) {
    NnsdClient c("127.0.0.1");
    // No crash — object is valid
}

TEST(NnsdClientConstruct, CustomPort) {
    NnsdClient c("127.0.0.1", 9999);
}

// ---------------------------------------------------------------------------
// NnsdClient — connection failure
// ---------------------------------------------------------------------------

TEST(NnsdClientConnect, ThrowsWhenServerNotRunning) {
    // Port 19999 should be unused in CI
    NnsdClient c("127.0.0.1", 19999);
    EXPECT_THROW(c.coef(), std::runtime_error);
}

// ---------------------------------------------------------------------------
// NnsdClient::coef
// ---------------------------------------------------------------------------

TEST(NnsdClientCoef, ReturnsServerResponse) {
    auto [serverFd, port] = makeTcpServer();

    Packet serverResp;
    serverResp.packetType = COEF_PACKET;
    serverResp.ccode      = SUCCESS;
    serverResp.loadAvg    = 1.5f;
    serverResp.memFree    = 204800L;
    serverResp.swapFree   = 102400L;

    std::thread t([&]() { serveOne(serverFd, serverResp); });

    NnsdClient client("127.0.0.1", port);
    Packet resp = client.coef();

    t.join();
    close(serverFd);

    EXPECT_EQ(resp.packetType, COEF_PACKET);
    EXPECT_EQ(resp.ccode,      SUCCESS);
    EXPECT_NEAR(resp.loadAvg,  1.5f,     1e-4f);
    EXPECT_EQ(resp.memFree,    204800L);
    EXPECT_EQ(resp.swapFree,   102400L);
}

// ---------------------------------------------------------------------------
// NnsdClient::train
// ---------------------------------------------------------------------------

TEST(NnsdClientTrain, SendsCorrectPacketType) {
    auto [serverFd, port] = makeTcpServer();

    // Capture the packet the client sends
    Packet received;
    std::thread t([&]() {
        sockaddr_in ca{};
        socklen_t   len = sizeof(ca);
        int cfd = accept(serverFd, reinterpret_cast<sockaddr*>(&ca), &len);
        std::string msg = recvLPMsg(cfd);
        received = Packet::fromJSON(msg);

        Packet resp;
        resp.packetType = TRAIN_PACKET;
        resp.ccode      = SUCCESS;
        sendLPMsg(cfd, resp.toJSON());
        close(cfd);
    });

    NnsdClient client("127.0.0.1", port);
    client.train(1, {4, 8, 2},
                 "/data/train.csv", "/data/net.mtx",
                 "/data/out.csv",   "/data/sts.csv",
                 0.1f, 0.9f, {0.0, 0.125}, 95.0f, 0.01f, true);
    t.join();
    close(serverFd);

    EXPECT_EQ(received.packetType,      TRAIN_PACKET);
    EXPECT_EQ(received.netID,           1);
    EXPECT_EQ(received.layers,          3);
    EXPECT_EQ(received.neurons[0],      4);
    EXPECT_EQ(received.neurons[1],      8);
    EXPECT_EQ(received.neurons[2],      2);
    EXPECT_NEAR(received.learningRate,  0.1f,  1e-4f);
    EXPECT_NEAR(received.momentum,      0.9f,  1e-4f);
    EXPECT_EQ(received.outputTolerances, (std::vector<double>{0.0, 0.125}));
    EXPECT_NEAR(received.trainingSuccessPercentage,95.0f, 1e-4f);
    EXPECT_NEAR(received.nudgeAmount,   0.01f, 1e-4f);
    EXPECT_EQ(received.infile,          "/data/train.csv");
    EXPECT_EQ(received.mtxfile,         "/data/net.mtx");
    EXPECT_EQ(received.outfile,         "/data/out.csv");
    EXPECT_EQ(received.stsfile,         "/data/sts.csv");
    EXPECT_EQ(received.inputFileHasHeader, 1);
}

// ---------------------------------------------------------------------------
// NnsdClient::continueTraining
// ---------------------------------------------------------------------------

TEST(NnsdClientContinueTraining, SendsContinueTrainingPacketType) {
    auto [serverFd, port] = makeTcpServer();

    Packet received;
    std::thread t([&]() {
        sockaddr_in ca{};
        socklen_t   len = sizeof(ca);
        int cfd = accept(serverFd, reinterpret_cast<sockaddr*>(&ca), &len);
        received = Packet::fromJSON(recvLPMsg(cfd));

        Packet resp;
        resp.packetType = CONTINUE_TRAINING_PACKET;
        resp.ccode      = SUCCESS;
        sendLPMsg(cfd, resp.toJSON());
        close(cfd);
    });

    NnsdClient client("127.0.0.1", port);
    client.continueTraining(2, "/data/train.csv", "/data/net.mtx",
                            "/data/out.csv", "/data/sts.csv",
                            true, true, true, 60, 100);
    t.join();
    close(serverFd);

    EXPECT_TRUE(received.outputTolerances.empty());
    EXPECT_EQ(received.packetType, CONTINUE_TRAINING_PACKET);
    EXPECT_EQ(received.netID,      2);
    EXPECT_EQ(received.inputFileHasHeader, 1);
    EXPECT_EQ(received.groundTruthFirst, 1);
    EXPECT_EQ(received.categoricalOutput, 1);
    EXPECT_EQ(received.trainingTimeout, 60);
    EXPECT_EQ(received.maxEpochs, 100);
    EXPECT_EQ(received.infile, "/data/train.csv");
    EXPECT_EQ(received.mtxfile, "/data/net.mtx");
}

// ---------------------------------------------------------------------------
// NnsdClient::run
// ---------------------------------------------------------------------------

TEST(NnsdClientRun, SendsRunPacketType) {
    auto [serverFd, port] = makeTcpServer();

    Packet received;
    std::thread t([&]() {
        sockaddr_in ca{};
        socklen_t   len = sizeof(ca);
        int cfd = accept(serverFd, reinterpret_cast<sockaddr*>(&ca), &len);
        received = Packet::fromJSON(recvLPMsg(cfd));

        Packet resp;
        resp.packetType = RUN_PACKET;
        resp.ccode      = SUCCESS;
        sendLPMsg(cfd, resp.toJSON());
        close(cfd);
    });

    NnsdClient client("127.0.0.1", port);
    client.run(3, "/data/infer.csv", "/data/net.mtx", "/data/out.csv", true);
    t.join();
    close(serverFd);

    EXPECT_EQ(received.packetType, RUN_PACKET);
    EXPECT_EQ(received.netID,  3);
    EXPECT_EQ(received.infile, "/data/infer.csv");
    EXPECT_EQ(received.mtxfile,"/data/net.mtx");
    EXPECT_EQ(received.outfile,"/data/out.csv");
    EXPECT_EQ(received.stsfile,"/data/out.csv.stats.csv");
    EXPECT_EQ(received.inputFileHasHeader, 1);
}

// ---------------------------------------------------------------------------
// NnsdClient::test
// ---------------------------------------------------------------------------

TEST(NnsdClientTest, SendsTestPacketType) {
    auto [serverFd, port] = makeTcpServer();

    Packet received;
    std::thread t([&]() {
        sockaddr_in ca{};
        socklen_t   len = sizeof(ca);
        int cfd = accept(serverFd, reinterpret_cast<sockaddr*>(&ca), &len);
        received = Packet::fromJSON(recvLPMsg(cfd));

        Packet resp;
        resp.packetType = TEST_PACKET;
        resp.ccode      = SUCCESS;
        sendLPMsg(cfd, resp.toJSON());
        close(cfd);
    });

    NnsdClient client("127.0.0.1", port);
    client.test(4, "/data/test.csv", "/data/net.mtx",
                "/data/out.csv", "/data/failed.csv", "/data/stats.csv", false);
    t.join();
    close(serverFd);

    EXPECT_EQ(received.packetType,    TEST_PACKET);
    EXPECT_EQ(received.netID,         4);
    EXPECT_EQ(received.failedfactsfile, "/data/failed.csv");
    EXPECT_EQ(received.stsfile, "/data/stats.csv");
    EXPECT_TRUE(received.outputTolerances.empty());
    EXPECT_FALSE(nlohmann::json::parse(received.toJSON()).contains("outputTolerances"));
}

// ---------------------------------------------------------------------------
// NnsdClient::cancel
// ---------------------------------------------------------------------------

TEST(NnsdClientCancel, SendsCancelWithCorrectNetID) {
    auto [serverFd, port] = makeTcpServer();

    Packet received;
    std::thread t([&]() {
        sockaddr_in ca{};
        socklen_t   len = sizeof(ca);
        int cfd = accept(serverFd, reinterpret_cast<sockaddr*>(&ca), &len);
        received = Packet::fromJSON(recvLPMsg(cfd));

        Packet resp;
        resp.packetType = CANCEL_PACKET;
        resp.ccode      = SUCCESS;
        sendLPMsg(cfd, resp.toJSON());
        close(cfd);
    });

    NnsdClient client("127.0.0.1", port);
    client.cancel(7);
    t.join();
    close(serverFd);

    EXPECT_EQ(received.packetType, CANCEL_PACKET);
    EXPECT_EQ(received.netID, 7);
}

// ---------------------------------------------------------------------------
// NnsdClient::nudge
// ---------------------------------------------------------------------------

TEST(NnsdClientNudge, SendsNudgeAmountCorrectly) {
    auto [serverFd, port] = makeTcpServer();

    Packet received;
    std::thread t([&]() {
        sockaddr_in ca{};
        socklen_t   len = sizeof(ca);
        int cfd = accept(serverFd, reinterpret_cast<sockaddr*>(&ca), &len);
        received = Packet::fromJSON(recvLPMsg(cfd));

        Packet resp;
        resp.packetType = NUDGE_PACKET;
        resp.ccode      = SUCCESS;
        sendLPMsg(cfd, resp.toJSON());
        close(cfd);
    });

    NnsdClient client("127.0.0.1", port);
    client.nudge(5, 0.025f);
    t.join();
    close(serverFd);

    EXPECT_EQ(received.packetType, NUDGE_PACKET);
    EXPECT_EQ(received.netID, 5);
    EXPECT_NEAR(received.nudgeAmount, 0.025f, 1e-4f);
}

// ---------------------------------------------------------------------------
// NnsdClient::shutdown
// ---------------------------------------------------------------------------

TEST(NnsdClientShutdown, SendsShutdownPacketType) {
    auto [serverFd, port] = makeTcpServer();

    Packet received;
    std::thread t([&]() {
        sockaddr_in ca{};
        socklen_t   len = sizeof(ca);
        int cfd = accept(serverFd, reinterpret_cast<sockaddr*>(&ca), &len);
        received = Packet::fromJSON(recvLPMsg(cfd));

        Packet resp;
        resp.packetType = SHUTDOWN_PACKET;
        resp.ccode      = SUCCESS;
        sendLPMsg(cfd, resp.toJSON());
        close(cfd);
    });

    NnsdClient client("127.0.0.1", port);
    client.shutdown();
    t.join();
    close(serverFd);

    EXPECT_EQ(received.packetType, SHUTDOWN_PACKET);
}

// ---------------------------------------------------------------------------
// NnsdClient::src / dest fields
// ---------------------------------------------------------------------------

TEST(NnsdClientPacketFields, SrcAndDestArePopulated) {
    auto [serverFd, port] = makeTcpServer();

    Packet received;
    std::thread t([&]() {
        sockaddr_in ca{};
        socklen_t   len = sizeof(ca);
        int cfd = accept(serverFd, reinterpret_cast<sockaddr*>(&ca), &len);
        received = Packet::fromJSON(recvLPMsg(cfd));

        Packet resp;
        resp.packetType = COEF_PACKET;
        sendLPMsg(cfd, resp.toJSON());
        close(cfd);
    });

    NnsdClient client("127.0.0.1", port);
    client.coef();
    t.join();
    close(serverFd);

    EXPECT_FALSE(received.src.empty());
    EXPECT_EQ(received.dest, "127.0.0.1");
}

// ---------------------------------------------------------------------------
// Async listener
// ---------------------------------------------------------------------------

TEST(NnsdClientAsync, ReceivesStatsPacket) {
    // Find a free port for the async listener
    auto [listenerBind, listenPort] = makeTcpServer();
    close(listenerBind);  // Release it so NnsdClient can bind it

    NnsdClient client("127.0.0.1");

    std::atomic<bool> received{false};
    Packet            gotPacket;

    client.startAsyncListener([&](const Packet& p) {
        gotPacket = p;
        received  = true;
    }, listenPort);

    // Give listener time to bind
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    // Simulate nnsd pushing a STATS_PACKET to our listener port
    int sock = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_port        = htons(listenPort);
    addr.sin_addr.s_addr = inet_addr("127.0.0.1");
    connect(sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));

    Packet stats;
    stats.packetType          = STATS_PACKET;
    stats.netID               = 10;
    stats.numberOfPasses      = 50;
    stats.meanSumSquaredError = 0.042f;
    stats.percentFactsCorrect = 88.5f;

    sendLPMsg(sock, stats.toJSON());
    // Drain the ack sent back by the listener
    recvLPMsg(sock);
    close(sock);

    // Wait for callback
    for (int i = 0; i < 50 && !received; i++)
        std::this_thread::sleep_for(std::chrono::milliseconds(20));

    client.stopAsyncListener();

    ASSERT_TRUE(received);
    EXPECT_EQ(gotPacket.packetType,     STATS_PACKET);
    EXPECT_EQ(gotPacket.netID,          10);
    EXPECT_EQ(gotPacket.numberOfPasses, 50);
    EXPECT_NEAR(gotPacket.meanSumSquaredError, 0.042f, 1e-4f);
    EXPECT_NEAR(gotPacket.percentFactsCorrect, 88.5f,  1e-4f);
}

TEST(NnsdClientAsync, ReceivesNetFinishedPacket) {
    auto [listenerBind, listenPort] = makeTcpServer();
    close(listenerBind);

    NnsdClient client("127.0.0.1");

    std::atomic<bool> received{false};
    Packet            gotPacket;

    client.startAsyncListener([&](const Packet& p) {
        gotPacket = p;
        received  = true;
    }, listenPort);

    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    int sock = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_port        = htons(listenPort);
    addr.sin_addr.s_addr = inet_addr("127.0.0.1");
    connect(sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));

    Packet finished;
    finished.packetType          = NETFINISHED_PACKET;
    finished.netID               = 11;
    finished.percentFactsCorrect = 97.3f;
    finished.numberOfPasses      = 300;

    sendLPMsg(sock, finished.toJSON());
    recvLPMsg(sock);
    close(sock);

    for (int i = 0; i < 50 && !received; i++)
        std::this_thread::sleep_for(std::chrono::milliseconds(20));

    client.stopAsyncListener();

    ASSERT_TRUE(received);
    EXPECT_EQ(gotPacket.packetType,          NETFINISHED_PACKET);
    EXPECT_EQ(gotPacket.netID,               11);
    EXPECT_NEAR(gotPacket.percentFactsCorrect, 97.3f, 1e-4f);
    EXPECT_EQ(gotPacket.numberOfPasses,       300);
}

TEST(NnsdClientAsync, ReceivesErrorPacket) {
    auto [listenerBind, listenPort] = makeTcpServer();
    close(listenerBind);

    NnsdClient client("127.0.0.1");

    std::atomic<bool> received{false};
    Packet            gotPacket;

    client.startAsyncListener([&](const Packet& p) {
        gotPacket = p;
        received  = true;
    }, listenPort);

    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    int sock = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_port        = htons(listenPort);
    addr.sin_addr.s_addr = inet_addr("127.0.0.1");
    connect(sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));

    Packet err;
    err.packetType = ERROR_PACKET;
    err.netID      = 12;
    err.ccode      = FOPENERROR;
    err.status     = "failed to open input file";

    sendLPMsg(sock, err.toJSON());
    recvLPMsg(sock);
    close(sock);

    for (int i = 0; i < 50 && !received; i++)
        std::this_thread::sleep_for(std::chrono::milliseconds(20));

    client.stopAsyncListener();

    ASSERT_TRUE(received);
    EXPECT_EQ(gotPacket.packetType, ERROR_PACKET);
    EXPECT_EQ(gotPacket.netID,      12);
    EXPECT_EQ(gotPacket.ccode,      FOPENERROR);
    EXPECT_EQ(gotPacket.status,     "failed to open input file");
}

TEST(NnsdClientAsync, StartStopIsIdempotent) {
    auto [listenerBind, listenPort] = makeTcpServer();
    close(listenerBind);

    NnsdClient client("127.0.0.1");
    client.startAsyncListener([](const Packet&){}, listenPort);
    client.stopAsyncListener();
    client.stopAsyncListener();  // Second stop should not crash
}

TEST(NnsdClientFraming, RejectsInvalidResponseLengths) {
    for (uint32_t length : {0u, 16777217u, 0xffffffffu}) {
        auto [serverFd, port] = makeTcpServer();
        std::thread server([=] {
            int fd = accept(serverFd, nullptr, nullptr);
            if (fd >= 0) {
                recvLPMsg(fd);
                uint32_t prefix = htonl(length);
                sendAll(fd, reinterpret_cast<const char*>(&prefix), 4);
                close(fd);
            }
        });
        NnsdClient client("127.0.0.1", port);
        try {
            client.coef();
            ADD_FAILURE() << "Accepted invalid length " << length;
        } catch (const std::runtime_error& e) {
            EXPECT_STREQ(e.what(), "Response length out of range");
        }
        server.join();
        close(serverFd);
    }
}

TEST(NnsdClientFraming, AcceptsFragmentedMaximumLengthResponse) {
    auto [serverFd, port] = makeTcpServer();
    std::thread server([=] {
        int fd = accept(serverFd, nullptr, nullptr);
        if (fd >= 0) {
            recvLPMsg(fd);
            Packet response;
            response.packetType = COEF_PACKET;
            std::string json = response.toJSON();
            json.resize(MAX_PACKET_LENGTH, ' ');
            uint32_t prefix = htonl(static_cast<uint32_t>(json.size()));
            const char* bytes = reinterpret_cast<const char*>(&prefix);
            for (int i = 0; i < 4; ++i)
                sendAll(fd, bytes + i, 1);
            sendAll(fd, json.data(), 7);
            sendAll(fd, json.data() + 7, json.size() - 7);
            close(fd);
        }
    });
    NnsdClient client("127.0.0.1", port);
    EXPECT_NO_THROW({ EXPECT_EQ(client.coef().packetType, COEF_PACKET); });
    server.join();
    close(serverFd);
}

TEST(NnsdClientFraming, RejectsInvalidCallbacksAndAcceptsNextPacket) {
    NnsdClient client("127.0.0.1");
    std::atomic<int> callbacks{0};
    client.startAsyncListener([&](const Packet&) { ++callbacks; });
    auto connectCallback = [&] {
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(client.callbackPort());
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            close(fd);
            return -1;
        }
        return fd;
    };
    for (uint32_t length : {0u, 16777217u, 0xffffffffu}) {
        int fd = connectCallback();
        ASSERT_GE(fd, 0);
        uint32_t prefix = htonl(length);
        EXPECT_TRUE(sendAll(fd, reinterpret_cast<const char*>(&prefix), 4));
        shutdown(fd, SHUT_WR);
        char byte;
        EXPECT_EQ(recv(fd, &byte, 1, 0), 0);
        close(fd);
    }
    int fd = connectCallback();
    ASSERT_GE(fd, 0);
    Packet stats;
    stats.packetType = STATS_PACKET;
    EXPECT_TRUE(sendLPMsg(fd, stats.toJSON()));
    EXPECT_EQ(recvLPMsg(fd), stats.toJSON());
    close(fd);
    client.stopAsyncListener();
    EXPECT_EQ(callbacks.load(), 1);
}

TEST(NnsdClientFraming, RejectsOversizedRequestBeforeConnecting) {
    NnsdClient client("invalid.invalid");
    try {
        client.run(1, std::string(MAX_PACKET_LENGTH, 'x'), "matrix", "output");
        ADD_FAILURE() << "Accepted oversized request";
    } catch (const std::runtime_error& e) {
        EXPECT_STREQ(e.what(), "Request length out of range");
    }
}

TEST(NnsdClientTrain, RejectsInvalidOutputTolerances) {
    NnsdClient client("127.0.0.1", 1);
    auto train = [&](const std::vector<double>& tolerances, bool categorical) {
        return client.train(1, {4, 8, 2}, "train.csv", "net.mtx", "", "",
                            0.1f, 0.9f, tolerances, 95.0f, 0.0f,
                            false, false, categorical);
    };
    EXPECT_THROW(train({}, false), std::invalid_argument);
    EXPECT_THROW(train({0.1}, false), std::invalid_argument);
    EXPECT_THROW(train({0.1, -0.1}, false), std::invalid_argument);
    EXPECT_THROW(train({0.1, std::numeric_limits<double>::infinity()}, false), std::invalid_argument);
    EXPECT_THROW(train({0.1, std::numeric_limits<double>::quiet_NaN()}, false), std::invalid_argument);
    EXPECT_THROW(train({0.1, 0.2}, true), std::invalid_argument);
}
