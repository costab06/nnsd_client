#include "NnsdClient.h"

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstring>
#include <cmath>
#include <stdexcept>
#include <iostream>
#include <fcntl.h>
#include <cerrno>
#include <cstdint>
#include <vector>

NnsdClient::NnsdClient(const std::string& serverHost, int serverPort,
                       const std::string& localInterface)
    : m_serverHost(serverHost), m_serverPort(serverPort),
      m_localInterface(localInterface) {}

NnsdClient::~NnsdClient() {
    stopAsyncListener();
}

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------

static bool writeAll(int fd, const char* buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = write(fd, buf + sent, len - sent);
        if (n <= 0) return false;
        sent += n;
    }
    return true;
}

static bool readAll(int fd, char* buf, size_t len) {
    size_t got = 0;
    while (got < len) {
        ssize_t n = read(fd, buf + got, len - got);
        if (n <= 0) return false;
        got += n;
    }
    return true;
}

std::string NnsdClient::getLocalIP() {
    // If a specific interface was requested, look it up via getifaddrs
    if (!m_localInterface.empty()) {
        ifaddrs* ifaddr = nullptr;
        if (getifaddrs(&ifaddr) == 0) {
            for (ifaddrs* ifa = ifaddr; ifa != nullptr; ifa = ifa->ifa_next) {
                if (ifa->ifa_addr == nullptr) continue;
                if (ifa->ifa_addr->sa_family != AF_INET) continue;
                if (m_localInterface != ifa->ifa_name) continue;
                char buf[INET_ADDRSTRLEN];
                inet_ntop(AF_INET,
                          &reinterpret_cast<sockaddr_in*>(ifa->ifa_addr)->sin_addr,
                          buf, sizeof(buf));
                freeifaddrs(ifaddr);
                return std::string(buf);
            }
            freeifaddrs(ifaddr);
        }
    }

    // Auto-detect: first non-loopback, up-and-running IPv4 interface
    ifaddrs* ifaddr = nullptr;
    if (getifaddrs(&ifaddr) == 0) {
        for (ifaddrs* ifa = ifaddr; ifa != nullptr; ifa = ifa->ifa_next) {
            if (ifa->ifa_addr == nullptr) continue;
            if (ifa->ifa_addr->sa_family != AF_INET) continue;
            if (ifa->ifa_flags & IFF_LOOPBACK) continue;
            if (!(ifa->ifa_flags & IFF_UP) || !(ifa->ifa_flags & IFF_RUNNING)) continue;
            char buf[INET_ADDRSTRLEN];
            inet_ntop(AF_INET,
                      &reinterpret_cast<sockaddr_in*>(ifa->ifa_addr)->sin_addr,
                      buf, sizeof(buf));
            freeifaddrs(ifaddr);
            return std::string(buf);
        }
        freeifaddrs(ifaddr);
    }
    return "127.0.0.1";
}

Packet NnsdClient::sendPacket(const Packet& packet) {
    // Validate the payload before opening a connection or narrowing its length.
    const std::string json = packet.toJSON();
    if (json.empty() || json.size() > MAX_PACKET_LENGTH)
        throw std::runtime_error("Request length out of range");

    // Resolve server host
    hostent* he = gethostbyname(m_serverHost.c_str());
    if (!he)
        throw std::runtime_error("Cannot resolve host: " + m_serverHost);

    int sock = socket(AF_INET, SOCK_STREAM, 0);
    if (sock < 0)
        throw std::runtime_error("Failed to create socket");

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(m_serverPort);
    std::memcpy(&addr.sin_addr, he->h_addr_list[0], he->h_length);

    // Non-blocking connect with 3-second timeout so the dashboard gets a fast
    // error instead of hanging when nnsd is not running.
    fcntl(sock, F_SETFL, O_NONBLOCK);
    int rc = connect(sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    if (rc < 0 && errno != EINPROGRESS) {
        close(sock);
        throw std::runtime_error("nnsd not reachable at " + m_serverHost +
                                 ":" + std::to_string(m_serverPort));
    }
    if (rc != 0) {
        fd_set wfds;
        FD_ZERO(&wfds);
        FD_SET(sock, &wfds);
        timeval tv{ .tv_sec = 3, .tv_usec = 0 };
        int sel = select(sock + 1, nullptr, &wfds, nullptr, &tv);
        if (sel <= 0) {
            close(sock);
            throw std::runtime_error(sel == 0
                ? "nnsd connection timed out (" + m_serverHost + ":" + std::to_string(m_serverPort) + ")"
                : "select() error connecting to nnsd");
        }
        int err = 0; socklen_t len = sizeof(err);
        getsockopt(sock, SOL_SOCKET, SO_ERROR, &err, &len);
        if (err) {
            close(sock);
            throw std::runtime_error("nnsd not reachable at " + m_serverHost +
                                     ":" + std::to_string(m_serverPort) +
                                     " (" + strerror(err) + ")");
        }
    }
    // Restore blocking mode for send/recv
    fcntl(sock, F_SETFL, fcntl(sock, F_GETFL) & ~O_NONBLOCK);

    // Serialize and send: 4-byte big-endian length prefix + JSON body
    uint32_t nlen = htonl(static_cast<uint32_t>(json.size()));
    if (!writeAll(sock, reinterpret_cast<const char*>(&nlen), 4) ||
        !writeAll(sock, json.c_str(), json.size())) {
        close(sock);
        throw std::runtime_error("Failed to send packet");
    }

    // Receive response: 4-byte length prefix + JSON body
    uint32_t rlen_net = 0;
    if (!readAll(sock, reinterpret_cast<char*>(&rlen_net), 4)) {
        close(sock);
        throw std::runtime_error("Failed to receive response length");
    }
    uint32_t rlen = ntohl(rlen_net);
    if (rlen == 0 || rlen > MAX_PACKET_LENGTH) {
        close(sock);
        throw std::runtime_error("Response length out of range");
    }
    std::string recvBuf(rlen, '\0');
    if (!readAll(sock, recvBuf.data(), rlen)) {
        close(sock);
        throw std::runtime_error("Failed to receive response body");
    }
    close(sock);

    return Packet::fromJSON(recvBuf);
}

// ---------------------------------------------------------------------------
// Synchronous commands
// ---------------------------------------------------------------------------

Packet NnsdClient::coef() {
    Packet p;
    p.packetType = COEF_PACKET;
    p.src        = getLocalIP();
    p.dest       = m_serverHost;
    return sendPacket(p);
}

Packet NnsdClient::train(int netID,
                         const std::vector<int>& neurons,
                         const std::string& infile,
                         const std::string& mtxfile,
                         const std::string& outfile,
                         const std::string& stsfile,
                         float learningRate,
                         float momentum,
                         const std::vector<double>& outputTolerances,
                         float trainingSuccessPercentage,
                         float nudgeAmount,
                         bool inputFileHasHeader,
                         bool groundTruthFirst,
                         bool categoricalOutput,
                         int  activationFunction,
                         float weightDecay,
                         float dropoutRate,
                         bool useAdam,
                         float adamBeta1,
                         float adamBeta2,
                         float adamEpsilon,
                         long  trainingTimeout,
                         int maxEpochs,
                         float confidenceThreshold) {
    Packet p;
    p.packetType                = TRAIN_PACKET;
    p.netID                     = netID;
    p.src                       = getLocalIP();
    p.dest                      = m_serverHost;
    p.neurons                   = neurons;
    p.layers                    = static_cast<int>(neurons.size());
    p.infile                    = infile;
    p.mtxfile                   = mtxfile;
    p.outfile                   = outfile;
    p.stsfile                   = stsfile;
    p.learningRate              = learningRate;
    p.momentum                  = momentum;
    if (categoricalOutput ? !outputTolerances.empty() :
        (neurons.size() < 2 || neurons.size() > MAX_LAYERS || neurons.back() <= 0 ||
         outputTolerances.size() != static_cast<std::size_t>(neurons.back())))
        throw std::invalid_argument("Invalid output tolerance count for task");
    for (double tolerance : outputTolerances)
        if (!std::isfinite(tolerance) || tolerance < 0.0)
            throw std::invalid_argument("Output tolerances must be finite and nonnegative");
    p.outputTolerances = outputTolerances;
    p.trainingSuccessPercentage = trainingSuccessPercentage;
    p.nudgeAmount               = nudgeAmount;
    p.inputFileHasHeader        = inputFileHasHeader    ? 1 : 0;
    p.groundTruthFirst          = groundTruthFirst      ? 1 : 0;
    p.categoricalOutput         = categoricalOutput     ? 1 : 0;
    p.activationFunction        = activationFunction;
    p.weightDecay               = weightDecay;
    p.dropoutRate               = dropoutRate;
    p.useAdam                   = useAdam               ? 1 : 0;
    p.adamBeta1                 = adamBeta1;
    p.adamBeta2                 = adamBeta2;
    p.adamEpsilon               = adamEpsilon;
    p.trainingTimeout           = trainingTimeout;
    p.maxEpochs                 = maxEpochs;
    p.confidenceThreshold       = confidenceThreshold;
    p.callbackPort              = m_listenPort;
    return sendPacket(p);
}

Packet NnsdClient::continueTraining(int netID,
                           const std::string& infile,
                           const std::string& mtxfile,
                           const std::string& outfile,
                           const std::string& stsfile,
                           bool inputFileHasHeader,
                           bool groundTruthFirst,
                           bool categoricalOutput,
                           long trainingTimeout,
                           int maxEpochs) {
    Packet p;
    p.packetType = CONTINUE_TRAINING_PACKET;
    p.netID = netID;
    p.src = getLocalIP();
    p.dest = m_serverHost;
    p.infile = infile;
    p.mtxfile = mtxfile;
    p.outfile = outfile;
    p.stsfile = stsfile;
    p.inputFileHasHeader = inputFileHasHeader ? 1 : 0;
    p.groundTruthFirst = groundTruthFirst ? 1 : 0;
    p.categoricalOutput = categoricalOutput ? 1 : 0;
    p.trainingTimeout = trainingTimeout;
    p.maxEpochs = maxEpochs;
    p.callbackPort = m_listenPort;
    return sendPacket(p);
}

Packet NnsdClient::run(int netID,
                       const std::string& infile,
                       const std::string& mtxfile,
                       const std::string& outfile,
                       bool inputFileHasHeader,
                       bool categoricalOutput,
                       bool outputLabelFirst) {
    Packet p;
    p.packetType         = RUN_PACKET;
    p.netID              = netID;
    p.src                = getLocalIP();
    p.dest               = m_serverHost;
    p.infile             = infile;
    p.mtxfile            = mtxfile;
    p.outfile            = outfile;
    // RUN writes a final statistics record even without ground truth.
    p.stsfile            = outfile + ".stats.csv";
    p.inputFileHasHeader = inputFileHasHeader  ? 1 : 0;
    p.categoricalOutput  = categoricalOutput   ? 1 : 0;
    p.outputLabelFirst   = outputLabelFirst    ? 1 : 0;
    p.callbackPort       = m_listenPort;
    return sendPacket(p);
}

Packet NnsdClient::test(int netID,
                        const std::string& infile,
                        const std::string& mtxfile,
                        const std::string& outfile,
                        const std::string& failedfactsfile,
                        const std::string& stsfile,
                        bool inputFileHasHeader,
                        bool groundTruthFirst,
                        bool categoricalOutput,
                        bool outputLabelFirst,
                        float confidenceThreshold) {
    Packet p;
    p.packetType         = TEST_PACKET;
    p.netID              = netID;
    p.src                = getLocalIP();
    p.dest               = m_serverHost;
    p.infile             = infile;
    p.mtxfile            = mtxfile;
    p.outfile            = outfile;
    p.failedfactsfile    = failedfactsfile;
    p.stsfile            = stsfile;
    p.confidenceThreshold = confidenceThreshold;
    p.inputFileHasHeader = inputFileHasHeader   ? 1 : 0;
    p.groundTruthFirst   = groundTruthFirst     ? 1 : 0;
    p.categoricalOutput  = categoricalOutput    ? 1 : 0;
    p.outputLabelFirst   = outputLabelFirst     ? 1 : 0;
    p.callbackPort       = m_listenPort;
    return sendPacket(p);
}

Packet NnsdClient::cancel(int netID) {
    Packet p;
    p.packetType = CANCEL_PACKET;
    p.netID      = netID;
    p.src        = getLocalIP();
    p.dest       = m_serverHost;
    return sendPacket(p);
}

Packet NnsdClient::nudge(int netID, float nudgeAmount) {
    Packet p;
    p.packetType  = NUDGE_PACKET;
    p.netID       = netID;
    p.nudgeAmount = nudgeAmount;
    p.src         = getLocalIP();
    p.dest        = m_serverHost;
    return sendPacket(p);
}

Packet NnsdClient::removeNetwork(int netID, const std::string& matrix, const std::string& output,
                                 const std::string& stats, const std::string& failed) {
    Packet p;
    p.packetType = REMOVENETWORK_PACKET;
    p.netID = netID;
    p.src = getLocalIP();
    p.dest = m_serverHost;
    p.mtxfile = matrix;
    p.outfile = output;
    p.stsfile = stats;
    p.failedfactsfile = failed;
    return sendPacket(p);
}

Packet NnsdClient::shutdown() {
    Packet p;
    p.packetType = SHUTDOWN_PACKET;
    p.src        = getLocalIP();
    p.dest       = m_serverHost;
    return sendPacket(p);
}

// ---------------------------------------------------------------------------
// Async listener — receives STATS / NETFINISHED / ERROR packets on NNCD_PORT
// ---------------------------------------------------------------------------

void NnsdClient::startAsyncListener(const AsyncCallback& callback, int listenPort) {
    if (m_listenerRunning) return;
    m_listenPort = listenPort;

    m_listenerFd = socket(AF_INET, SOCK_STREAM, 0);
    if (m_listenerFd < 0)
        throw std::runtime_error("Failed to create listener socket");

    int opt = 1;
    setsockopt(m_listenerFd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port        = htons(listenPort);

    if (bind(m_listenerFd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        close(m_listenerFd);
        throw std::runtime_error("Failed to bind listener on port " + std::to_string(listenPort));
    }

    // Discover the actual port (when listenPort==0 the OS assigns a free one)
    socklen_t addrLen = sizeof(addr);
    getsockname(m_listenerFd, reinterpret_cast<sockaddr*>(&addr), &addrLen);
    m_listenPort = ntohs(addr.sin_port);

    listen(m_listenerFd, 10);
    m_listenerRunning = true;

    m_listenerThread = std::thread([this, callback]() {
        while (m_listenerRunning) {
            sockaddr_in clientAddr{};
            socklen_t clientLen = sizeof(clientAddr);
            int clientFd = accept(m_listenerFd,
                                  reinterpret_cast<sockaddr*>(&clientAddr),
                                  &clientLen);
            if (clientFd < 0) break;  // Listener was closed

            // Receive: 4-byte big-endian length prefix + JSON body
            uint32_t rlen_net = 0;
            if (readAll(clientFd, reinterpret_cast<char*>(&rlen_net), 4)) {
                uint32_t rlen = ntohl(rlen_net);
                if (rlen == 0 || rlen > MAX_PACKET_LENGTH) {
                    close(clientFd);
                    continue;
                }
                std::string jsonStr(rlen, '\0');
                if (readAll(clientFd, jsonStr.data(), rlen)) {
                    try {
                        Packet p = Packet::fromJSON(jsonStr);

                        // Echo the packet back as ack (length-prefixed)
                        uint32_t alen = htonl(static_cast<uint32_t>(jsonStr.size()));
                        writeAll(clientFd, reinterpret_cast<const char*>(&alen), 4);
                        writeAll(clientFd, jsonStr.c_str(), jsonStr.size());

                        callback(p);
                    } catch (const std::exception& e) {
                        std::cerr << "[nnsd_client] Failed to parse async packet: "
                                  << e.what() << "\n";
                        // Send a minimal error ack so the server doesn't block
                        const std::string errJson = "{}";
                        uint32_t alen = htonl(static_cast<uint32_t>(errJson.size()));
                        writeAll(clientFd, reinterpret_cast<const char*>(&alen), 4);
                        writeAll(clientFd, errJson.c_str(), errJson.size());
                    }
                }
            }
            close(clientFd);
        }
    });
}

void NnsdClient::stopAsyncListener() {
    if (!m_listenerRunning) return;
    m_listenerRunning = false;
    if (m_listenerFd >= 0) {
        // shutdown unblocks any pending accept() before we close
        ::shutdown(m_listenerFd, SHUT_RDWR);
        close(m_listenerFd);
        m_listenerFd = -1;
    }
    if (m_listenerThread.joinable())
        m_listenerThread.join();
}
