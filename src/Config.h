#pragma once

#include "Packet.h"
#include <arpa/inet.h>
#include <cstdlib>
#include <fstream>
#include <ifaddrs.h>
#include <iostream>
#include <limits.h>
#include <net/if.h>
#include <netinet/in.h>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

struct ClientConfig {
    std::vector<std::string> serverHosts;   // empty = auto-detect one host
    int                      serverPort     = NNSD_PORT;
    int                      listenPort     = 0;         // 0 = OS picks a free port
    int                      httpPort       = 8080;      // HTTP server listen port
    std::string              localInterface;
    std::string              mountPoint     = "/opt/neural/data";  // nnsd data root
    bool                     httpUIEnabled  = true;      // serve built-in dashboard at GET /
    bool                     tlsEnabled     = false;     // enable HTTPS via OpenSSL
    std::string              tlsCertFile;                // path to PEM certificate
    std::string              tlsKeyFile;                 // path to PEM private key
    // Redis Stream event transport
    std::string              redisHost      = "127.0.0.1";
    int                      redisPort      = 6379;
    std::string              redisStream    = "nnsd:events";
    std::string              redisGroup     = "nnsd_client";
};

// Returns the directory containing the running binary.
static std::string binaryDir() {
    char path[PATH_MAX];
    ssize_t len = readlink("/proc/self/exe", path, sizeof(path) - 1);
    if (len < 0) return ".";
    path[len] = '\0';
    std::string p(path);
    auto pos = p.rfind('/');
    return (pos == std::string::npos) ? "." : p.substr(0, pos);
}

// Returns the first non-loopback, up-and-running IPv4 address, or "127.0.0.1".
static std::string detectLocalIP() {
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

static ClientConfig loadConfig() {
    ClientConfig cfg;

    std::string path = binaryDir() + "/nnsd_client.conf";
    std::ifstream f(path);
    if (!f.is_open()) {
        std::cerr << "[config] " << path << " not found, using defaults\n";
    } else {
        std::cerr << "[config] Reading " << path << "\n";

        std::string line;
        int linenum = 0;
        while (std::getline(f, line)) {
            ++linenum;

            // Strip inline comments
            auto commentPos = line.find('#');
            if (commentPos != std::string::npos)
                line = line.substr(0, commentPos);

            // Trim whitespace
            auto ltrim = [](std::string& s) {
                size_t i = s.find_first_not_of(" \t\r\n");
                s = (i == std::string::npos) ? "" : s.substr(i);
            };
            auto rtrim = [](std::string& s) {
                size_t i = s.find_last_not_of(" \t\r\n");
                s = (i == std::string::npos) ? "" : s.substr(0, i + 1);
            };
            ltrim(line); rtrim(line);
            if (line.empty()) continue;

            auto eq = line.find('=');
            if (eq == std::string::npos) {
                std::cerr << "[config] ignoring malformed line " << linenum << ": " << line << "\n";
                continue;
            }

            std::string key   = line.substr(0, eq);
            std::string value = line.substr(eq + 1);
            ltrim(key); rtrim(key);
            ltrim(value); rtrim(value);

            if (key == "serverHost") {
                if (!value.empty()) cfg.serverHosts.push_back(value);
            } else if (key == "serverPort") {
                if (!value.empty()) cfg.serverPort = std::stoi(value);
            } else if (key == "listenPort") {
                if (!value.empty()) cfg.listenPort = std::stoi(value);
            } else if (key == "httpPort") {
                if (!value.empty()) cfg.httpPort = std::stoi(value);
            } else if (key == "localInterface") {
                cfg.localInterface = value;
            } else if (key == "mountPoint") {
                cfg.mountPoint = value;
            } else if (key == "httpUIEnabled") {
                cfg.httpUIEnabled = (value != "false" && value != "0");
            } else if (key == "tlsEnabled") {
                cfg.tlsEnabled = (value == "true" || value == "1");
            } else if (key == "tlsCertFile") {
                cfg.tlsCertFile = value;
            } else if (key == "tlsKeyFile") {
                cfg.tlsKeyFile = value;
            } else if (key == "redisHost") {
                cfg.redisHost = value;
            } else if (key == "redisPort") {
                if (!value.empty()) cfg.redisPort = std::stoi(value);
            } else if (key == "redisStream") {
                cfg.redisStream = value;
            } else if (key == "redisGroup") {
                cfg.redisGroup = value;
            } else {
                std::cerr << "[config] unknown key '" << key << "' on line " << linenum << "\n";
            }
        }
    }

    // ── Environment variable overrides ────────────────────────────────────────
    // Env vars take precedence over the config file.  Useful for containers and
    // 12-factor deployments where config is injected via the environment.
    //
    //  NNSD_SERVER_HOSTS    comma-separated list of nnsd server hosts
    //  NNSD_SERVER_PORT     nnsd server port
    //  NNSD_LISTEN_PORT     local async-callback listener port (0 = OS-assigned)
    //  NNSD_HTTP_PORT       HTTP API / dashboard port
    //  NNSD_LOCAL_INTERFACE network interface for outbound connections
    //  NNSD_MOUNT_POINT     root of nnsd's data directory on this machine
    //  NNSD_UI_ENABLED      set to "false" or "0" to disable the built-in dashboard

    auto getenv_str = [](const char* name) -> const char* {
        return std::getenv(name);
    };

    if (const char* v = getenv_str("NNSD_SERVER_HOSTS")) {
        cfg.serverHosts.clear();
        std::istringstream ss(v);
        std::string token;
        while (std::getline(ss, token, ',')) {
            // trim whitespace
            auto b = token.find_first_not_of(" \t");
            auto e = token.find_last_not_of(" \t");
            if (b != std::string::npos)
                cfg.serverHosts.push_back(token.substr(b, e - b + 1));
        }
        std::cerr << "[config] NNSD_SERVER_HOSTS overrides config file ("
                  << cfg.serverHosts.size() << " host(s))\n";
    }
    if (const char* v = getenv_str("NNSD_SERVER_PORT")) {
        cfg.serverPort = std::stoi(v);
        std::cerr << "[config] NNSD_SERVER_PORT=" << cfg.serverPort << "\n";
    }
    if (const char* v = getenv_str("NNSD_LISTEN_PORT")) {
        cfg.listenPort = std::stoi(v);
        std::cerr << "[config] NNSD_LISTEN_PORT=" << cfg.listenPort << "\n";
    }
    if (const char* v = getenv_str("NNSD_HTTP_PORT")) {
        cfg.httpPort = std::stoi(v);
        std::cerr << "[config] NNSD_HTTP_PORT=" << cfg.httpPort << "\n";
    }
    if (const char* v = getenv_str("NNSD_LOCAL_INTERFACE")) {
        cfg.localInterface = v;
        std::cerr << "[config] NNSD_LOCAL_INTERFACE=" << cfg.localInterface << "\n";
    }
    if (const char* v = getenv_str("NNSD_MOUNT_POINT")) {
        cfg.mountPoint = v;
        std::cerr << "[config] NNSD_MOUNT_POINT=" << cfg.mountPoint << "\n";
    }
    if (const char* v = getenv_str("NNSD_UI_ENABLED")) {
        cfg.httpUIEnabled = (std::string(v) != "false" && std::string(v) != "0");
        std::cerr << "[config] NNSD_UI_ENABLED=" << (cfg.httpUIEnabled ? "true" : "false") << "\n";
    }
    if (const char* v = getenv_str("NNSD_TLS_ENABLED")) {
        cfg.tlsEnabled = (std::string(v) == "true" || std::string(v) == "1");
        std::cerr << "[config] NNSD_TLS_ENABLED=" << (cfg.tlsEnabled ? "true" : "false") << "\n";
    }
    if (const char* v = getenv_str("NNSD_TLS_CERT")) {
        cfg.tlsCertFile = v;
        std::cerr << "[config] NNSD_TLS_CERT=" << cfg.tlsCertFile << "\n";
    }
    if (const char* v = getenv_str("NNSD_TLS_KEY")) {
        cfg.tlsKeyFile = v;
        std::cerr << "[config] NNSD_TLS_KEY=" << cfg.tlsKeyFile << "\n";
    }
    if (const char* v = getenv_str("NNSD_REDIS_HOST")) {
        cfg.redisHost = v;
        std::cerr << "[config] NNSD_REDIS_HOST=" << cfg.redisHost << "\n";
    }
    if (const char* v = getenv_str("NNSD_REDIS_PORT")) {
        cfg.redisPort = std::stoi(v);
        std::cerr << "[config] NNSD_REDIS_PORT=" << cfg.redisPort << "\n";
    }
    if (const char* v = getenv_str("NNSD_REDIS_STREAM")) {
        cfg.redisStream = v;
        std::cerr << "[config] NNSD_REDIS_STREAM=" << cfg.redisStream << "\n";
    }
    if (const char* v = getenv_str("NNSD_REDIS_GROUP")) {
        cfg.redisGroup = v;
        std::cerr << "[config] NNSD_REDIS_GROUP=" << cfg.redisGroup << "\n";
    }

    // Auto-detect a single host if none were configured
    if (cfg.serverHosts.empty())
        cfg.serverHosts.push_back(detectLocalIP());

    return cfg;
}
