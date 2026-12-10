#include "ServerRegistry.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

using json = nlohmann::json;

void ServerRegistry::seed(const std::vector<std::string>& hosts) {
    std::lock_guard lk(m_mu);
    for (auto& h : hosts) {
        if (!h.empty() &&
            std::find(m_hosts.begin(), m_hosts.end(), h) == m_hosts.end())
            m_hosts.push_back(h);
    }
}

void ServerRegistry::load(const std::string& path) {
    std::ifstream f(path);
    if (!f) return;
    try {
        auto arr = json::parse(f);
        std::lock_guard lk(m_mu);
        for (auto& h : arr) {
            std::string host = h.get<std::string>();
            if (!host.empty() &&
                std::find(m_hosts.begin(), m_hosts.end(), host) == m_hosts.end())
                m_hosts.push_back(host);
        }
        std::cerr << "[registry] loaded " << m_hosts.size() << " server(s) from " << path << "\n";
    } catch (const std::exception& e) {
        std::cerr << "[registry] failed to parse " << path << ": " << e.what() << "\n";
    }
}

void ServerRegistry::save(const std::string& path) const {
    std::lock_guard lk(m_mu);
    std::ofstream f(path);
    if (!f) {
        std::cerr << "[registry] cannot write " << path << "\n";
        return;
    }
    json arr = m_hosts;
    f << arr.dump(2);
}

bool ServerRegistry::add(const std::string& host) {
    std::lock_guard lk(m_mu);
    if (std::find(m_hosts.begin(), m_hosts.end(), host) != m_hosts.end())
        return false;
    m_hosts.push_back(host);
    return true;
}

bool ServerRegistry::remove(const std::string& host) {
    std::lock_guard lk(m_mu);
    auto it = std::find(m_hosts.begin(), m_hosts.end(), host);
    if (it == m_hosts.end()) return false;
    m_hosts.erase(it);
    return true;
}

std::vector<std::string> ServerRegistry::all() const {
    std::lock_guard lk(m_mu);
    return m_hosts;
}

bool ServerRegistry::empty() const {
    std::lock_guard lk(m_mu);
    return m_hosts.empty();
}
