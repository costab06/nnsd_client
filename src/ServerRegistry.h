#pragma once

#include <mutex>
#include <string>
#include <vector>

// Thread-safe, persistent list of nnsd server hosts.
// Seeded from nnsd_client.conf at startup; mutable at runtime via API.
class ServerRegistry {
public:
    // Seed with hosts from static config (called once at startup).
    void seed(const std::vector<std::string>& hosts);

    // Merge additional hosts from a JSON file (e.g. servers.json).
    // Missing file is silently ignored.
    void load(const std::string& path);

    // Persist current list to a JSON file.
    void save(const std::string& path) const;

    // Returns false if the host is already registered.
    bool add(const std::string& host);

    // Returns false if the host was not found.
    bool remove(const std::string& host);

    std::vector<std::string> all() const;

    bool empty() const;

private:
    mutable std::mutex       m_mu;
    std::vector<std::string> m_hosts;  // deduplicated, insertion-ordered
};
