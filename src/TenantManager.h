#pragma once

#include <string>
#include <vector>

struct Tenant {
    std::string id;
    std::string name;
    std::string apiKey;
    std::string dataRoot;          // nnsd path prefix, e.g. "/acme"; empty = no restriction (admin)
    int         maxConcurrentJobs = 10;
    bool        isAdmin           = false;
};

class TenantManager {
public:
    // Load tenant list from a JSON file.
    // Returns true on success.  On failure the list stays empty.
    bool load(const std::string& path);

    // Authenticate a raw API key (the value after "Bearer ").
    // Returns nullptr if the key is invalid.
    const Tenant* authenticate(const std::string& apiKey) const;

    // True when no tenants were loaded (single-tenant / open mode).
    bool empty() const { return m_tenants.empty(); }

private:
    std::vector<Tenant> m_tenants;
};
