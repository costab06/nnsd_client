#include "TenantManager.h"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

using json = nlohmann::json;

bool TenantManager::load(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        std::cerr << "[tenants] " << path << " not found — running in open (no-auth) mode\n";
        return false;
    }
    try {
        auto arr = json::parse(f);
        for (auto& t : arr) {
            Tenant tenant;
            tenant.id       = t.value("id",       "");
            tenant.name     = t.value("name",      "");
            tenant.apiKey   = t.value("apiKey",    "");
            tenant.dataRoot = t.value("dataRoot",  "");
            tenant.maxConcurrentJobs = t.value("maxConcurrentJobs", 10);
            tenant.isAdmin  = t.value("isAdmin",   false);
            if (!tenant.id.empty() && !tenant.apiKey.empty())
                m_tenants.push_back(std::move(tenant));
        }
        std::cerr << "[tenants] loaded " << m_tenants.size() << " tenant(s) from " << path << "\n";
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[tenants] failed to parse " << path << ": " << e.what() << "\n";
        return false;
    }
}

const Tenant* TenantManager::authenticate(const std::string& apiKey) const {
    for (const auto& t : m_tenants)
        if (t.apiKey == apiKey) return &t;
    return nullptr;
}
