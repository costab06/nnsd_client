#include "Config.h"
#include "HttpServer.h"
#include <iostream>

int main(int argc, char* argv[]) {
    ClientConfig cfg = loadConfig();

    // Optional overrides: <host> [interface]
    if (argc > 1) { cfg.serverHosts.clear(); cfg.serverHosts.push_back(argv[1]); }
    if (argc > 2) cfg.localInterface = argv[2];

    std::cerr << "[nnsd_client] " << cfg.serverHosts.size()
              << " nnsd server(s) configured\n";
    for (const auto& h : cfg.serverHosts)
        std::cerr << "              " << h << "\n";

    try {
        HttpServer server(std::move(cfg));
        server.run();
    } catch (const std::exception& e) {
        std::cerr << "[nnsd_client] fatal: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
