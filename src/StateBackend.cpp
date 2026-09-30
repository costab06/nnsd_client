#include "HttpServer.h"   // pulls in IStateBackend + TrainingRun

#include <nlohmann/json.hpp>

#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using json = nlohmann::json;

// Safety margin added to `allocated` when persisting nextNetID.
// If nnsd_client crashes while IDs in [allocated-N, allocated] are still in
// flight, restarting at allocated+kMargin skips past all of them.
static constexpr int kNetIDMargin = 1000;

// ── FileStateBackend ──────────────────────────────────────────────────────────

class FileStateBackend : public IStateBackend {
public:
    explicit FileStateBackend(std::string dir) : m_dir(std::move(dir)) {}

    // ── History ───────────────────────────────────────────────────────────────

    std::vector<TrainingRun> loadHistory() override {
        std::vector<TrainingRun> out;
        std::ifstream f(m_dir + "/training_history.json");
        if (!f) return out;
        try {
            for (auto& j : json::parse(f)) {
                TrainingRun r;
                r.id            = j.value("id",           0);
                r.startTime     = j.value("startTime",    "");
                r.endTime       = j.value("endTime",      "");
                r.netID         = j.value("netID",        0);
                r.server        = j.value("server",       "");
                r.infile        = j.value("infile",       "");
                r.mtxfile       = j.value("mtxfile",      "");
                r.neurons       = j.value("neurons",      std::vector<int>{});
                r.useAdam       = j.value("useAdam",      false);
                r.learningRate  = j.value("learningRate", 0.f);
                r.finalAccuracy = j.value("finalAccuracy", 0.f);
                r.passes        = j.value("passes",       0);
                r.success       = j.value("success",      false);
                r.valFile       = j.value("valFile",      "");
                r.confusionMatrix = j.value("confusion",  json(nullptr));
                r.tenantId      = j.value("tenantId",     "");
                out.push_back(std::move(r));
            }
        } catch (const std::exception& e) {
            std::cerr << "[state] failed to load history: " << e.what() << "\n";
        }
        return out;
    }

    void saveHistory(const std::vector<TrainingRun>& runs) override {
        std::ofstream f(m_dir + "/training_history.json");
        if (!f) {
            std::cerr << "[state] cannot write training_history.json\n";
            return;
        }
        json arr = json::array();
        for (auto& r : runs) arr.push_back(r.toJSON());
        f << arr.dump(2);
    }

    // ── NetID counter ─────────────────────────────────────────────────────────

    int loadNextNetID() override {
        std::ifstream f(m_dir + "/state.json");
        if (!f) return 1;
        try {
            auto j = json::parse(f);
            return j.value("nextNetID", 1);
        } catch (...) {
            return 1;
        }
    }

    void saveNextNetID(int allocated) override {
        std::ofstream f(m_dir + "/state.json");
        if (!f) {
            std::cerr << "[state] cannot write state.json\n";
            return;
        }
        // Persist allocated + margin so a crash-restart skips past in-flight IDs.
        f << json{{"nextNetID", allocated + kNetIDMargin}}.dump(2);
    }

private:
    std::string m_dir;
};

// ── Factory ───────────────────────────────────────────────────────────────────

std::unique_ptr<IStateBackend> makeFileStateBackend(const std::string& dir) {
    return std::make_unique<FileStateBackend>(dir);
}
