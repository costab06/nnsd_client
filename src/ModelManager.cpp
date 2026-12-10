#include "ModelManager.h"

#include <algorithm>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <sys/stat.h>

using json = nlohmann::json;

// ── ModelEntry ────────────────────────────────────────────────────────────────

json ModelEntry::toJSON() const {
    json j;
    j["name"]       = name;
    j["trained"]    = trained;
    j["categorical"] = categorical;
    j["problem"] = problem;
    j["neurons"] = neurons;
    if (!neurons.empty())
        j["inputDim"] = neurons.front();
    if (trained) {
        j["lastAccuracy"]  = lastAccuracy;
        j["lastTrainDate"] = lastTrainDate;
    }
    return j;
}

// ── ModelManager ──────────────────────────────────────────────────────────────

ModelManager::ModelManager(const std::string& stateDir,
                            const std::string& mountPoint,
                            std::atomic<int>&  nextNetID)
    : m_stateDir(stateDir), m_mountPoint(mountPoint), m_nextNetID(nextNetID) {}

std::string ModelManager::modelsJsonPath() const {
    return m_stateDir + "/models.json";
}

std::string ModelManager::modelDir() const {
    return m_mountPoint + "/models";
}

std::string ModelManager::toRelPath(const std::string& absPath) const {
    if (absPath.size() > m_mountPoint.size() &&
        absPath.substr(0, m_mountPoint.size()) == m_mountPoint)
        return absPath.substr(m_mountPoint.size());
    return absPath;
}

void ModelManager::ensureModelDir() const {
    std::string dir = modelDir();
    mkdir(dir.c_str(), 0755);
}

int ModelManager::nextInferenceNetID() {
    // Assigns IDs in the 100000+ range so they never collide with training IDs.
    // m_nextInferenceID is initialised past any IDs loaded from models.json,
    // preventing collisions after a restart.
    return m_nextInferenceID++;
}

// ── Persistence ──────────────────────────────────────────────────────────────

void ModelManager::load() {
    std::lock_guard lk(m_mu);
    std::ifstream f(modelsJsonPath());
    if (!f.is_open()) return;
    try {
        json j = json::parse(f);
        for (const auto& item : j) {
            ModelEntry e;
            e.problem = item.value("problem", json(nullptr));
            e.name               = item.value("name",               "");
            e.mtxFile            = item.value("mtxFile",            "");
            e.stsFile            = item.value("stsFile",            "");
            e.predInFile         = item.value("predInFile",         "");
            e.predOutFile        = item.value("predOutFile",        "");
            e.categorical        = item.value("categorical",        true);
            e.groundTruthFirst   = item.value("groundTruthFirst",   true);
            e.inputFileHasHeader = item.value("inputFileHasHeader", false);
            e.dropoutRate        = item.value("dropoutRate",        0.0f);
            e.activationFunction = item.value("activationFunction", 0);
            e.inferenceNetID     = item.value("inferenceNetID",     0);
            e.trained            = item.value("trained",            false);
            e.lastAccuracy       = item.value("lastAccuracy",       0.0f);
            e.lastTrainDate      = item.value("lastTrainDate",      "");
            e.tenantId           = item.value("tenantId",           "");
            if (item.contains("neurons") && item["neurons"].is_array())
                e.neurons = item["neurons"].get<std::vector<int>>();
            m_entries.push_back(std::move(e));
        }
        // Advance the inference counter past any IDs already in use so a
        // restart never issues an ID that a live model already holds.
        for (const auto& e : m_entries)
            if (e.inferenceNetID >= m_nextInferenceID)
                m_nextInferenceID = e.inferenceNetID + 1;
        std::cerr << "[models] loaded " << m_entries.size() << " model(s)\n";
    } catch (const std::exception& ex) {
        std::cerr << "[models] models.json parse error: " << ex.what() << "\n";
    }
}

void ModelManager::save() const {
    std::lock_guard lk(m_mu);
    json arr = json::array();
    for (const auto& e : m_entries) {
        arr.push_back({
            {"name",               e.name},
            {"mtxFile",           e.mtxFile},
            {"stsFile",           e.stsFile},
            {"predInFile",        e.predInFile},
            {"predOutFile",       e.predOutFile},
            {"neurons",           e.neurons},
            {"categorical",       e.categorical},
            {"groundTruthFirst",  e.groundTruthFirst},
            {"inputFileHasHeader",e.inputFileHasHeader},
            {"dropoutRate",        e.dropoutRate},
            {"activationFunction", e.activationFunction},
            {"inferenceNetID",    e.inferenceNetID},
            {"trained",           e.trained},
            {"lastAccuracy",      e.lastAccuracy},
            {"lastTrainDate",     e.lastTrainDate},
            {"tenantId",          e.tenantId},
            {"problem", e.problem},
        });
    }
    const auto temporary = modelsJsonPath() + ".tmp";
    std::ofstream f(temporary, std::ios::trunc);
    f << arr.dump(2);
    f.close();
    std::error_code error;
    if (f) std::filesystem::rename(temporary, modelsJsonPath(), error);
    if (!f || error)
        std::cerr << "[models] failed to replace " << modelsJsonPath() << "\n";

}

// ── Accessors ─────────────────────────────────────────────────────────────────

ModelEntry ModelManager::find(const std::string& name) const {
    std::lock_guard lk(m_mu);
    for (const auto& e : m_entries)
        if (e.name == name) return e;
    return {};   // empty name signals "not found"
}

std::vector<ModelEntry> ModelManager::all(const std::string& tenantId,
                                           bool isAdmin) const {
    std::lock_guard lk(m_mu);
    std::vector<ModelEntry> out;
    for (const auto& e : m_entries) {
        if (!isAdmin && !tenantId.empty() && e.tenantId != tenantId) continue;
        out.push_back(e);
    }
    return out;
}

ModelEntry ModelManager::ensure(const std::string& name,
                                 const std::string& tenantId) {
    std::lock_guard lk(m_mu);
    for (const auto& e : m_entries)
        if (e.name == name) return e;

    ModelEntry e;
    e.name             = name;
    e.tenantId         = tenantId;
    e.inferenceNetID   = nextInferenceNetID();
    e.mtxFile    = modelDir() + "/" + name + ".mtx";
    e.stsFile    = modelDir() + "/" + name + "_sts.csv";
    e.predInFile  = modelDir() + "/" + name + "_pred_in.csv";
    e.predOutFile = modelDir() + "/" + name + "_pred_out.csv";
    m_entries.push_back(e);
    return e;
}

void ModelManager::update(const std::string& name,
                           std::function<void(ModelEntry&)> fn) {
    std::lock_guard lk(m_mu);
    for (auto& e : m_entries)
        if (e.name == name) { fn(e); return; }
}

void ModelManager::remove(const std::string& name) {
    std::lock_guard lk(m_mu);
    m_entries.erase(
        std::remove_if(m_entries.begin(), m_entries.end(),
                       [&](const ModelEntry& e){ return e.name == name; }),
        m_entries.end());
}

// ── Static helpers ────────────────────────────────────────────────────────────

std::vector<int> ModelManager::autoPyramid(int inputDim) {
    std::vector<int> neurons = {inputDim};
    int cur = inputDim;
    while (cur > 32) {
        cur /= 4;
        neurons.push_back(cur);
    }
    neurons.push_back(1);  // binary output
    return neurons;
}

int ModelManager::detectInputDim(const std::string& absPath,
                                  bool hasHeader,
                                  bool labelFirst) {
    std::ifstream f(absPath);
    if (!f.is_open()) return -1;
    std::string line;
    if (hasHeader && !std::getline(f, line)) return -1;
    if (!std::getline(f, line)) return -1;
    int commas = static_cast<int>(std::count(line.begin(), line.end(), ','));
    int totalCols = commas + 1;
    // If the label column is included in the file, subtract it.
    return labelFirst ? totalCols - 1 : totalCols;
}
