#pragma once

#include <atomic>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

// Represents one named, managed model.
// The domain site knows only the model's `name`; everything else is internal.
struct ModelEntry {
    std::string      name;
    std::string      mtxFile;            // absolute path to weight matrix
    std::string      stsFile;            // absolute path to stats CSV
    std::string      predInFile;         // absolute path, temp file for predict input
    std::string      predOutFile;        // absolute path, temp file for predict output
    std::vector<int> neurons;            // full architecture: [inputDim, ..., outputDim]
    bool             categorical        = true;
    bool             groundTruthFirst   = true;
    bool             inputFileHasHeader = false;
    float            dropoutRate        = 0.0f;
    int              activationFunction = 0;   // ACTIVATION_SIGMOID / TANH / RELU / LEAKY_RELU
    int              inferenceNetID     = 0;   // reserved netID for predict calls
    bool             trained            = false;
    float            lastAccuracy       = 0.f;
    std::string      lastTrainDate;
    std::string      tenantId;
    nlohmann::json   problem = nullptr; // immutable registered business contract

    nlohmann::json toJSON() const;
};

class ModelManager {
public:
    // stateDir: where models.json is written (usually binary directory)
    // mountPoint: nnsd data root (model files live at mountPoint/models/)
    // nextNetID: shared counter owned by HttpServer (for training netIDs)
    ModelManager(const std::string& stateDir,
                 const std::string& mountPoint,
                 std::atomic<int>&  nextNetID);

    void load();
    void save() const;

    // Ensure the models directory exists on disk.
    void ensureModelDir() const;

    // Returns a copy; empty name means "not found".
    ModelEntry        find(const std::string& name) const;
    std::vector<ModelEntry> all(const std::string& tenantId = "",
                                bool isAdmin = true) const;

    // Create entry if absent, then return updated copy.
    // Does NOT persist — caller must call save().
    ModelEntry ensure(const std::string& name,
                      const std::string& tenantId);

    void update(const std::string& name,
                std::function<void(ModelEntry&)> fn);

    void remove(const std::string& name);

    // Returns the models/ directory path.
    std::string modelDir() const;

    // Derive the nnsd-relative path from an absolute path.
    std::string toRelPath(const std::string& absPath) const;

    // Auto-select a pyramid neuron layout from input dimension.
    // Result always ends with 1 (binary output).
    // Examples: 2048→[2048,512,128,32,1], 100→[100,25,1], 10→[10,1]
    static std::vector<int> autoPyramid(int inputDim);

    // Read the first data row of a CSV to count feature columns.
    // Returns -1 on failure.
    static int detectInputDim(const std::string& absPath,
                               bool hasHeader,
                               bool labelFirst);

private:
    std::string       m_stateDir;
    std::string       m_mountPoint;
    std::atomic<int>& m_nextNetID;

    mutable std::mutex      m_mu;
    std::vector<ModelEntry> m_entries;
    int                     m_nextInferenceID = 100001;  // bumped past any loaded IDs in load()

    std::string modelsJsonPath() const;
    int nextInferenceNetID();  // called under m_mu
};
