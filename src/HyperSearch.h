#pragma once

#include "ModelManager.h"
#include "Packet.h"

#include <nlohmann/json.hpp>
#include <string>
#include <vector>

// Statistics derived from a training file — drives heuristic selection.
struct DatasetStats {
    int   N              = 0;      // row count
    int   F              = 0;      // input feature columns
    int   nOut           = 1;      // output columns (network output dimension)
    float positiveRate   = 0.5f;   // fraction of label=1 rows (categorical only)
    float imbalanceRatio = 1.0f;   // max(pos,neg) / min(pos,neg)
    bool  categorical    = true;
};

// One candidate configuration to train and evaluate.
struct TrialConfig {
    std::vector<int> neurons;
    float dropoutRate               = 0.0f;
    int   activationFunction        = ACTIVATION_SIGMOID;
    float trainingSuccessPercentage = 90.0f;
    float weightDecay               = 1e-4f;
    long  timeout                   = 300;
    std::string label;             // human-readable description for WS progress messages
};

class HyperSearch {
public:
    // Scan the training file and return dataset statistics.
    // Returns a zero-N stats on any read failure.
    static DatasetStats analyzeFile(const std::string& absPath,
                                    bool hasHeader,
                                    bool labelFirst,
                                    bool categorical, int outputCount = 1);

    // Build up to maxTrials trial configurations.
    //
    // Free dimensions are those absent from callerBody; fixed dimensions come
    // from the caller.  If callerBody contains ALL hyperparameter fields the
    // first trial reproduces the caller's exact params and remaining slots vary
    // around it.  If callerBody contains NONE they are all derived from stats.
    static std::vector<TrialConfig> buildTrials(const DatasetStats& stats,
                                                const nlohmann::json& callerBody,
                                                int maxTrials = 10);

private:
    // Architecture builders — preserve the network output dimension.
    static std::vector<int> makeSmallArch(int F, int nOut);
    static std::vector<int> makeMediumArch(int F, int nOut);

    static const char* activationName(int fn);
};
