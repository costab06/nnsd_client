#pragma once

#include <cstddef>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

// --- Packet type constants ---
constexpr int COEF_PACKET           = 100;
constexpr int RUN_PACKET            = 101;
constexpr int TRAIN_PACKET          = 102;
constexpr int CONTINUE_TRAINING_PACKET        = 103;
constexpr int TEST_PACKET           = 104;
constexpr int STATS_PACKET          = 105;
constexpr int CANCEL_PACKET         = 106;
constexpr int ERROR_PACKET          = 107;
constexpr int NETFINISHED_PACKET    = 108;
constexpr int NUDGE_PACKET          = 109;
constexpr int SHUTDOWN_PACKET       = 110;
constexpr int REMOVENETWORK_PACKET  = 111;

// --- Completion codes ---
constexpr int FAILURE                    = -1;
constexpr int SUCCESS                    = 0;
constexpr int FOPENERROR                 = 1;
constexpr int FREADERROR                 = 2;
constexpr int FCLOSEERROR                = 3;
constexpr int FILENOTEXISTERROR          = 4;
constexpr int MALLOCERROR                = 5;
constexpr int FWRITEERROR                = 6;
constexpr int PACKETTYPEERROR            = 7;
constexpr int PACKETVALIDATIONERROR      = 8;
constexpr int NETWORKERROR               = 9;
constexpr int CREATEMTXERROR             = 10;
constexpr int DESTROYMTXERROR            = 11;
constexpr int FACTERROR                  = 12;
constexpr int NETWORKCANCELEDERROR       = 13;
constexpr int MATHERROR                  = 14;
constexpr int NETNOTFOUNDERROR           = 15;
constexpr int NETALREADYPROCESSINGERROR  = 16;
constexpr int BEGINTHREADERROR           = 17;
constexpr int MALFORMEDINPUTFILEERROR    = 18;
constexpr int CPUEXECUTIONERROR          = 20;
constexpr int CUDAEXECUTIONERROR         = 21;
constexpr int RPCFUNCERROR               = 19;

constexpr int MAX_LAYERS    = 8;
constexpr std::size_t MAX_PACKET_LENGTH = 16 * 1024 * 1024;
constexpr int NNSD_PORT     = 2122;
constexpr int NNCD_PORT     = 2123;  // Port we listen on for async callbacks

// --- Activation function constants (must match common.h) ---
constexpr int ACTIVATION_SIGMOID    = 0;
constexpr int ACTIVATION_TANH       = 1;
constexpr int ACTIVATION_RELU       = 2;
constexpr int ACTIVATION_LEAKY_RELU = 3;

// Per-GPU breakdown — populated by nnsd servers that support per-GPU reporting.
// Empty on older nnsd versions; the Packet aggregate fields are always present.
struct GpuStats {
    int  index      = 0;
    long vramFreeMB = 0;
    int  utilPct    = 0;
    int  computeSM  = 0;
};

struct Packet {
    int         netID                       = 0;
    int         packetType                  = 0;
    int         ccode                       = 0;
    std::string status;
    std::string src;
    std::string dest;
    std::vector<int> neurons               = std::vector<int>(MAX_LAYERS, 0);
    int         layers                      = 0;
    float       learningRate                = 0.0f;
    float       momentum                    = 0.0f;
    std::vector<double> outputTolerances;
    float       trainingSuccessPercentage   = 0.0f;
    float       nudgeAmount                 = 0.0f;
    int         callbackPort                = 0;      // port client listens on for async callbacks (0 = server default)
    float       weightDecay                 = 0.0f;   // L2 regularisation coefficient (0 = disabled)
    float       dropoutRate                 = 0.0f;   // dropout probability per hidden neuron (0 = disabled)
    int         useAdam                     = 0;      // 1 = Adam optimiser; 0 = SGD + momentum
    float       adamBeta1                   = 0.9f;   // Adam first-moment decay
    float       adamBeta2                   = 0.999f; // Adam second-moment decay
    float       adamEpsilon                 = 1e-8f;  // Adam numerical stability
    int         activationFunction          = 0;      // ACTIVATION_SIGMOID / TANH / RELU / LEAKY_RELU
    std::string mtxfile;
    std::string infile;
    std::string outfile;
    std::string stsfile;
    std::string failedfactsfile;
    int         inputFileHasHeader          = 0;
    int         groundTruthFirst            = 0;  // 1 = label column(s) first, 0 = last (default)
    int         categoricalOutput           = 0;  // 1 = single integer label → one-hot encoding
    int         outputLabelFirst            = 1;  // 1 = predicted label is first output column (default); 0 = last
    float       loadAvg                     = 0.0f;
    long        memFree                     = 0;
    long        swapFree                    = 0;
    int         cpuCount                    = 0;    // logical CPU cores
    int         activeNetworks              = 0;    // networks currently running on this server
    int         gpuCount                    = 0;    // CUDA-capable GPUs
    long        gpuVramFreeMB               = 0;    // free VRAM on least-loaded GPU (MB)
    int         gpuUtilPct                  = 0;    // GPU utilisation % (0-100)
    int         gpuComputeSM                = 0;    // SM compute capability × 10
    int         numInputRows                = 0;
    float       meanSumSquaredError         = 0.0f;
    float       confidenceThreshold                 = 0.95f;
    int         maxEpochs                           = 0;
    double      meanObjectiveLoss                   = 0.0;
    float       percentFactsConfident               = 0.0f;
    float       percentFactsIncorrectAndConfident   = 0.0f;
    float       percentFactsCorrectAndConfident     = 0.0f;
    float       percentFactsCorrect         = 0.0f;
    float       mae                         = 0.0f;  // mean absolute error in original output units
    float       rmse                        = 0.0f;  // root mean squared error in original output units
    int         numberOfPasses              = 0;
    std::string timestamp                   = "";
    long        trainingDuration            = 0;
    long        trainingTimeout             = 0;    // server-side hard stop (seconds); 0 = unlimited
    std::vector<GpuStats> perGpuStats;              // per-GPU breakdown; empty on older nnsd

    std::string toJSON() const {
        nlohmann::json j;
        j["netID"]                      = netID;
        j["packetType"]                 = packetType;
        j["ccode"]                      = ccode;
        j["status"]                     = status;
        j["src"]                        = src;
        j["dest"]                       = dest;
        j["neurons"]                    = neurons;
        j["layers"]                     = layers;
        j["learningRate"]               = learningRate;
        j["momentum"]                   = momentum;
        if (!outputTolerances.empty()) j["outputTolerances"] = outputTolerances;
        j["trainingSuccessPercentage"]  = trainingSuccessPercentage;
        j["nudgeAmount"]                = nudgeAmount;
        j["callbackPort"]               = callbackPort;
        j["weightDecay"]                = weightDecay;
        j["dropoutRate"]                = dropoutRate;
        j["useAdam"]                    = useAdam;
        j["adamBeta1"]                  = adamBeta1;
        j["adamBeta2"]                  = adamBeta2;
        j["adamEpsilon"]                = adamEpsilon;
        j["activationFunction"]         = activationFunction;
        j["mtxfile"]                    = mtxfile;
        j["infile"]                     = infile;
        j["outfile"]                    = outfile;
        j["stsfile"]                    = stsfile;
        j["failedfactsfile"]            = failedfactsfile;
        j["inputFileHasHeader"]         = inputFileHasHeader;
        j["groundTruthFirst"]           = groundTruthFirst;
        j["categoricalOutput"]          = categoricalOutput;
        j["outputLabelFirst"]           = outputLabelFirst;
        j["loadAvg"]                    = loadAvg;
        j["memFree"]                    = memFree;
        j["swapFree"]                   = swapFree;
        j["cpuCount"]                   = cpuCount;
        j["activeNetworks"]             = activeNetworks;
        j["gpuCount"]                   = gpuCount;
        j["gpuVramFreeMB"]              = gpuVramFreeMB;
        j["gpuUtilPct"]                 = gpuUtilPct;
        j["gpuComputeSM"]               = gpuComputeSM;
        j["numInputRows"]               = numInputRows;
        j["meanSumSquaredError"]        = meanSumSquaredError;
        j["confidenceThreshold"] = confidenceThreshold;
        j["maxEpochs"] = maxEpochs;
        j["meanObjectiveLoss"] = meanObjectiveLoss;
        j["percentFactsConfident"] = percentFactsConfident;
        j["percentFactsCorrectAndConfident"] = percentFactsCorrectAndConfident;
        j["percentFactsIncorrectAndConfident"] = percentFactsIncorrectAndConfident;
        j["percentFactsCorrect"]        = percentFactsCorrect;
        j["mae"]                        = mae;
        j["rmse"]                       = rmse;
        j["numberOfPasses"]             = numberOfPasses;
        j["timestamp"]                  = timestamp;
        j["trainingDuration"]           = trainingDuration;
        j["trainingTimeout"]            = trainingTimeout;
        if (!perGpuStats.empty()) {
            nlohmann::json gpuArr = nlohmann::json::array();
            for (auto& g : perGpuStats) {
                gpuArr.push_back({
                    {"index",      g.index},
                    {"vramFreeMB", g.vramFreeMB},
                    {"utilPct",    g.utilPct},
                    {"computeSM",  g.computeSM}
                });
            }
            j["perGpuStats"] = std::move(gpuArr);
        }
        return j.dump();
    }

    static Packet fromJSON(const std::string& jsonStr) {
        Packet p;
        auto j = nlohmann::json::parse(jsonStr);
        p.netID                     = j.value("netID", 0);
        p.packetType                = j.value("packetType", 0);
        p.ccode                     = j.value("ccode", 0);
        p.status                    = j.value("status", "");
        p.src                       = j.value("src", "");
        p.dest                      = j.value("dest", "");
        p.neurons                   = j.value("neurons", std::vector<int>(MAX_LAYERS, 0));
        p.layers                    = j.value("layers", 0);
        p.learningRate              = j.value("learningRate", 0.0f);
        p.momentum                  = j.value("momentum", 0.0f);
        p.outputTolerances = j.value("outputTolerances", std::vector<double>{});
        p.trainingSuccessPercentage = j.value("trainingSuccessPercentage", 0.0f);
        p.nudgeAmount               = j.value("nudgeAmount", 0.0f);
        p.callbackPort              = j.value("callbackPort", 0);
        p.weightDecay               = j.value("weightDecay", 0.0f);
        p.dropoutRate               = j.value("dropoutRate", 0.0f);
        p.useAdam                   = j.value("useAdam", 0);
        p.adamBeta1                 = j.value("adamBeta1", 0.9f);
        p.adamBeta2                 = j.value("adamBeta2", 0.999f);
        p.adamEpsilon               = j.value("adamEpsilon", 1e-8f);
        p.activationFunction        = j.value("activationFunction", 0);
        p.mtxfile                   = j.value("mtxfile", "");
        p.infile                    = j.value("infile", "");
        p.outfile                   = j.value("outfile", "");
        p.stsfile                   = j.value("stsfile", "");
        p.failedfactsfile           = j.value("failedfactsfile", "");
        p.inputFileHasHeader        = j.value("inputFileHasHeader", 0);
        p.groundTruthFirst          = j.value("groundTruthFirst", 0);
        p.categoricalOutput         = j.value("categoricalOutput", 0);
        p.outputLabelFirst          = j.value("outputLabelFirst", 1);
        p.loadAvg                   = j.value("loadAvg", 0.0f);
        p.memFree                   = j.value("memFree", 0L);
        p.swapFree                  = j.value("swapFree", 0L);
        p.cpuCount                  = j.value("cpuCount", 0);
        p.activeNetworks            = j.value("activeNetworks", 0);
        p.gpuCount                  = j.value("gpuCount", 0);
        p.gpuVramFreeMB             = j.value("gpuVramFreeMB", 0L);
        p.gpuUtilPct                = j.value("gpuUtilPct", 0);
        p.gpuComputeSM              = j.value("gpuComputeSM", 0);
        p.numInputRows              = j.value("numInputRows", 0);
        p.meanSumSquaredError       = j.value("meanSumSquaredError", 0.0f);
        p.confidenceThreshold = j.value("confidenceThreshold", 0.95f);
        p.maxEpochs = j.value("maxEpochs", 0);
        p.meanObjectiveLoss = j.value("meanObjectiveLoss", 0.0);
        p.percentFactsConfident = j.value("percentFactsConfident", 0.0f);
        p.percentFactsCorrectAndConfident = j.value("percentFactsCorrectAndConfident", 0.0f);
        p.percentFactsIncorrectAndConfident = j.value("percentFactsIncorrectAndConfident", 0.0f);
        p.percentFactsCorrect       = j.value("percentFactsCorrect", 0.0f);
        p.mae                       = j.value("mae",  0.0f);
        p.rmse                      = j.value("rmse", 0.0f);
        p.numberOfPasses            = j.value("numberOfPasses", 0);
        p.timestamp                 = j.value("timestamp", "");
        p.trainingDuration          = j.value("trainingDuration", 0L);
        p.trainingTimeout           = j.value("trainingTimeout",  0L);
        if (j.contains("perGpuStats") && j["perGpuStats"].is_array()) {
            for (auto& g : j["perGpuStats"]) {
                GpuStats gs;
                gs.index      = g.value("index",      0);
                gs.vramFreeMB = g.value("vramFreeMB",  0L);
                gs.utilPct    = g.value("utilPct",     0);
                gs.computeSM  = g.value("computeSM",   0);
                p.perGpuStats.push_back(gs);
            }
        }
        return p;
    }

    std::string packetTypeName() const {
        switch (packetType) {
            case COEF_PACKET:           return "COEF";
            case RUN_PACKET:            return "RUN";
            case TRAIN_PACKET:          return "TRAIN";
            case CONTINUE_TRAINING_PACKET:        return "CONTINUE_TRAINING";
            case TEST_PACKET:           return "TEST";
            case STATS_PACKET:          return "STATS";
            case CANCEL_PACKET:         return "CANCEL";
            case ERROR_PACKET:          return "ERROR";
            case NETFINISHED_PACKET:    return "NETFINISHED";
            case NUDGE_PACKET:          return "NUDGE";
            case SHUTDOWN_PACKET:       return "SHUTDOWN";
            case REMOVENETWORK_PACKET:  return "REMOVENETWORK";
            default:                    return "UNKNOWN(" + std::to_string(packetType) + ")";
        }
    }
};
