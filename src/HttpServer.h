#pragma once

#include "Config.h"
#include "DatasetAnalyzer.h"
#include "HyperSearch.h"
#include "ModelManager.h"
#include "NnsdClient.h"
#include "Packet.h"
#include "RedisStream.h"
#include "ServerRegistry.h"
#include "TenantManager.h"

#include <crow.h>
#include <crow/middlewares/cors.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <limits>
#include <condition_variable>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <vector>

using CrowApp = crow::App<crow::CORSHandler>;

// Forward-declared here; full definition below.
struct TrainingRun;

// ── State backend ─────────────────────────────────────────────────────────────
// Abstract persistence layer.  The default (FileStateBackend) writes JSON files
// to the binary directory.  Future implementations can target Redis, a database,
// or any shared store needed for multi-region deployments.
struct IStateBackend {
    virtual ~IStateBackend() = default;

    virtual std::vector<TrainingRun> loadHistory()                              = 0;
    virtual void                     saveHistory(const std::vector<TrainingRun>&) = 0;

    // Return the first netID that is safe to allocate on startup.
    // Implementations must return a value well above any ID that may still be
    // active in an nnsd server (i.e. they persist lastAllocated + safety_margin).
    virtual int  loadNextNetID()              = 0;
    virtual void saveNextNetID(int allocated) = 0;
};

// Creates a FileStateBackend rooted at `dir` (usually the binary directory).
std::unique_ptr<IStateBackend> makeFileStateBackend(const std::string& dir);

// One training run record kept in memory (and flushed to disk).
struct TrainingRun {
    int         id          = 0;
    std::string startTime;
    std::string endTime;
    int         netID       = 0;
    std::string server;
    std::string infile;
    std::string mtxfile;
    std::vector<int> neurons;
    bool        useAdam     = false;
    float       learningRate = 0.f;
    float       finalAccuracy = 0.f;
    int         passes       = 0;
    bool        success      = false;
    std::string valFile;      // non-empty if val split was applied
    nlohmann::json confusionMatrix;  // null if not computed
    std::string tenantId;     // owner tenant; empty = unscoped (legacy / open mode)
    nlohmann::json toJSON() const;
};

class HttpServer {
public:
    explicit HttpServer(ClientConfig cfg);
    ~HttpServer();

    void run();

private:
    // Per-network state.
    struct NetInfo {
        std::string                            nnsdHost;
        std::set<crow::websocket::connection*> wsClients;
        std::vector<Packet>                    packetBuffer;
        // Preprocessing context — filled when preprocessing was applied at train time.
        std::string  valFile;      // absolute path, empty if no val split
        std::string  pcaFile;      // absolute path, empty if no PCA
        std::string  infileRel;    // original infile (nnsd-relative)
        std::string  mtxfile;      // mtxfile (nnsd-relative)
        bool         gtFirst     = true;
        bool         hasHeader   = false;
        bool         categorical = false;
        int          nOut        = 1;
        int          runID       = 0;   // index into m_history
        bool         cancelled    = false; // set when a cancel request is received
        bool         isValTest    = false; // true for post-training validation test runs
        int          parentNetID  = 0;    // for val tests: training netID to read live WS clients from
        std::string  tenantId;            // owning tenant
        std::string  modelName;           // non-empty if this is a named-model train job
        ModelEntry trainingModel;       // proposed metadata, published on successful completion
        // Hyperparameter search fields (non-empty/non-zero when this is a search trial or its val test)
        std::string  searchModelName;     // model name of the owning search session
        int          searchAnchorID  = 0; // virtual netID clients subscribe to for the whole search
        int          searchTrialIdx  = -1;// trial index (set on both training and val-test entries)
    };

    // One active hyperparameter search session (one per model, keyed by model name).
    struct SearchSession {
        std::string              modelName;
        std::vector<TrialConfig> trials;
        std::vector<double> outputTolerances;
        int maxEpochs = 0;
        double elapsedLimit = std::numeric_limits<double>::infinity();
        double serverLimit = std::numeric_limits<double>::infinity();
        double serverSeconds = 0;
        std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
        std::chrono::steady_clock::time_point dispatched = started;
        double remaining() const {
            return std::min(elapsedLimit - std::chrono::duration<double>(
                std::chrono::steady_clock::now() - started).count(), serverLimit - serverSeconds);
        }
        void charge() {
            serverSeconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - dispatched).count();
        }
        float confidenceThreshold = 0.95f;
        int                      nextTrial      = 0;   // index of next trial to START
        int                      completedTrials= 0;   // trials that have FINISHED (any outcome)
        float                    bestScore      = -1e30f; // engine percentFactsCorrect for every task
        int                      bestIdx        = -1;
        std::string              finalMtxRel;   // nnsd-relative path of the final model file
        std::string              valFileRel;    // nnsd-relative validation file (empty = none)
        std::string              stsRel;
        std::string              infileRel;
        bool                     categorical    = true;
        bool                     groundTruthFirst = true;
        bool                     hasHeader      = false;
        std::string              nnsdHost;
        int                      anchorNetID    = -1;  // stable netID for WS subscription
    };

    // Used to block a predict/validation request until nnsd signals completion.
    struct RunWaiter {
        Packet result;
        bool                    done       = false;
        bool                    success    = false;
        float                   pctCorrect = 0.0f;
        float                   mse        = 0.0f;
        int                     numRows    = 0;
        std::condition_variable cv;
        std::mutex              mu;
    };

    ClientConfig    m_cfg;
    TenantManager   m_tenants;
    ServerRegistry  m_registry;
    std::atomic<int> m_nextNetID{1};  // auto-increments for tenant netID allocation
    ModelManager    m_models;
    std::mutex m_modelRequestsMu; // serialize named-model request admission

    std::unique_ptr<NnsdClient>                  m_listener;
    std::unique_ptr<RedisStreamPublisher>         m_redisPub;
    std::unique_ptr<RedisStreamConsumer>          m_redisCon;
    std::map<int, NetInfo>                        m_networks;
    std::map<crow::websocket::connection*, int>   m_connNetID;
    std::mutex                                    m_networksMu;

    // Blocking predict: waiter map keyed by inference netID.
    std::map<int, std::shared_ptr<RunWaiter>> m_runWaiters;
    std::mutex                                m_runWaitersMu;

    // Hyperparameter search sessions: one per model name.
    std::map<std::string, SearchSession>      m_searchSessions;
    std::mutex                                m_searchMu;

    std::unique_ptr<IStateBackend> m_state;

    // Training history (in-memory; persisted via m_state).
    std::vector<TrainingRun>  m_history;
    std::mutex                m_historyMu;
    void loadHistory();   // loads history and nextNetID from m_state
    void saveHistory();   // saves history and nextNetID via m_state (call under m_historyMu)
    int  addRun(TrainingRun r);        // appends, returns id
    void updateRun(int id, std::function<void(TrainingRun&)> fn);

    // ── helpers ─────────────────────────────────────────────────────────────
    float       serverScore(const Packet& r) const;
    std::string selectServer();

    std::unique_ptr<NnsdClient> makeClient(const std::string& host) const;

    void onAsyncPacket(const Packet& p);

    // Broadcast arbitrary JSON to all WS clients watching netID.
    void broadcastJSON(int netID, const nlohmann::json& msg);

    void setupRoutes(CrowApp& app);

    // Auth: returns 401 response if the request fails authentication, otherwise
    // sets `tenant` and returns nullopt.  When no tenants are configured,
    // always succeeds with a pass-through (open-mode) tenant.
    std::optional<crow::response> checkAuth(const crow::request& req,
                                            const Tenant*& tenant) const;

    // Join tenant->dataRoot with a user-supplied nnsd-relative path,
    // normalising away any ".." traversal attempts.
    std::string tenantPath(const Tenant& tenant,
                           const std::string& userPath) const;

    crow::response handleTraining(const crow::request& req, bool continuing,
                                        const Tenant& tenant);
    crow::response handleTest    (const crow::request& req, const Tenant& tenant);
    crow::response handleRun     (const crow::request& req, const Tenant& tenant);
    crow::response handleAnalyze (const crow::request& req, const Tenant& tenant);
    crow::response handlePrepare (const crow::request& req, const Tenant& tenant);

    // Named-model API: domain sites submit tabular data by model name,
    // with no knowledge of netIDs, neurons, file paths, or hyperparameters.
    crow::response handleModelTrain  (const std::string& name,
                                      const crow::request& req,
                                      const Tenant& tenant);
    crow::response handleModelTest(const std::string& name, const crow::request& req, const Tenant& tenant);
    crow::response handleModelPredict(const std::string& name,
                                      const crow::request& req,
                                      const Tenant& tenant);
    crow::response handleModelHistory(const std::string& name,
                                      const Tenant& tenant);

    // Hyperparameter search helpers.
    // startSearchTrial reads the session's next pending trial and dispatches it to nnsd.
    // retryCount tracks how many times the current trial has been retried due to nnsd busy.
    void startSearchTrial(const std::string& modelName, int retryCount = 0);
    // advanceSearch is called when a trial completes (NETFINISHED or ERROR, or ack failure).
    void advanceSearch(const std::string& modelName, int trialIdx,
                       const Packet& p, bool success);
    // finalizeSearch copies the best model, updates the registry, and cleans up.
    void finalizeSearch(const std::string& modelName);
};
