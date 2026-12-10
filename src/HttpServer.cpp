#include "HttpServer.h"
#include "PredictionOutput.h"
#include "BusinessProblem.h"
#include <cmath>
#include <cstdlib>
#include <limits>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <chrono>
#include <climits>
#include <ctime>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>

using json = nlohmann::json;

// Parse the public business contract using the existing domain validator.
static modeling::BusinessProblem parseProblem(const json& j) {
    using namespace modeling;
    BusinessProblem p;
    const auto task = j.at("task").get<std::string>();
    if (task == "regression") p.task = TaskType::Regression;
    else if (task == "binary") p.task = TaskType::BinaryClassification;
    else if (task == "multiclass") p.task = TaskType::MulticlassClassification;
    else throw std::invalid_argument("unknown task");
    const auto& d = j.at("datasets");
    p.datasets = {d.at("training"), d.at("validation"), d.at("testing")};
    const auto& s = j.at("schema");
    p.schema.inputNames = s.at("inputNames").get<std::vector<std::string>>();
    p.schema.targetNames = s.at("targetNames").get<std::vector<std::string>>();
    p.schema.classNames = s.value("classNames", std::vector<std::string>{});
    p.schema.hasHeader = s.value("hasHeader", false);
    const auto position = s.value("targetPosition", std::string("first"));
    if (position != "first" && position != "last") throw std::invalid_argument("invalid targetPosition");
    p.schema.targetPosition = position == "first" ? TargetPosition::First : TargetPosition::Last;
    const auto& c = j.at("success");
    p.success.minimumCorrectPercentage = c.at("minimumCorrectPercentage");
    p.success.absoluteOutputTolerances = c.value("absoluteOutputTolerances", std::vector<double>{});
    const auto& b = j.at("budget");
    p.budget = {b.at("maximumCandidates"), b.at("maximumConcurrentCandidates"),
                b.at("maximumElapsedSeconds"), b.at("maximumServerSeconds")};
    return p;
}

static bool validModelName(const std::string& name) {
    return !name.empty() && name.size() <= 100 && name.find_first_not_of(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") == std::string::npos;
}

// ─── Logging helper ───────────────────────────────────────────────────────────
// Writes a timestamped line to stderr.  All [nnsd_client] log output uses this
// so every line has a consistent "HH:MM:SS [tag] message" format that is easy
// to grep and correlate with the nnsd log.
static void logLine(const std::string& tag, const std::string& msg) {
    auto now = std::chrono::system_clock::now();
    std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
    localtime_r(&t, &tm);
    char ts[12];
    std::strftime(ts, sizeof(ts), "%H:%M:%S", &tm);
    std::cerr << ts << " [" << tag << "] " << msg << "\n";
}

// ─── TrainingRun JSON ─────────────────────────────────────────────────────────

json TrainingRun::toJSON() const {
    return {
        {"id",            id},
        {"startTime",     startTime},
        {"endTime",       endTime},
        {"netID",         netID},
        {"server",        server},
        {"infile",        infile},
        {"mtxfile",       mtxfile},
        {"neurons",       neurons},
        {"useAdam",       useAdam},
        {"learningRate",  learningRate},
        {"finalAccuracy", finalAccuracy},
        {"passes",        passes},
        {"success",       success},
        {"valFile",       valFile},
        {"confusion",     confusionMatrix},
        {"tenantId",      tenantId}
    };
}

static std::string nowISO() {
    auto t  = std::chrono::system_clock::now();
    auto tt = std::chrono::system_clock::to_time_t(t);
    struct tm buf{};
    gmtime_r(&tt, &buf);
    std::ostringstream ss;
    ss << std::put_time(&buf, "%Y-%m-%dT%H:%M:%SZ");
    return ss.str();
}

// ---------------------------------------------------------------------------
// Construction / destruction
// ---------------------------------------------------------------------------

HttpServer::HttpServer(ClientConfig cfg)
    : m_cfg(std::move(cfg))
    , m_models(binaryDir(), m_cfg.mountPoint, m_nextNetID)
{
    m_state = makeFileStateBackend(binaryDir());
    m_tenants.load(binaryDir() + "/tenants.json");

    // Server registry: seed from static config, then overlay servers.json.
    m_registry.seed(m_cfg.serverHosts);
    m_registry.load(binaryDir() + "/servers.json");
    logLine("nnsd_client", std::to_string(m_registry.all().size()) + " server host(s)");

    // Named-model registry.
    m_models.ensureModelDir();
    m_models.load();
    logLine("nnsd_client", std::to_string(m_models.all().size()) + " model(s) in registry");

    // Redis Stream publisher (TCP listener → Redis) and consumer (Redis → onAsyncPacket).
    m_redisPub = std::make_unique<RedisStreamPublisher>(
        m_cfg.redisHost, m_cfg.redisPort, m_cfg.redisStream);
    m_redisCon = std::make_unique<RedisStreamConsumer>(
        m_cfg.redisHost, m_cfg.redisPort,
        m_cfg.redisStream, m_cfg.redisGroup,
        [this](const Packet& p) { onAsyncPacket(p); });

    // A single NnsdClient owns the async TCP callback listener.
    // Packets received via TCP are forwarded into the Redis stream.
    m_listener = std::make_unique<NnsdClient>(
        "127.0.0.1", m_cfg.serverPort, m_cfg.localInterface);

    m_listener->startAsyncListener(
        [this](const Packet& p) { m_redisPub->publish(p); },
        m_cfg.listenPort);
    m_redisCon->start();

    logLine("nnsd_client", "async callback listener on port " +
            std::to_string(m_listener->callbackPort()) + " → Redis stream " + m_cfg.redisStream);

    loadHistory();
    logLine("nnsd_client", std::to_string(m_history.size()) + " training run(s) in history");
}

HttpServer::~HttpServer() {
    m_listener->stopAsyncListener();
    if (m_redisCon) m_redisCon->stop();
}

// ─── Training history ─────────────────────────────────────────────────────────

void HttpServer::loadHistory() {
    std::lock_guard lk(m_historyMu);
    m_history = m_state->loadHistory();
    int savedNext = m_state->loadNextNetID();
    m_nextNetID.store(savedNext, std::memory_order_relaxed);
}

void HttpServer::saveHistory() {
    // Caller must hold m_historyMu.
    m_state->saveHistory(m_history);
    m_state->saveNextNetID(m_nextNetID.load(std::memory_order_relaxed));
}

int HttpServer::addRun(TrainingRun r) {
    std::lock_guard lk(m_historyMu);
    r.id = m_history.empty() ? 1 : m_history.back().id + 1;
    m_history.push_back(r);
    saveHistory();
    return r.id;
}

void HttpServer::updateRun(int id, std::function<void(TrainingRun&)> fn) {
    std::lock_guard lk(m_historyMu);
    for (auto& r : m_history)
        if (r.id == id) { fn(r); break; }
    saveHistory();
}

// ─── Broadcast arbitrary JSON to WS clients ───────────────────────────────────

void HttpServer::broadcastJSON(int netID, const json& msg) {
    std::set<crow::websocket::connection*> clients;
    {
        std::lock_guard lk(m_networksMu);
        auto it = m_networks.find(netID);
        if (it == m_networks.end()) return;
        clients = it->second.wsClients;
    }
    std::string s = msg.dump();
    for (auto* conn : clients)
        try { conn->send_text(s); } catch (...) {}
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

void HttpServer::run() {
    CrowApp app;

    auto& cors = app.get_middleware<crow::CORSHandler>();
    cors.global()
        .origin("*")
        .methods("GET"_method, "POST"_method, "DELETE"_method, "OPTIONS"_method)
        .headers("Content-Type", "Authorization");

    setupRoutes(app);

#ifdef NNSD_HAVE_TLS
    if (m_cfg.tlsEnabled) {
        if (m_cfg.tlsCertFile.empty() || m_cfg.tlsKeyFile.empty())
            throw std::runtime_error(
                "[nnsd_client] tlsEnabled=true but tlsCertFile or tlsKeyFile not set");
        logLine("nnsd_client", "HTTPS on port " + std::to_string(m_cfg.httpPort) +
                "  cert=" + m_cfg.tlsCertFile);
        app.port(m_cfg.httpPort)
           .ssl_file(m_cfg.tlsCertFile, m_cfg.tlsKeyFile)
           .multithreaded()
           .run();
        return;
    }
#else
    if (m_cfg.tlsEnabled)
        logLine("nnsd_client", "WARNING: tlsEnabled=true but binary compiled without OpenSSL — running HTTP");
#endif

    logLine("nnsd_client", "HTTP on port " + std::to_string(m_cfg.httpPort));
    app.port(m_cfg.httpPort)
       .multithreaded()
       .run();
}

// ---------------------------------------------------------------------------
// Server selection
// ---------------------------------------------------------------------------

// Score a single GPU: higher is better.
// vram is normalised against 8 GB; util inverted so idle = 1.0.
static float gpuUnitScore(long vramFreeMB, int utilPct) {
    float vram = vramFreeMB > 0 ? static_cast<float>(vramFreeMB) / 8192.0f : 0.0f;
    float util = 1.0f - static_cast<float>(utilPct) / 100.0f;
    return (vram + util) / 2.0f;
}

float HttpServer::serverScore(const Packet& r) const {
    float normLoad = (r.cpuCount > 0)
        ? r.loadAvg / static_cast<float>(r.cpuCount)
        : r.loadAvg;

    float penalty = static_cast<float>(r.activeNetworks) * 0.1f;

    // Per-GPU scoring: use the best available GPU on this server.
    // Falls back to the aggregate COEF fields for older nnsd versions.
    float gpuScore = 0.0f;
    if (!r.perGpuStats.empty()) {
        for (const auto& g : r.perGpuStats)
            gpuScore = std::max(gpuScore, gpuUnitScore(g.vramFreeMB, g.utilPct));
    } else if (r.gpuCount > 0) {
        gpuScore = gpuUnitScore(r.gpuVramFreeMB, r.gpuUtilPct);
    }

    return normLoad + penalty - gpuScore;
}

std::string HttpServer::selectServer() {
    std::string best;
    float bestScore = std::numeric_limits<float>::max();

    for (const auto& host : m_registry.all()) {
        try {
            NnsdClient probe(host, m_cfg.serverPort, m_cfg.localInterface);
            Packet r = probe.coef();
            float s  = serverScore(r);
            if (s < bestScore) { bestScore = s; best = host; }
        } catch (const std::exception& e) {
            logLine("select", host + " unreachable: " + e.what());
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// Per-request NnsdClient factory (cheap, one TCP connection per call)
// ---------------------------------------------------------------------------

std::unique_ptr<NnsdClient> HttpServer::makeClient(const std::string& host) const {
    auto c = std::make_unique<NnsdClient>(host, m_cfg.serverPort, m_cfg.localInterface);
    c->setCallbackPort(m_listener->callbackPort());
    return c;
}

// ---------------------------------------------------------------------------
// Async callback — called from the listener thread
// ---------------------------------------------------------------------------

void HttpServer::onAsyncPacket(const Packet& p) {
    std::set<crow::websocket::connection*> clients;
    std::string  valFile, pcaFile, infileRel, mtxfile, nnsdHost;
    bool  gtFirst = true, hasHeader = false, categorical = false, cancelled = false, isValTest = false;
    int   nOut = 1, runID = 0;
    std::string searchModelName;
    int         searchAnchorID  = 0;
    int         searchTrialIdx  = -1;

    {
        std::lock_guard lock(m_networksMu);
        auto it = m_networks.find(p.netID);
        if (it == m_networks.end()) return;
        auto& info = it->second;
        auto& buf  = info.packetBuffer;
        buf.push_back(p);
        if (buf.size() > 200) buf.erase(buf.begin());
        clients    = info.wsClients;
        valFile    = info.valFile;
        pcaFile    = info.pcaFile;
        infileRel  = info.infileRel;
        mtxfile    = info.mtxfile;
        gtFirst    = info.gtFirst;
        hasHeader  = info.hasHeader;
        categorical = info.categorical;
        nOut       = info.nOut;
        runID      = info.runID;
        cancelled        = info.cancelled;
        nnsdHost         = info.nnsdHost;
        isValTest        = info.isValTest;
        searchModelName  = info.searchModelName;
        searchAnchorID   = info.searchAnchorID;
        searchTrialIdx   = info.searchTrialIdx;
    }

    const std::string msg = p.toJSON();
    for (auto* conn : clients)
        try { conn->send_text(msg); } catch (...) {}

    // Forward all packets to the search anchor's WS subscribers so clients
    // subscribed to the session channel see real-time per-trial STATS.
    if (searchAnchorID > 0) {
        std::set<crow::websocket::connection*> anchorClients;
        {
            std::lock_guard lk(m_networksMu);
            auto ait = m_networks.find(searchAnchorID);
            if (ait != m_networks.end()) anchorClients = ait->second.wsClients;
        }
        for (auto* conn : anchorClients)
            try { conn->send_text(msg); } catch (...) {}
    }

    if (p.packetType == NETFINISHED_PACKET || p.packetType == ERROR_PACKET) {
        bool success = (p.packetType == NETFINISHED_PACKET);

        // ── Validation test completed ─────────────────────────────────────────
        if (isValTest) {
            // Read live WS clients and search context from the val test entry.
            int parentID = 0;
            std::string svModelName;
            int         svTrialIdx   = -1;
            int         svAnchorID   = 0;
            {
                std::lock_guard lk(m_networksMu);
                auto it = m_networks.find(p.netID);
                if (it != m_networks.end()) {
                    parentID    = it->second.parentNetID;
                    svModelName = it->second.searchModelName;
                    svTrialIdx  = it->second.searchTrialIdx;
                    svAnchorID  = it->second.searchAnchorID;
                }
            }
            std::set<crow::websocket::connection*> liveClients;
            {
                std::lock_guard lk(m_networksMu);
                auto it = m_networks.find(parentID);
                if (it != m_networks.end()) liveClients = it->second.wsClients;
                // For search val tests also include the anchor's WS subscribers.
                if (svAnchorID > 0) {
                    auto ait = m_networks.find(svAnchorID);
                    if (ait != m_networks.end())
                        for (auto* c : ait->second.wsClients) liveClients.insert(c);
                }
            }

            if (success) {
                try {
                    json vmsg;
                    // For search val tests use the anchor netID so subscribers see it.
                    int reportID = svAnchorID > 0 ? svAnchorID : parentID;
                    if (categorical) {
                        std::string predFile = svModelName.empty() ? valFile + ".pred.csv" :
                            m_cfg.mountPoint + mtxfile + ".validation.pred.csv";
                        auto cm = DatasetAnalyzer::computeConfusion(valFile, predFile, hasHeader);
                        json cmj = cm.toJSON();
                        vmsg = {{"type","confusionMatrix"},{"netID",reportID},
                                {"confusion",cmj},{"valRows",p.numInputRows}};
                        if (svModelName.empty())
                            updateRun(runID, [&](TrainingRun& r){ r.confusionMatrix = cmj; });
                    } else {
                        std::string predFile = svModelName.empty() ? valFile + ".pred.csv" :
                            m_cfg.mountPoint + mtxfile + ".validation.pred.csv";
                        auto rm = DatasetAnalyzer::computeRegressionMetrics(valFile, predFile, hasHeader);
                        vmsg = {{"type","validationStats"},{"netID",reportID},
                                {"valRows",p.numInputRows},
                                {"correct",p.percentFactsCorrect},
                                {"mse",p.meanSumSquaredError},
                                {"mae",p.mae},
                                {"rmse",p.rmse},
                                {"r2",rm.r2},
                                {"spearman",rm.spearman}};
                    }
                    vmsg["meanObjectiveLoss"] = p.meanObjectiveLoss;
                    vmsg["percentFactsCorrect"] = p.percentFactsCorrect;
                    if (categorical) {
                        vmsg["confidenceThreshold"] = p.confidenceThreshold;
                        vmsg["percentFactsConfident"] = p.percentFactsConfident;
                        vmsg["percentFactsCorrectAndConfident"] = p.percentFactsCorrectAndConfident;
                        vmsg["percentFactsIncorrectAndConfident"] = p.percentFactsIncorrectAndConfident;
                    }
                    std::string payload = vmsg.dump();
                    for (auto* conn : liveClients)
                        try { conn->send_text(payload); } catch (...) {}
                } catch (const std::exception& e) {
                    logLine("validation", std::string("error: ") + e.what());
                }
            }
            {
                std::lock_guard lk(m_networksMu);
                m_networks.erase(p.netID);   // val test entry
                m_networks.erase(parentID);  // training entry (kept alive until now)
            }
            // For search val tests advance the search using the validation packet —
            // p.percentFactsCorrect here is the validation accuracy, not training accuracy.
            if (!svModelName.empty())
                advanceSearch(svModelName, svTrialIdx, p, success);
            return;
        }

        // ── Training job completed ────────────────────────────────────────────

        // Search trials: delegate to advanceSearch, optionally via a validation test.
        if (!searchModelName.empty()) {
            // If a validation file is set and training succeeded, run validation
            // first so the score used for model selection is the val score.
            bool willValidate = !valFile.empty() && success && !cancelled;
            if (willValidate) {
                std::lock_guard lk(m_searchMu);
                auto& sess = m_searchSessions.at(searchModelName);
                sess.charge();
                willValidate = sess.remaining() > 0;
                sess.dispatched = std::chrono::steady_clock::now();
            }
            if (willValidate) {
                int trainNetID = p.netID;
                int valNetID   = m_nextNetID.fetch_add(1, std::memory_order_relaxed);
                std::string predRel = mtxfile + ".validation.pred.csv";
                std::string failRel = mtxfile + ".validation.fail.csv";
                std::string valRel  = (valFile.size() > m_cfg.mountPoint.size()
                                       ? valFile.substr(m_cfg.mountPoint.size())
                                       : valFile);
                {
                    std::lock_guard lk(m_networksMu);
                    auto& vi             = m_networks[valNetID];
                    vi.nnsdHost          = nnsdHost;
                    vi.valFile           = valFile;
                    vi.mtxfile           = mtxfile;
                    vi.gtFirst           = gtFirst;
                    vi.hasHeader         = hasHeader;
                    vi.categorical       = categorical;
                    vi.nOut              = nOut;
                    vi.isValTest         = true;
                    vi.parentNetID       = trainNetID;
                    vi.searchModelName   = searchModelName;
                    vi.searchAnchorID    = searchAnchorID;
                    vi.searchTrialIdx    = searchTrialIdx;
                }
                try {
                    auto c = makeClient(nnsdHost);
                    Packet ack = c->test(valNetID, valRel, mtxfile, predRel, failRel, predRel + ".stats.csv",
                                         hasHeader, gtFirst, categorical, true,
                                         p.confidenceThreshold);
                    if (ack.ccode != 0) {
                        logLine("search-val", "TEST_PACKET rejected ccode=" + std::to_string(ack.ccode));
                        {
                            std::lock_guard lk(m_networksMu);
                            m_networks.erase(valNetID);
                            m_networks.erase(trainNetID);
                        }
                        advanceSearch(searchModelName, searchTrialIdx, p, false);
                    }
                } catch (const std::exception& e) {
                    logLine("search-val", std::string("error: ") + e.what());
                    {
                        std::lock_guard lk(m_networksMu);
                        m_networks.erase(valNetID);
                        m_networks.erase(trainNetID);
                    }
                    advanceSearch(searchModelName, searchTrialIdx, p, false);
                }
            } else {
                std::lock_guard lk(m_networksMu);
                m_networks.erase(p.netID);
                // Release mutex before calling advanceSearch (which may acquire m_searchMu)
            }
            if (!willValidate)
                advanceSearch(searchModelName, searchTrialIdx, p, success && valFile.empty() && !cancelled);
            return;
        }

        if (runID > 0) {
            updateRun(runID, [&](TrainingRun& r) {
                r.endTime       = nowISO();
                r.finalAccuracy = p.percentFactsCorrect;
                r.passes        = p.numberOfPasses;
                r.success       = success;
            });
        }

        // Publish metadata only for a completed named-model training request.
        ModelEntry trainingModel;
        {
            std::lock_guard lk(m_networksMu);
            auto it = m_networks.find(p.netID);
            if (it != m_networks.end())
                trainingModel = it->second.trainingModel;
        }
        if (!trainingModel.name.empty()) {
            const auto candidate = m_cfg.mountPoint + mtxfile;
            const auto live = trainingModel.mtxFile;
            std::error_code error;
            if (success && !cancelled) {
                std::filesystem::rename(candidate, live, error);
                if (error) logLine("models", "matrix promotion failed: " + error.message());
                success = !error;
            } else success = false;
            if (success) {
                m_models.update(trainingModel.name, [&](ModelEntry& m) {
                    m = trainingModel;
                    m.trained = true;
                    m.lastAccuracy = p.percentFactsCorrect;
                    m.lastTrainDate = nowISO();
                });
                m_models.save();
            }
            std::filesystem::remove(candidate, error);
            std::filesystem::remove(candidate + ".bak", error);

        }

        // Unblock any predict/run handler waiting on this netID.
        bool hasRunWaiter = false;
        {
            std::shared_ptr<RunWaiter> waiter;
            {
                std::lock_guard lk(m_runWaitersMu);
                auto wit = m_runWaiters.find(p.netID);
                if (wit != m_runWaiters.end()) {
                    waiter = wit->second;
                    m_runWaiters.erase(wit);
                }
            }
            if (waiter) {
                hasRunWaiter = true;
                {
                    std::lock_guard wlk(waiter->mu);
                    waiter->result     = p;
                    waiter->done       = true;
                    waiter->success    = success;
                    waiter->pctCorrect = p.percentFactsCorrect;
                    waiter->mse        = p.meanSumSquaredError;
                    waiter->numRows    = p.numInputRows;
                }
                waiter->cv.notify_all();
            }
        }

        // If validation will run, keep the training entry alive in m_networks so
        // late-connecting WS clients (who subscribe after training completes) are
        // added to its wsClients by onopen and picked up when val results arrive.
        // Otherwise erase it now.
        bool willValidate = !valFile.empty() && success && !cancelled;
        if (!willValidate && !hasRunWaiter) {
            std::lock_guard lk(m_networksMu);
            m_networks.erase(p.netID);
        }

        if (willValidate) {
            int trainNetID = p.netID;
            int valNetID   = m_nextNetID.fetch_add(1, std::memory_order_relaxed);
            std::string predRel = valFile + ".pred.csv";
            std::string failRel = valFile + ".fail.csv";
            std::string valRel  = valFile;
            if (valRel.size()  > m_cfg.mountPoint.size()) valRel  = valRel.substr(m_cfg.mountPoint.size());
            if (predRel.size() > m_cfg.mountPoint.size()) predRel = predRel.substr(m_cfg.mountPoint.size());
            if (failRel.size() > m_cfg.mountPoint.size()) failRel = failRel.substr(m_cfg.mountPoint.size());

            {
                std::lock_guard lk(m_networksMu);
                auto& vi         = m_networks[valNetID];
                vi.nnsdHost      = nnsdHost;
                vi.valFile       = valFile;
                vi.mtxfile       = mtxfile;
                vi.gtFirst       = gtFirst;
                vi.hasHeader     = hasHeader;
                vi.categorical   = categorical;
                vi.runID         = runID;
                vi.isValTest     = true;
                vi.parentNetID   = trainNetID;  // val handler reads live clients from here
            }
            try {
                auto c = makeClient(nnsdHost);
                Packet ack = c->test(valNetID, valRel, mtxfile, predRel, failRel, predRel + ".stats.csv",
                                     hasHeader, gtFirst, categorical, true,
                                         p.confidenceThreshold);
                if (ack.ccode != 0) {
                    logLine("validation", "TEST_PACKET rejected ccode=" + std::to_string(ack.ccode));
                    std::lock_guard lk(m_networksMu);
                    m_networks.erase(valNetID);
                    m_networks.erase(trainNetID);
                }
            } catch (const std::exception& e) {
                logLine("validation", std::string("error sending test: ") + e.what());
                std::lock_guard lk(m_networksMu);
                m_networks.erase(valNetID);
                m_networks.erase(trainNetID);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// JSON response helper
// ---------------------------------------------------------------------------

static crow::response jsonResp(int status, const json& body) {
    crow::response res(status, body.dump());
    res.set_header("Content-Type", "application/json");
    return res;
}

static std::string ccodeStr(int cc) {
    switch (cc) {
        case 0:  return "OK";
        case 1:  return "file open error";
        case 2:  return "file read error";
        case 3:  return "file write error";
        case 4:  return "file not found";
        case 8:  return "packet validation error";
        case 16: return "network already processing";
        case 32: return "packet type error";
        default: return "error (ccode=" + std::to_string(cc) + ")";
    }
}

// Returns the packet's status string, falling back to a ccode description.
static std::string packetStatus(const Packet& p) {
    return p.status.empty() ? ccodeStr(p.ccode) : p.status;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

static std::string readFile(const std::string& path) {
    std::ifstream f(path);
    if (!f) return {};
    return std::string(std::istreambuf_iterator<char>(f), {});
}

// ---------------------------------------------------------------------------
// Auth helpers
// ---------------------------------------------------------------------------

// Pass-through tenant used when tenants.json is absent (open / single-tenant mode).
static const Tenant s_openTenant{
    .id       = "",
    .name     = "open",
    .apiKey   = "",
    .dataRoot = "",
    .maxConcurrentJobs = 999,
    .isAdmin  = true
};

std::optional<crow::response>
HttpServer::checkAuth(const crow::request& req, const Tenant*& tenant) const {
    if (m_tenants.empty()) {
        tenant = &s_openTenant;
        return std::nullopt;
    }
    auto auth = req.get_header_value("Authorization");
    if (auth.size() < 8 || auth.substr(0, 7) != "Bearer ") {
        return jsonResp(401, {{"error", "Authorization: Bearer <api-key> required"}});
    }
    tenant = m_tenants.authenticate(auth.substr(7));
    if (!tenant)
        return jsonResp(401, {{"error", "invalid API key"}});
    return std::nullopt;
}

std::string HttpServer::tenantPath(const Tenant& tenant,
                                    const std::string& userPath) const {
    // Normalize userPath: collapse . and .. without escaping root
    std::vector<std::string> parts;
    std::istringstream ss(userPath);
    std::string seg;
    while (std::getline(ss, seg, '/')) {
        if (seg.empty() || seg == ".") continue;
        if (seg == "..") { if (!parts.empty()) parts.pop_back(); }
        else parts.push_back(seg);
    }
    std::string clean;
    for (auto& p : parts) { clean += '/'; clean += p; }
    if (clean.empty()) clean = "/";

    if (tenant.dataRoot.empty()) return clean;
    return tenant.dataRoot + clean;
}

// ---------------------------------------------------------------------------
// Route setup
// ---------------------------------------------------------------------------

void HttpServer::setupRoutes(CrowApp& app) {

    // ── GET / ─────────────────────────────────────────────────────────────────
    // Serves the built-in dashboard when httpUIEnabled = true (default).
    // Set httpUIEnabled = false (or NNSD_UI_ENABLED=false) for pure API-server
    // deployments where the customer website provides its own frontend.
    CROW_ROUTE(app, "/")
    ([this]() -> crow::response {
        if (!m_cfg.httpUIEnabled) {
            crow::response res(200,
                R"({"service":"nnsd_client","mode":"api-only",)"
                R"("hint":"set httpUIEnabled=true to enable the built-in dashboard"})");
            res.set_header("Content-Type", "application/json");
            return res;
        }
        std::string html = readFile(binaryDir() + "/www/index.html");
        if (html.empty())
            return crow::response(404,
                "UI not found — place www/index.html next to the binary.");
        crow::response res(200, html);
        res.set_header("Content-Type", "text/html; charset=utf-8");
        return res;
    });

    // ── GET /api/servers ─────────────────────────────────────────────────────
    // Probe every configured nnsd server and return their metrics, sorted by score.
    CROW_ROUTE(app, "/api/servers").methods("GET"_method)
    ([this](const crow::request& req) {
        const Tenant* tenant;
        if (auto err = checkAuth(req, tenant)) return std::move(*err);
        json arr = json::array();
        for (const auto& host : m_registry.all()) {
            json s;
            s["host"] = host;
            try {
                NnsdClient probe(host, m_cfg.serverPort, m_cfg.localInterface);
                Packet r = probe.coef();
                s["reachable"]      = true;
                s["loadAvg"]        = r.loadAvg;
                s["cpuCount"]       = r.cpuCount;
                s["memAvailableKB"] = r.memFree;
                s["activeNetworks"] = r.activeNetworks;
                s["gpuCount"]       = r.gpuCount;
                s["gpuVramFreeMB"]  = r.gpuVramFreeMB;
                s["gpuUtilPct"]     = r.gpuUtilPct;
                s["gpuComputeSM"]   = r.gpuComputeSM;
                s["score"]          = serverScore(r);
                if (!r.perGpuStats.empty()) {
                    json gpuArr = json::array();
                    for (const auto& g : r.perGpuStats) {
                        gpuArr.push_back({
                            {"index",      g.index},
                            {"vramFreeMB", g.vramFreeMB},
                            {"utilPct",    g.utilPct},
                            {"computeSM",  g.computeSM},
                            {"score", gpuUnitScore(g.vramFreeMB, g.utilPct)}
                        });
                    }
                    s["gpus"] = std::move(gpuArr);
                }
            } catch (...) {
                s["reachable"] = false;
                s["score"]     = 1e9f;
            }
            arr.push_back(s);
        }
        std::sort(arr.begin(), arr.end(), [](const json& a, const json& b) {
            bool ra = a.value("reachable", false);
            bool rb = b.value("reachable", false);
            if (ra != rb) return ra > rb;   // reachable first
            return a.value("score", 1e9f) < b.value("score", 1e9f);
        });
        return jsonResp(200, arr);
    });

    // ── POST /api/servers/register ───────────────────────────────────────────
    // Body: {"host": "192.168.1.200"}  — admin only
    CROW_ROUTE(app, "/api/servers/register").methods("POST"_method)
    ([this](const crow::request& req) {
        const Tenant* tenant;
        if (auto err = checkAuth(req, tenant)) return std::move(*err);
        if (!tenant->isAdmin)
            return jsonResp(403, {{"error", "admin access required"}});
        std::string host;
        try { host = json::parse(req.body).value("host", ""); } catch (...) {}
        if (host.empty())
            return jsonResp(400, {{"error", "host required"}});
        bool added = m_registry.add(host);
        m_registry.save(binaryDir() + "/servers.json");
        return jsonResp(added ? 200 : 200,
            {{"host", host}, {"added", added},
             {"message", added ? "registered" : "already registered"}});
    });

    // ── POST /api/servers/deregister ─────────────────────────────────────────
    // Body: {"host": "192.168.1.200"}  — admin only
    CROW_ROUTE(app, "/api/servers/deregister").methods("POST"_method)
    ([this](const crow::request& req) {
        const Tenant* tenant;
        if (auto err = checkAuth(req, tenant)) return std::move(*err);
        if (!tenant->isAdmin)
            return jsonResp(403, {{"error", "admin access required"}});
        std::string host;
        try { host = json::parse(req.body).value("host", ""); } catch (...) {}
        if (host.empty())
            return jsonResp(400, {{"error", "host required"}});
        bool removed = m_registry.remove(host);
        if (removed) m_registry.save(binaryDir() + "/servers.json");
        return jsonResp(removed ? 200 : 404,
            {{"host", host}, {"removed", removed},
             {"message", removed ? "deregistered" : "not found"}});
    });

    // ── GET /api/networks ────────────────────────────────────────────────────
    // List all networks currently tracked by this gateway.
    CROW_ROUTE(app, "/api/networks").methods("GET"_method)
    ([this](const crow::request& req) {
        const Tenant* tenant;
        if (auto err = checkAuth(req, tenant)) return std::move(*err);
        json arr = json::array();
        std::lock_guard lock(m_networksMu);
        for (auto& [netID, info] : m_networks) {
            // Non-admin tenants only see their own networks.
            if (!tenant->isAdmin && info.tenantId != tenant->id) continue;
            arr.push_back({
                {"netID",     netID},
                {"server",    info.nnsdHost},
                {"wsClients", static_cast<int>(info.wsClients.size())}
            });
        }
        return jsonResp(200, arr);
    });

    // ── POST /api/train ───────────────────────────────────────────────────────
    CROW_ROUTE(app, "/api/train").methods("POST"_method)
    ([this](const crow::request& req) {
        const Tenant* tenant;
        if (auto err = checkAuth(req, tenant)) return std::move(*err);
        return handleTraining(req, /*continuing=*/false, *tenant);
    });

    // ── POST /api/continue-training ─────────────────────────────────────────────────────
    CROW_ROUTE(app, "/api/continue-training").methods("POST"_method)
    ([this](const crow::request& req) {
        const Tenant* tenant;
        if (auto err = checkAuth(req, tenant)) return std::move(*err);
        return handleTraining(req, /*continuing=*/true, *tenant);
    });

    // ── POST /api/analyze ─────────────────────────────────────────────────────
    // Analyze a dataset: class distribution, conflicts, constant features.
    CROW_ROUTE(app, "/api/analyze").methods("POST"_method)
    ([this](const crow::request& req) {
        const Tenant* tenant;
        if (auto err = checkAuth(req, tenant)) return std::move(*err);
        return handleAnalyze(req, *tenant);
    });

    // ── GET /api/files ────────────────────────────────────────────────────────
    // Browse the nnsd data directory. ?dir= is relative to mountPoint.
    // Returns {dirs:[…], files:[…]} each item {name, path}.
    CROW_ROUTE(app, "/api/files").methods("GET"_method)
    ([this](const crow::request& req) {
        namespace fs = std::filesystem;
        std::string rel = req.url_params.get("dir") ? req.url_params.get("dir") : "";
        // Strip leading slashes: fs::path treats them as absolute, replacing base entirely
        while (!rel.empty() && rel[0] == '/')
            rel = rel.substr(1);
        fs::path base = fs::canonical(m_cfg.mountPoint);
        fs::path target = fs::weakly_canonical(base / rel);
        // Reject traversal outside mount point
        auto baseStr   = base.string();
        auto targetStr = target.string();
        if (targetStr.substr(0, baseStr.size()) != baseStr)
            return jsonResp(403, {{"error", "path outside data directory"}});
        if (!fs::is_directory(target))
            return jsonResp(400, {{"error", "not a directory"}});

        json dirs  = json::array();
        json files = json::array();
        std::error_code ec;
        for (auto& entry : fs::directory_iterator(target, ec)) {
            std::string name = entry.path().filename().string();
            if (name.empty() || name[0] == '.') continue;  // skip hidden
            // path relative to mountPoint, with leading slash
            std::string relPath = "/" + fs::relative(entry.path(), base).string();
            if (entry.is_directory())
                dirs.push_back({{"name", name}, {"path", relPath}});
            else
                files.push_back({{"name", name}, {"path", relPath}});
        }
        // Sort alphabetically
        auto byName = [](const json& a, const json& b){
            return a["name"].get<std::string>() < b["name"].get<std::string>();
        };
        std::sort(dirs.begin(),  dirs.end(),  byName);
        std::sort(files.begin(), files.end(), byName);

        std::string parentRel = "";
        if (target != base) {
            fs::path parent = fs::relative(target.parent_path(), base);
            parentRel = "/" + (parent == "." ? "" : parent.string());
        }
        json resp;
        resp["dirs"]    = dirs;
        resp["files"]   = files;
        std::string relCurrent = fs::relative(target, base).string();
        resp["current"] = (relCurrent == ".") ? "/" : "/" + relCurrent;
        resp["parent"]  = (target != base) ? json(parentRel) : json(nullptr);
        return jsonResp(200, resp);
    });

    // ── POST /api/prepare ─────────────────────────────────────────────────────
    // Preprocess a dataset (rebalance, remove constants, PCA, val split).
    CROW_ROUTE(app, "/api/prepare").methods("POST"_method)
    ([this](const crow::request& req) {
        const Tenant* tenant;
        if (auto err = checkAuth(req, tenant)) return std::move(*err);
        return handlePrepare(req, *tenant);
    });

    // ── GET /api/history ──────────────────────────────────────────────────────
    CROW_ROUTE(app, "/api/history").methods("GET"_method)
    ([this](const crow::request& req) {
        const Tenant* tenant;
        if (auto err = checkAuth(req, tenant)) return std::move(*err);
        std::lock_guard lk(m_historyMu);
        json arr = json::array();
        // Return most recent first; non-admin sees only their own runs.
        for (int i = (int)m_history.size() - 1; i >= 0; i--) {
            const auto& r = m_history[i];
            if (!tenant->isAdmin && r.tenantId != tenant->id) continue;
            arr.push_back(r.toJSON());
        }
        return jsonResp(200, arr);
    });

    // ── POST /api/cancel ─────────────────────────────────────────────────────
    // Also accept body-based cancel (in addition to /api/cancel/<int>)
    CROW_ROUTE(app, "/api/cancel").methods("POST"_method)
    ([this](const crow::request& req) {
        const Tenant* tenant;
        if (auto err = checkAuth(req, tenant)) return std::move(*err);
        int netID = 0;
        try { auto b = json::parse(req.body); netID = b.value("netID", 0); } catch (...) {}
        if (netID <= 0) return jsonResp(400, {{"error", "netID required"}});
        std::string host;
        {
            std::lock_guard lock(m_networksMu);
            auto it = m_networks.find(netID);
            if (it == m_networks.end())
                return jsonResp(404, {{"error", "network not found"}});
            if (!tenant->isAdmin && it->second.tenantId != tenant->id)
                return jsonResp(403, {{"error", "network belongs to another tenant"}});
            it->second.cancelled = true;
            host = it->second.nnsdHost;
        }
        try {
            auto c = makeClient(host);
            Packet r = c->cancel(netID);
            if (r.ccode != 0) {
                // nnsd doesn't know this network — remove stale entry
                std::lock_guard lk(m_networksMu);
                m_networks.erase(netID);
            }
            return jsonResp(200, {{"ccode", r.ccode}, {"status", packetStatus(r)}});
        } catch (const std::exception& e) {
            return jsonResp(502, {{"error", e.what()}});
        }
    });

    // ── POST /api/test ────────────────────────────────────────────────────────
    CROW_ROUTE(app, "/api/test").methods("POST"_method)
    ([this](const crow::request& req) {
        const Tenant* tenant;
        if (auto err = checkAuth(req, tenant)) return std::move(*err);
        return handleTest(req, *tenant);
    });

    // ── POST /api/run ─────────────────────────────────────────────────────────
    CROW_ROUTE(app, "/api/run").methods("POST"_method)
    ([this](const crow::request& req) {
        const Tenant* tenant;
        if (auto err = checkAuth(req, tenant)) return std::move(*err);
        return handleRun(req, *tenant);
    });

    // ── POST /api/cancel/<netID> ──────────────────────────────────────────────
    CROW_ROUTE(app, "/api/cancel/<int>").methods("POST"_method)
    ([this](const crow::request& req, int netID) {
        const Tenant* tenant;
        if (auto err = checkAuth(req, tenant)) return std::move(*err);
        std::string host;
        {
            std::lock_guard lock(m_networksMu);
            auto it = m_networks.find(netID);
            if (it == m_networks.end())
                return jsonResp(404, {{"error", "network not found"}});
            if (!tenant->isAdmin && it->second.tenantId != tenant->id)
                return jsonResp(403, {{"error", "network belongs to another tenant"}});
            it->second.cancelled = true;
            host = it->second.nnsdHost;
        }
        try {
            auto c = makeClient(host);
            Packet r = c->cancel(netID);
            if (r.ccode != 0) {
                // nnsd doesn't know this network — remove stale entry
                std::lock_guard lk(m_networksMu);
                m_networks.erase(netID);
            }
            return jsonResp(200, {{"ccode", r.ccode}, {"status", packetStatus(r)}});
        } catch (const std::exception& e) {
            return jsonResp(502, {{"error", e.what()}});
        }
    });

    // ── POST /api/nudge/<netID> ───────────────────────────────────────────────
    CROW_ROUTE(app, "/api/nudge/<int>").methods("POST"_method)
    ([this](const crow::request& req, int netID) {
        const Tenant* tenant;
        if (auto err = checkAuth(req, tenant)) return std::move(*err);
        std::string host;
        {
            std::lock_guard lock(m_networksMu);
            auto it = m_networks.find(netID);
            if (it == m_networks.end())
                return jsonResp(404, {{"error", "network not found"}});
            if (!tenant->isAdmin && it->second.tenantId != tenant->id)
                return jsonResp(403, {{"error", "network belongs to another tenant"}});
            host = it->second.nnsdHost;
        }
        float amount = 0.1f;
        try {
            auto body = json::parse(req.body);
            amount = body.value("nudgeAmount", 0.1f);
        } catch (...) {}
        try {
            auto c = makeClient(host);
            Packet r = c->nudge(netID, amount);
            return jsonResp(200, {{"ccode", r.ccode}, {"status", packetStatus(r)}});
        } catch (const std::exception& e) {
            return jsonResp(502, {{"error", e.what()}});
        }
    });

    // Administrative removal of explicitly named artifacts on a registered node.
    CROW_ROUTE(app, "/api/remove-network").methods("POST"_method)
    ([this](const crow::request& req) {
        const Tenant* tenant;
        if (auto err = checkAuth(req, tenant)) return std::move(*err);
        if (!tenant->isAdmin) return jsonResp(403, {{"error", "admin access required"}});
        std::string host, matrix, output, stats, failed;
        int netID;
        try {
            const auto body = json::parse(req.body);
            host = body.at("host").get<std::string>();
            netID = body.at("netID").get<int>();
            auto path = [&](const char* field) {
                const auto value = body.value(field, std::string{});
                if (value.empty()) return std::string{};
                const auto clean = tenantPath(*tenant, value);
                if (clean == "/" || clean == tenant->dataRoot + "/" || value.find('\0') != std::string::npos)
                    throw std::invalid_argument("invalid artifact path");
                return clean;
            };
            matrix = path("mtxfile"); output = path("outfile");
            stats = path("stsfile"); failed = path("failedfactsfile");
        } catch (...) { return jsonResp(400, {{"error", "invalid removal request"}}); }
        const auto hosts = m_registry.all();
        if (netID <= 0 || std::find(hosts.begin(), hosts.end(), host) == hosts.end() ||
            (matrix.empty() && output.empty() && stats.empty() && failed.empty()))
            return jsonResp(400, {{"error", "registered host, positive netID and artifact path required"}});
        {
            std::lock_guard lock(m_networksMu);
            if (m_networks.count(netID)) return jsonResp(409, {{"error", "network is active"}});
        }
        try {
            auto c = makeClient(host);
            Packet r = c->removeNetwork(netID, matrix, output, stats, failed);
            return jsonResp(r.ccode == 0 ? 200 : 409, {{"ccode", r.ccode}, {"status", packetStatus(r)}});
        } catch (const std::exception& e) { return jsonResp(502, {{"error", e.what()}}); }
    });

    // ── POST /api/shutdown ─────────────────────────────────────────────────────
    // Body: {"host": "192.168.1.100"}  — admin only
    CROW_ROUTE(app, "/api/shutdown").methods("POST"_method)
    ([this](const crow::request& req) {
        const Tenant* tenant;
        if (auto err = checkAuth(req, tenant)) return std::move(*err);
        if (!tenant->isAdmin)
            return jsonResp(403, {{"error", "admin access required"}});
        std::string host;
        try {
            auto body = json::parse(req.body);
            host = body.value("host", "");
        } catch (...) {}
        if (host.empty())
            return jsonResp(400, {{"error", "host required in body"}});
        try {
            auto c = makeClient(host);
            Packet r = c->shutdown();
            return jsonResp(200, {{"ccode", r.ccode}, {"status", packetStatus(r)}});
        } catch (const std::exception& e) {
            return jsonResp(502, {{"error", e.what()}});
        }
    });

    // ── WS /ws/<netID> ────────────────────────────────────────────────────────
    // Web clients connect here to receive STATS / NETFINISHED / ERROR packets
    // as JSON text frames for one specific network.
    //
    // The netID is extracted in onaccept (which has the full HTTP request) and
    // stored as the connection's userdata so onopen/onclose can retrieve it.
    CROW_ROUTE(app, "/ws/<int>")
        .websocket(&app)
        .onaccept([this](const crow::request& req, void** userdata) -> bool {
            // Authenticate via ?key=<api-key> query parameter
            if (!m_tenants.empty()) {
                const char* key = req.url_params.get("key");
                if (!key) return false;
                if (!m_tenants.authenticate(key)) return false;
            }
            // Extract netID from URL e.g. "/ws/42"
            const std::string& url = req.url;
            int netID = -1;
            try {
                size_t pos = url.rfind('/');
                if (pos != std::string::npos)
                    netID = std::stoi(url.substr(pos + 1));
            } catch (...) {}
            if (netID <= 0) return false;  // reject invalid
            *userdata = reinterpret_cast<void*>(static_cast<intptr_t>(netID));
            return true;
        })
        .onopen([this](crow::websocket::connection& conn) {
            int netID = static_cast<int>(
                reinterpret_cast<intptr_t>(conn.userdata()));
            std::vector<Packet> replay;
            {
                std::lock_guard lock(m_networksMu);
                auto& info = m_networks[netID];
                info.wsClients.insert(&conn);
                m_connNetID[&conn] = netID;
                replay = info.packetBuffer;
            }
            // Replay any packets that arrived before this client connected.
            for (const auto& pkt : replay)
                conn.send_text(pkt.toJSON());
            logLine("ws", "client connected to /ws/" + std::to_string(netID) +
                      " (replayed " + std::to_string(replay.size()) + " packets)");
        })
        .onclose([this](crow::websocket::connection& conn,
                        const std::string& /*reason*/) {
            std::lock_guard lock(m_networksMu);
            auto cit = m_connNetID.find(&conn);
            if (cit != m_connNetID.end()) {
                int netID = cit->second;
                auto nit = m_networks.find(netID);
                if (nit != m_networks.end())
                    nit->second.wsClients.erase(&conn);
                m_connNetID.erase(cit);
                logLine("ws", "client disconnected from /ws/" + std::to_string(netID));
            }
        })
        .onmessage([](crow::websocket::connection& /*conn*/,
                      const std::string& /*data*/, bool /*is_binary*/) {
            // All commands go through REST; WS is receive-only for clients.
        });

    // ── Named-model API ───────────────────────────────────────────────────────
    // Domain-specific sites call these endpoints without knowing about netIDs,
    // neuron architecture, file paths, or hyperparameters.

    // GET /api/models — list all registered models with status.
    CROW_ROUTE(app, "/api/models").methods("GET"_method)
    ([this](const crow::request& req) {
        const Tenant* tenant;
        if (auto err = checkAuth(req, tenant)) return std::move(*err);
        json arr = json::array();
        for (const auto& m : m_models.all(tenant->id, tenant->isAdmin))
            arr.push_back(m.toJSON());
        return jsonResp(200, arr);
    });

    CROW_ROUTE(app, "/api/models/<str>/problem").methods("PUT"_method)
    ([this](const crow::request& req, const std::string& name) {
        const Tenant* tenant;
        if (auto err = checkAuth(req, tenant)) return std::move(*err);
        std::lock_guard admission(m_modelRequestsMu);
        if (!validModelName(name)) return jsonResp(400, {{"error", "invalid model name"}});
        try {
            const auto j = json::parse(req.body);
            const auto problem = parseProblem(j);
            json issues = json::array();
            for (const auto& issue : modeling::validateBusinessProblem(problem))
                issues.push_back({{"field", issue.field}, {"message", issue.message}});
            if (!issues.empty()) return jsonResp(400, {{"issues", issues}});
            auto m = m_models.find(name);
            if (!m.name.empty() && !tenant->isAdmin && m.tenantId != tenant->id)
                return jsonResp(403, {{"error", "model belongs to another tenant"}});
            if (!m.name.empty()) {
                if (m.problem == j) return jsonResp(200, m.toJSON());
                return jsonResp(409, {{"error", "use a new model name for a new business problem"}});
            }
            m_models.ensure(name, tenant->id);
            m_models.update(name, [&](ModelEntry& entry) { entry.problem = j; });
            m_models.save();
            return jsonResp(201, m_models.find(name).toJSON());
        } catch (const std::exception& e) { return jsonResp(400, {{"error", e.what()}}); }
    });

    CROW_ROUTE(app, "/api/models/<str>").methods("GET"_method)
    ([this](const crow::request& req, const std::string& name) {
        const Tenant* tenant;
        if (auto err = checkAuth(req, tenant)) return std::move(*err);
        auto m = m_models.find(name);
        if (m.name.empty()) return jsonResp(404, {{"error", "model not found"}});
        if (!tenant->isAdmin && m.tenantId != tenant->id)
            return jsonResp(403, {{"error", "model belongs to another tenant"}});
        return jsonResp(200, m.toJSON());
    });

    // POST /api/models/<name>/train — train or continue a named model.
    CROW_ROUTE(app, "/api/models/<str>/train").methods("POST"_method)
    ([this](const crow::request& req, const std::string& name) {
        const Tenant* tenant;
        if (auto err = checkAuth(req, tenant)) return std::move(*err);
        return handleModelTrain(name, req, *tenant);
    });

    CROW_ROUTE(app, "/api/models/<str>/test").methods("POST"_method)
    ([this](const crow::request& req, const std::string& name) {
        const Tenant* tenant;
        if (auto err = checkAuth(req, tenant)) return std::move(*err);
        return handleModelTest(name, req, *tenant);
    });

    // POST /api/models/<name>/predict — synchronous inference.
    // Body: {"rows": [[f0,f1,...], ...]}
    // Returns: {"predictions": [{"class": 0}, ...]}
    CROW_ROUTE(app, "/api/models/<str>/predict").methods("POST"_method)
    ([this](const crow::request& req, const std::string& name) {
        const Tenant* tenant;
        if (auto err = checkAuth(req, tenant)) return std::move(*err);
        return handleModelPredict(name, req, *tenant);
    });

    // GET /api/models/<name>/history — per-model training history from sts CSV.
    CROW_ROUTE(app, "/api/models/<str>/history").methods("GET"_method)
    ([this](const crow::request& req, const std::string& name) {
        const Tenant* tenant;
        if (auto err = checkAuth(req, tenant)) return std::move(*err);
        return handleModelHistory(name, *tenant);
    });

    // DELETE /api/models/<name> — remove model from registry (admin only).
    CROW_ROUTE(app, "/api/models/<str>").methods("DELETE"_method)
    ([this](const crow::request& req, const std::string& name) {
        const Tenant* tenant;
        if (auto err = checkAuth(req, tenant)) return std::move(*err);
        if (!tenant->isAdmin)
            return jsonResp(403, {{"error", "admin only"}});
        std::lock_guard admission(m_modelRequestsMu);
        {
            std::lock_guard lk(m_networksMu);
            for (const auto& entry : m_networks)
                if (entry.second.modelName == name || entry.second.searchModelName == name)
                    return jsonResp(409, {{"error", "model operation in progress"}});
        }
        {
            std::lock_guard lk(m_searchMu);
            if (m_searchSessions.count(name))
                return jsonResp(409, {{"error", "search in progress"}});
        }
        m_models.remove(name);
        m_models.save();
        return jsonResp(200, {{"status", "removed"}, {"name", name}});
    });
}

// ---------------------------------------------------------------------------
// Route handler implementations
// ---------------------------------------------------------------------------

// Validate before converting JSON numbers to the wire types.
static bool readExecutionParameters(const json& body, int& maxEpochs,
                                    float& confidenceThreshold) {
    if (!body.is_object()) return false;
    if (body.contains("maxEpochs")) {
        const auto& value = body.at("maxEpochs");
        if (!value.is_number()) return false;
        const double epochs = value.get<double>();
        if (!std::isfinite(epochs) || epochs < 0 ||
            epochs > std::numeric_limits<int>::max() || std::floor(epochs) != epochs)
            return false;
        maxEpochs = static_cast<int>(epochs);
    }
    if (body.contains("confidenceThreshold")) {
        const auto& value = body.at("confidenceThreshold");
        if (!value.is_number()) return false;
        const double threshold = value.get<double>();
        if (!std::isfinite(threshold) || threshold < 0 || threshold > 1) return false;
        confidenceThreshold = static_cast<float>(threshold);
    }
    return true;
}

// Only fresh regression training may define business tolerances.
static bool readOutputTolerances(const nlohmann::json& body, bool required,
                                 int outputCount, std::vector<double>& tolerances) {
    if (body.contains("trainingTolerance") || body.contains("testingTolerance")) return false;
    if (!required) return !body.contains("outputTolerances");
    if (!body.contains("outputTolerances") || !body["outputTolerances"].is_array()) return false;
    const auto& values = body["outputTolerances"];
    if (outputCount <= 0 || values.size() != static_cast<std::size_t>(outputCount)) return false;
    for (const auto& value : values) {
        if (!value.is_number()) return false;
        double tolerance = value.get<double>();
        if (!std::isfinite(tolerance) || tolerance < 0.0) return false;
        tolerances.push_back(tolerance);
    }
    return true;
}

// Continuation restores these settings from the matrix; do not silently ignore overrides.
static bool hasContinuationOverrides(const nlohmann::json& body) {
    for (const char* field : {"learningRate", "momentum", "trainingSuccessPercentage",
                              "nudgeAmount", "activationFunction", "weightDecay", "dropoutRate",
                              "useAdam", "adamBeta1", "adamBeta2", "adamEpsilon",
                              "confidenceThreshold", "outputTolerances", "trainingTolerance",
                              "testingTolerance", "preprocess"}) {
        if (body.contains(field)) return true;
    }
    return false;
}

crow::response HttpServer::handleTraining(const crow::request& req, bool continuing,
                                                  const Tenant& tenant) {
    json body;
    try { body = json::parse(req.body); }
    catch (...) { return jsonResp(400, {{"error", "invalid JSON body"}}); }

    if (continuing && hasContinuationOverrides(body))
        return jsonResp(400, {{"error", "continuation cannot override checkpoint settings or preprocess data"}});

    int maxEpochs = 0;
    float confidenceThreshold = 0.95f;
    if (!readExecutionParameters(body, maxEpochs, confidenceThreshold))
        return jsonResp(400, {{"error", "invalid maxEpochs or confidenceThreshold"}});


    // netID: if not provided (or 0) the server allocates a unique one.
    // Admin tenants may specify an explicit netID (e.g. for continuation).
    int netID = body.value("netID", 0);
    if (netID <= 0) {
        netID = m_nextNetID.fetch_add(1, std::memory_order_relaxed);
    } else if (!tenant.isAdmin) {
        return jsonResp(403, {{"error", "only admin tenants may specify netID"}});
    }

    std::vector<int> neurons;
    if (body.contains("neurons") && body["neurons"].is_array())
        neurons = body["neurons"].get<std::vector<int>>();
    if (neurons.empty())
        return jsonResp(400, {{"error", "neurons array required"}});

    std::string infileRel = tenantPath(tenant, body.value("infile",  ""));
    std::string mtxfile   = tenantPath(tenant, body.value("mtxfile", ""));

    bool gtFirst    = body.value("groundTruthFirst",  false);
    bool hasHeader  = body.value("inputFileHasHeader", false);
    bool categorical = body.value("categoricalOutput", false);
    int  nOut       = neurons.empty() ? 1 : neurons.back();

    std::vector<double> outputTolerances;
    if (!readOutputTolerances(body, !continuing && !categorical, nOut, outputTolerances))
        return jsonResp(400, {{"error", "invalid or prohibited outputTolerances"}});

    // ── Optional preprocessing ────────────────────────────────────────────
    PrepareResult prep;
    std::string trainInfile = infileRel;  // may be replaced by preprocessed file

    if (body.contains("preprocess")) {
        auto& pj = body["preprocess"];
        PrepareOptions opts;
        opts.rebalance              = pj.value("rebalance",              false);
        opts.removeConstantFeatures = pj.value("removeConstantFeatures", false);
        opts.pcaComponents          = pj.value("pcaComponents",          0);
        opts.valSplitFraction       = pj.value("valSplitFraction",       0.0f);
        opts.seed                   = pj.value("seed",                   42);

        if (opts.rebalance || opts.removeConstantFeatures ||
            opts.pcaComponents > 0 || opts.valSplitFraction > 0.0f) {

            DatasetAnalyzer da;
            if (!da.load(m_cfg.mountPoint, infileRel,
                         gtFirst, hasHeader, categorical, nOut)) {
                return jsonResp(400, {{"error", "preprocess load failed: " + da.error()}});
            }
            prep = da.prepare(m_cfg.mountPoint, infileRel, opts);
            if (!prep.ok())
                return jsonResp(500, {{"error", "preprocess failed: " + prep.error}});

            // Use the prepared training file relative to mountPoint
            if (prep.trainFile.size() > m_cfg.mountPoint.size())
                trainInfile = prep.trainFile.substr(m_cfg.mountPoint.size());
            else
                trainInfile = prep.trainFile;
        }
    }

    std::string host = selectServer();
    if (host.empty())
        return jsonResp(503, {{"error", "no nnsd servers available"}});

    // Record run in history
    TrainingRun run;
    run.startTime    = nowISO();
    run.netID        = netID;
    run.server       = host;
    run.infile       = trainInfile;
    run.mtxfile      = mtxfile;
    run.neurons      = neurons;
    run.useAdam      = body.value("useAdam", false);
    run.learningRate = body.value("learningRate", 0.001f);
    // Explicit validation file (from request body) takes priority over a split file.
    {
        std::string explicitVal = body.value("validationFile", "");
        if (!explicitVal.empty())
            prep.valFile = m_cfg.mountPoint + explicitVal;
    }

    run.valFile      = prep.valFile;
    run.tenantId     = tenant.id;
    int runID = addRun(run);

    // Register before dispatching so async callbacks are routed.
    {
        std::lock_guard lock(m_networksMu);
        auto& info      = m_networks[netID];
        info.nnsdHost   = host;
        info.valFile    = prep.valFile;
        info.pcaFile    = prep.pcaFile;
        info.infileRel  = infileRel;
        info.mtxfile    = mtxfile;
        info.gtFirst    = gtFirst;
        info.hasHeader  = hasHeader;
        info.categorical = categorical;
        info.nOut       = nOut;
        info.runID      = runID;
        info.tenantId   = tenant.id;
    }

    try {
        auto c = makeClient(host);

        const std::string outfile = tenantPath(tenant, body.value("outfile", ""));
        const std::string stsfile = tenantPath(tenant, body.value("stsfile", ""));

        Packet r = continuing
            ? c->continueTraining(netID, trainInfile, mtxfile, outfile, stsfile,
                hasHeader, gtFirst, categorical,
                static_cast<long>(body.value("trainingTimeout", 0)), maxEpochs)
            : c->train(netID, neurons,
                trainInfile,
                mtxfile,
                outfile,
                stsfile,
                body.value("learningRate",              0.001f),
                body.value("momentum",                  0.9f),
                outputTolerances,
                body.value("trainingSuccessPercentage", 95.0f),
                body.value("nudgeAmount",               0.0f),
                hasHeader,
                gtFirst,
                categorical,
                body.value("activationFunction",        0),
                body.value("weightDecay",               0.0f),
                body.value("dropoutRate",               0.0f),
                body.value("useAdam",                   false),
                body.value("adamBeta1",                 0.9f),
                body.value("adamBeta2",                 0.999f),
                body.value("adamEpsilon",               1e-8f),
                static_cast<long>(body.value("trainingTimeout", 0)),
                maxEpochs, confidenceThreshold);

        if (r.ccode != 0) {
            std::lock_guard lock(m_networksMu);
            m_networks.erase(netID);
            return jsonResp(500, {{"ccode", r.ccode}, {"status", packetStatus(r)}});
        }

        json resp = {
            {"ccode",  r.ccode},
            {"status", packetStatus(r)},
            {"netID",  netID},
            {"server", host}
        };
        if (prep.ok() && (prep.removedFeats > 0 || prep.oversampled > 0 ||
                          !prep.valFile.empty() || prep.pcaDim > 0))
            resp["preprocess"] = prep.toJSON();

        return jsonResp(200, resp);
    } catch (const std::exception& e) {
        std::lock_guard lock(m_networksMu);
        m_networks.erase(netID);
        return jsonResp(502, {{"error", e.what()}});
    }
}

crow::response HttpServer::handleTest(const crow::request& req, const Tenant& tenant) {
    json body;
    try { body = json::parse(req.body); }
    catch (...) { return jsonResp(400, {{"error", "invalid JSON body"}}); }

    int maxEpochs = 0;
    float confidenceThreshold = 0.95f;
    if (!readExecutionParameters(body, maxEpochs, confidenceThreshold))
        return jsonResp(400, {{"error", "invalid maxEpochs or confidenceThreshold"}});


    std::vector<double> outputTolerances;
    if (!readOutputTolerances(body, false, 0, outputTolerances))
        return jsonResp(400, {{"error", "TEST cannot override output tolerances"}});

    const std::string statsFile = body.value("stsfile", "");
    if (statsFile.empty() || statsFile == "/")
        return jsonResp(400, {{"error", "stsfile required"}});

    int netID = body.value("netID", 0);
    if (netID <= 0)
        return jsonResp(400, {{"error", "netID required (> 0)"}});

    std::string host = selectServer();
    if (host.empty())
        return jsonResp(503, {{"error", "no nnsd servers available"}});

    {
        std::lock_guard lock(m_networksMu);
        m_networks[netID].nnsdHost = host;
    }
    try {
        auto c = makeClient(host);
        Packet r = c->test(
            netID,
            tenantPath(tenant, body.value("infile",          "")),
            tenantPath(tenant, body.value("mtxfile",         "")),
            tenantPath(tenant, body.value("outfile",         "")),
            tenantPath(tenant, body.value("failedfactsfile", "")),
            tenantPath(tenant, statsFile),
            body.value("inputFileHasHeader",false),
            body.value("groundTruthFirst",  false),
            body.value("categoricalOutput", false),
            body.value("outputLabelFirst",  true),
            confidenceThreshold);

        if (r.ccode != 0) {
            std::lock_guard lk(m_networksMu);
            m_networks.erase(netID);
            return jsonResp(500, {{"ccode", r.ccode}, {"status", packetStatus(r)}});
        }
        return jsonResp(200, {
            {"ccode", r.ccode}, {"status", packetStatus(r)},
            {"netID", netID},   {"server", host}
        });
    } catch (const std::exception& e) {
        std::lock_guard lk(m_networksMu);
        m_networks.erase(netID);
        return jsonResp(502, {{"error", e.what()}});
    }
}

crow::response HttpServer::handleAnalyze(const crow::request& req, const Tenant& tenant) {
    json body;
    try { body = json::parse(req.body); }
    catch (...) { return jsonResp(400, {{"error", "invalid JSON body"}}); }

    std::string infile = tenantPath(tenant, body.value("infile", ""));
    if (infile.empty() || infile == "/") return jsonResp(400, {{"error", "infile required"}});

    bool gtFirst    = body.value("groundTruthFirst",  false);
    bool hasHeader  = body.value("inputFileHasHeader", false);
    bool categorical = body.value("categoricalOutput", false);
    int  nOut       = body.value("nOut", 1);
    float threshold = body.value("conflictThreshold", 0.85f);

    DatasetAnalyzer da;
    if (!da.load(m_cfg.mountPoint, infile, gtFirst, hasHeader, categorical, nOut))
        return jsonResp(400, {{"error", da.error()}});

    auto info = da.analyze(threshold);
    return jsonResp(200, info.toJSON());
}

crow::response HttpServer::handlePrepare(const crow::request& req, const Tenant& tenant) {
    json body;
    try { body = json::parse(req.body); }
    catch (...) { return jsonResp(400, {{"error", "invalid JSON body"}}); }

    std::string infile = tenantPath(tenant, body.value("infile", ""));
    if (infile.empty() || infile == "/") return jsonResp(400, {{"error", "infile required"}});

    bool gtFirst    = body.value("groundTruthFirst",   false);
    bool hasHeader  = body.value("inputFileHasHeader", false);
    bool categorical = body.value("categoricalOutput", false);
    int  nOut       = body.value("nOut", 1);

    PrepareOptions opts;
    opts.rebalance              = body.value("rebalance",              false);
    opts.removeConstantFeatures = body.value("removeConstantFeatures", false);
    opts.pcaComponents          = body.value("pcaComponents",          0);
    opts.valSplitFraction       = body.value("valSplitFraction",       0.0f);
    opts.conflictThreshold      = body.value("conflictThreshold",      0.85f);
    opts.seed                   = body.value("seed",                   42);

    DatasetAnalyzer da;
    if (!da.load(m_cfg.mountPoint, infile, gtFirst, hasHeader, categorical, nOut))
        return jsonResp(400, {{"error", da.error()}});

    auto result = da.prepare(m_cfg.mountPoint, infile, opts);
    if (!result.ok())
        return jsonResp(500, {{"error", result.error}});

    return jsonResp(200, result.toJSON());
}

crow::response HttpServer::handleRun(const crow::request& req, const Tenant& tenant) {
    json body;
    try { body = json::parse(req.body); }
    catch (...) { return jsonResp(400, {{"error", "invalid JSON body"}}); }

    int netID = body.value("netID", 0);
    if (netID <= 0)
        return jsonResp(400, {{"error", "netID required (> 0)"}});

    std::string host = selectServer();
    if (host.empty())
        return jsonResp(503, {{"error", "no nnsd servers available"}});

    {
        std::lock_guard lock(m_networksMu);
        m_networks[netID].nnsdHost = host;
    }
    try {
        auto c = makeClient(host);
        Packet r = c->run(
            netID,
            tenantPath(tenant, body.value("infile",  "")),
            tenantPath(tenant, body.value("mtxfile",  "")),
            tenantPath(tenant, body.value("outfile",  "")),
            body.value("inputFileHasHeader",false),
            body.value("categoricalOutput", false),
            body.value("outputLabelFirst",  true));

        if (r.ccode != 0) {
            std::lock_guard lk(m_networksMu);
            m_networks.erase(netID);
            return jsonResp(500, {{"ccode", r.ccode}, {"status", packetStatus(r)}});
        }
        return jsonResp(200, {
            {"ccode", r.ccode}, {"status", packetStatus(r)},
            {"netID", netID},   {"server", host}
        });
    } catch (const std::exception& e) {
        std::lock_guard lk(m_networksMu);
        m_networks.erase(netID);
        return jsonResp(502, {{"error", e.what()}});
    }
}

// ---------------------------------------------------------------------------
// Named-model handlers
// ---------------------------------------------------------------------------

crow::response HttpServer::handleModelTrain(const std::string& name,
                                             const crow::request& req,
                                             const Tenant& tenant) {
    json body;
    try { body = json::parse(req.body); }
    catch (...) { return jsonResp(400, {{"error", "invalid JSON body"}}); }

    std::lock_guard admission(m_modelRequestsMu);
    if (!body.is_object() || !validModelName(name))
        return jsonResp(400, {{"error", "invalid model name or request"}});

    // Ensure model entry exists in registry.
    ModelEntry m = m_models.ensure(name, tenant.id);
    if (!m.tenantId.empty() && !tenant.isAdmin && m.tenantId != tenant.id)
        return jsonResp(403, {{"error", "model belongs to another tenant"}});

    {
        std::lock_guard lk(m_networksMu);
        for (const auto& entry : m_networks)
            if (entry.second.modelName == name || entry.first == m.inferenceNetID)
                return jsonResp(409, {{"error", "model operation already in progress"}});
    }
    {
        std::lock_guard lk(m_searchMu);
        if (m_searchSessions.count(name)) return jsonResp(409, {{"error", "search in progress"}});
    }
    int contractInputs = 0, contractOutputs = 0;
    if (!m.problem.is_null()) {
        try {
            const auto p = parseProblem(m.problem);
            const auto training = tenantPath(tenant, p.datasets.training);
            const auto validation = tenantPath(tenant, p.datasets.validation);
            const auto testing = tenantPath(tenant, p.datasets.testing);
            if (training == validation || training == testing || validation == testing)
                return jsonResp(400, {{"error", "dataset paths must be distinct"}});
            const bool continuing = body.value("continueTraining", false);
            for (const char* field : {"infile", "validationFile", "categorical", "groundTruthFirst",
                    "inputFileHasHeader", "outputTolerances", "trainingSuccessPercentage"})
                if (body.contains(field)) return jsonResp(400, {{"error", std::string("registered problem fixes ") + field}});
            body["infile"] = p.datasets.training;
            contractInputs = static_cast<int>(p.schema.inputNames.size());
            contractOutputs = static_cast<int>(modeling::networkOutputWidth(p));
            if (!continuing) {
                body["categorical"] = p.task != modeling::TaskType::Regression;
                body["groundTruthFirst"] = p.schema.targetPosition == modeling::TargetPosition::First;
                body["inputFileHasHeader"] = p.schema.hasHeader;
                body["trainingSuccessPercentage"] = p.success.minimumCorrectPercentage;
                if (p.task == modeling::TaskType::Regression)
                    body["outputTolerances"] = p.success.absoluteOutputTolerances;
                body["validationFile"] = p.datasets.validation;
                if (!body.contains("autoSearch")) body["autoSearch"] = !body.contains("neurons");
                if (body.value("autoSearch", false)) {
                    const int trials = body.value("maxTrials", p.budget.maximumCandidates);
                    if (trials <= 0 || trials > p.budget.maximumCandidates)
                        return jsonResp(400, {{"error", "maxTrials exceeds registered budget"}});
                    body["maxTrials"] = trials;
                }
                if (body.contains("neurons")) {
                    const auto& n = body.at("neurons");
                    if (!n.is_array() || n.size() < 2 || n.front() != contractInputs || n.back() != contractOutputs)
                        return jsonResp(400, {{"error", "architecture conflicts with registered schema"}});
                }
            }
        } catch (const std::exception& e) { return jsonResp(400, {{"error", e.what()}}); }
    }
    const auto inputPath = body.value("infile", std::string{});
    if (inputPath.empty()) return jsonResp(400, {{"error", "infile required"}});
    const std::string infileRel = tenantPath(tenant, inputPath);

    if (body.contains("retrain"))
        return jsonResp(400, {{"error", "use continueTraining instead of retrain"}});
    bool continuing = body.value("continueTraining", false);
    if (continuing && (!m.trained || m.neurons.empty()))
        return jsonResp(400, {{"error", "continuation requires a trained model"}});
    if (continuing && (hasContinuationOverrides(body) || body.contains("neurons") ||
                       body.contains("categorical") || body.contains("groundTruthFirst") ||
                       body.contains("inputFileHasHeader") || body.value("autoSearch", false)))
        return jsonResp(400, {{"error", "continuation cannot override model settings or start a search"}});
    int maxEpochs = 0;
    float confidenceThreshold = 0.95f;
    if (!readExecutionParameters(body, maxEpochs, confidenceThreshold))
        return jsonResp(400, {{"error", "invalid execution parameters"}});

    bool gtFirst     = body.value("groundTruthFirst",   true);
    bool hasHeader   = body.value("inputFileHasHeader", false);
    bool categorical = body.value("categorical",        true);

    // Auto-search mode: triggered when none of the key hyperparameter fields are
    // present in the request body, or when "autoSearch": true is set explicitly.
    bool autoSearch = body.value("autoSearch", false) ||
                      (!body.contains("activationFunction") &&
                       !body.contains("dropoutRate") &&
                       !body.contains("trainingSuccessPercentage") &&
                       !body.contains("neurons"));

    if (autoSearch && !continuing) {
        // Reject if a search is already running for this model.
        {
            std::lock_guard lk(m_searchMu);
            if (m_searchSessions.count(name))
                return jsonResp(409, {{"error", "search already in progress for: " + name}});
        }

        std::string host = selectServer();
        if (host.empty())
            return jsonResp(503, {{"error", "no nnsd servers available"}});

        const std::string absPath = m_cfg.mountPoint + infileRel;
        int outputCount = contractOutputs > 0 ? contractOutputs : 1;
        if (body.contains("neurons")) {
            const auto& neurons = body.at("neurons");
            if (!neurons.is_array() || neurons.size() < 2 || neurons.size() > MAX_LAYERS ||
                !std::all_of(neurons.begin(), neurons.end(), [](const json& value) {
                    return value.is_number_integer() && value.get<double>() > 0 &&
                           value.get<double>() <= std::numeric_limits<int>::max();
                }))
                return jsonResp(400, {{"error", "invalid neurons"}});
            outputCount = neurons.back().get<int>();
        } else if (!categorical && body.contains("outputTolerances") &&
                   body.at("outputTolerances").is_array()) {
            outputCount = static_cast<int>(body.at("outputTolerances").size());
        }
        DatasetStats stats = HyperSearch::analyzeFile(absPath, hasHeader, gtFirst, categorical, outputCount);
        if (stats.N == 0 || (contractInputs && stats.F != contractInputs))
            return jsonResp(400, {{"error", "training file is empty or unreadable"}});

        int maxTrials = body.value("maxTrials", 10);
        if (maxTrials <= 0)
            return jsonResp(400, {{"error", "maxTrials must be positive"}});
        std::vector<TrialConfig> trials = HyperSearch::buildTrials(stats, body, maxTrials);
        if (trials.empty())
            return jsonResp(400, {{"error", "invalid trial architecture or configuration"}});

        std::vector<double> outputTolerances;
        if (!readOutputTolerances(body, !categorical, trials[0].neurons.back(), outputTolerances))
            return jsonResp(400, {{"error", "invalid or prohibited outputTolerances"}});
        for (const auto& trial : trials)
            if (trial.neurons.back() != trials[0].neurons.back())
                return jsonResp(400, {{"error", "search trials must share output dimension"}});

        int anchorNetID = m_nextNetID.fetch_add(1, std::memory_order_relaxed);

        {
            std::lock_guard lk(m_searchMu);
            auto& sess             = m_searchSessions[name];
            sess.modelName         = name;
            if (!m.problem.is_null()) {
                const auto budget = parseProblem(m.problem).budget;
                sess.elapsedLimit = budget.maximumElapsedSeconds;
                sess.serverLimit = budget.maximumServerSeconds;
            }
            sess.trials            = std::move(trials);
            sess.nextTrial         = 0;
            sess.completedTrials   = 0;
            sess.bestScore         = -1e30f;
            sess.bestIdx           = -1;
            sess.finalMtxRel       = m_models.toRelPath(m.mtxFile);
            {
                std::string vf = body.value("validationFile", "");
                sess.valFileRel = vf.empty() ? "" : tenantPath(tenant, vf);
            }
            sess.stsRel            = m_models.toRelPath(m.stsFile);
            sess.infileRel         = infileRel;
            sess.categorical       = categorical;
            sess.outputTolerances  = outputTolerances;
            sess.maxEpochs = maxEpochs;
            sess.confidenceThreshold = confidenceThreshold;
            sess.groundTruthFirst  = gtFirst;
            sess.hasHeader         = hasHeader;
            sess.nnsdHost          = host;
            sess.anchorNetID       = anchorNetID;
        }

        // Register anchor in m_networks as the stable WS subscription target.
        {
            std::lock_guard lk(m_networksMu);
            auto& info       = m_networks[anchorNetID];
            info.nnsdHost    = host;
            info.categorical = categorical;
            info.modelName   = name;
        }

        int numTrials = 0;
        {
            std::lock_guard lk(m_searchMu);
            if (m_searchSessions.count(name))
                numTrials = static_cast<int>(m_searchSessions.at(name).trials.size());
        }

        startSearchTrial(name);

        return jsonResp(200, {
            {"status",    "search started"},
            {"searching", true},
            {"trials",    numTrials},
            {"netID",     anchorNetID},
            {"model",     name},
            {"rows",      stats.N},
            {"features",  stats.F}
        });
    }

    // ── Single-trial path (existing behaviour + activationFunction support) ───

    // Prepare metadata locally; do not publish an untrained architecture.
    if (!continuing) {
        int outputCount = contractOutputs > 0 ? contractOutputs : 1;
        if (body.contains("neurons")) {
            const auto& neurons = body.at("neurons");
            if (!neurons.is_array() || neurons.size() < 2 || neurons.size() > MAX_LAYERS ||
                !std::all_of(neurons.begin(), neurons.end(), [](const json& value) {
                    return value.is_number_integer() && value.get<double>() > 0 &&
                           value.get<double>() <= std::numeric_limits<int>::max();
                }))
                return jsonResp(400, {{"error", "invalid neurons"}});
            m.neurons = neurons.get<std::vector<int>>();
        }
        if (!m.neurons.empty() && !contractOutputs)
            outputCount = m.neurons.back();
        else if (!categorical && body.contains("outputTolerances") &&
                 body.at("outputTolerances").is_array())
            outputCount = static_cast<int>(body.at("outputTolerances").size());
        DatasetStats stats = HyperSearch::analyzeFile(m_cfg.mountPoint + infileRel,
                                                     hasHeader, gtFirst, categorical, outputCount);
        if (stats.N <= 0 || stats.F <= 0 || (contractInputs && stats.F != contractInputs))
            return jsonResp(400, {{"error", "invalid training dataset dimensions"}});
        if (m.neurons.empty()) {
            m.neurons = ModelManager::autoPyramid(stats.F);
            m.neurons.back() = outputCount;
        }
        if (m.neurons.front() != stats.F || m.neurons.size() > MAX_LAYERS ||
            (contractOutputs && m.neurons.back() != contractOutputs))
            return jsonResp(400, {{"error", "architecture does not match training dataset"}});
        m.categorical = categorical;
        m.groundTruthFirst = gtFirst;
        m.inputFileHasHeader = hasHeader;
        m.dropoutRate = body.value("dropoutRate", m.dropoutRate);
        m.activationFunction = body.value("activationFunction", m.activationFunction);
    }

    std::vector<double> outputTolerances;
    if (!readOutputTolerances(body, !continuing && !m.categorical, m.neurons.back(), outputTolerances))
        return jsonResp(400, {{"error", "invalid or prohibited outputTolerances"}});
    std::string host = selectServer();
    if (host.empty())
        return jsonResp(503, {{"error", "no nnsd servers available"}});

    int netID = m_nextNetID.fetch_add(1, std::memory_order_relaxed);
    // Stage training separately from the published matrix, including continuation.
    const std::string candidate = m.mtxFile + ".candidate.mtx";
    std::error_code candidateError;
    std::filesystem::remove(candidate, candidateError);
    if (candidateError) return jsonResp(500, {{"error", candidateError.message()}});
    if (continuing) {
        std::filesystem::copy_file(m.mtxFile, candidate, candidateError);
        if (candidateError) return jsonResp(500, {{"error", candidateError.message()}});
    }
    const std::string mtxRel = m_models.toRelPath(candidate);
    const std::string stsRel = m_models.toRelPath(m.stsFile);

    TrainingRun run;
    run.startTime    = nowISO();
    run.netID        = netID;
    run.server       = host;
    run.infile       = infileRel;
    run.mtxfile      = mtxRel;
    run.neurons      = m.neurons;
    run.learningRate = 0.001f;
    run.tenantId     = tenant.id;
    int runID = addRun(run);

    {
        std::lock_guard lock(m_networksMu);
        auto& info       = m_networks[netID];
        info.nnsdHost    = host;
        info.mtxfile     = mtxRel;
        info.gtFirst     = m.groundTruthFirst;
        info.hasHeader   = m.inputFileHasHeader;
        info.categorical = m.categorical;
        info.nOut        = m.neurons.empty() ? 1 : m.neurons.back();
        info.runID       = runID;
        info.tenantId    = tenant.id;
        info.modelName   = name;
        info.trainingModel = m;
    }

    try {
        auto c = makeClient(host);
        long  timeout = static_cast<long>(body.value("timeout",                   0));
        float tsp     = body.value("trainingSuccessPercentage",                   75.0f);
        float wdecay  = body.value("weightDecay",                                 1e-4f);
        float dropout = body.value("dropoutRate",                                 m.dropoutRate);
        int   actFn   = body.contains("activationFunction")
                            ? body["activationFunction"].get<int>()
                            : m.activationFunction;
        Packet r = continuing
            ? c->continueTraining(netID, infileRel, mtxRel, "", stsRel,
                         m.inputFileHasHeader, m.groundTruthFirst, m.categorical,
                         timeout, maxEpochs)
            : c->train(netID, m.neurons, infileRel, mtxRel, "", stsRel,
                       0.001f, 0.9f, outputTolerances, tsp, 0.0f,
                       m.inputFileHasHeader, m.groundTruthFirst, m.categorical,
                       actFn, wdecay, dropout, true, 0.9f, 0.999f, 1e-8f, timeout,
                       maxEpochs, confidenceThreshold);

        if (r.ccode != 0) {
            updateRun(runID, [&](TrainingRun& r) { r.endTime = nowISO(); r.success = false; });
            std::lock_guard lk(m_networksMu);
            m_networks.erase(netID);
            return jsonResp(500, {{"ccode", r.ccode}, {"status", packetStatus(r)}});
        }
        return jsonResp(200, {
            {"status",  packetStatus(r)},
            {"netID",   netID},
            {"server",  host},
            {"model",   name},
            {"neurons", m.neurons},
            {"continueTraining", continuing}
        });
    } catch (const std::exception& e) {
        updateRun(runID, [&](TrainingRun& r) { r.endTime = nowISO(); r.success = false; });
        std::lock_guard lk(m_networksMu);
        m_networks.erase(netID);
        return jsonResp(502, {{"error", e.what()}});
    }
}

// ── Hyperparameter search helpers ─────────────────────────────────────────────

void HttpServer::startSearchTrial(const std::string& modelName, int retryCount) {
    // NETALREADYPROCESSINGERROR = 16: nnsd is busy with another network.
    // When this happens we put the trial back and retry after a delay rather
    // than immediately marking the trial as failed (which wastes all 10 slots).
    static constexpr int  kNnsdBusyCcode  = 16;
    static constexpr int  kMaxRetries     = 60;   // 60 × 10 s = 10-minute ceiling
    static constexpr auto kRetryDelay     = std::chrono::seconds(10);
    // Read the next pending trial from the session (under m_searchMu).
    int          trialIdx = -1;
    bool budgetExpired = false;
    TrialConfig  trial;
    std::vector<double> outputTolerances;
    int          anchorNetID = -1;
    std::string  infileRel, nnsdHost, stsRel, finalMtxRel, valFileRel;
    bool         categorical = true, gtFirst = true, hasHeader = false;
    int          totalTrials = 0;
    int          maxEpochs = 0;
    float        confidenceThreshold = 0.95f;

    {
        std::lock_guard lk(m_searchMu);
        auto it = m_searchSessions.find(modelName);
        if (it == m_searchSessions.end()) return;
        auto& sess = it->second;
        if (sess.nextTrial >= static_cast<int>(sess.trials.size())) return;
        budgetExpired = sess.remaining() < 1.0;
        if (!budgetExpired) {
            trialIdx     = sess.nextTrial++;
            trial        = sess.trials[trialIdx];
            outputTolerances = sess.outputTolerances;
            maxEpochs = sess.maxEpochs;
            confidenceThreshold = sess.confidenceThreshold;
            anchorNetID  = sess.anchorNetID;
            infileRel    = sess.infileRel;
            nnsdHost     = sess.nnsdHost;
            stsRel       = sess.stsRel;
            finalMtxRel  = sess.finalMtxRel;
            valFileRel   = sess.valFileRel;
            categorical  = sess.categorical;
            gtFirst      = sess.groundTruthFirst;
            hasHeader    = sess.hasHeader;
            totalTrials  = static_cast<int>(sess.trials.size());
            trial.timeout = static_cast<long>(std::min<double>(
                std::max(1L, trial.timeout), std::floor(sess.remaining())));
            sess.dispatched = std::chrono::steady_clock::now();
        }
    }
    if (budgetExpired) { finalizeSearch(modelName); return; }

    // Derive the nnsd-relative path for this trial's matrix file.
    // finalMtxRel looks like "/models/name.mtx"; strip the extension to build the temp name.
    std::string base = finalMtxRel;
    auto dot = base.rfind('.');
    if (dot != std::string::npos) base = base.substr(0, dot);
    std::string trialMtxRel = base + "_search_" + std::to_string(trialIdx) + ".mtx";

    int trialNetID = m_nextNetID.fetch_add(1, std::memory_order_relaxed);

    {
        std::lock_guard lk(m_networksMu);
        auto& info           = m_networks[trialNetID];
        info.nnsdHost        = nnsdHost;
        info.mtxfile         = trialMtxRel;
        info.gtFirst         = gtFirst;
        info.hasHeader       = hasHeader;
        info.categorical     = categorical;
        info.nOut            = trial.neurons.back();
        info.valFile         = valFileRel.empty() ? "" : m_cfg.mountPoint + valFileRel;
        info.searchModelName = modelName;
        info.searchAnchorID  = anchorNetID;
        info.searchTrialIdx  = trialIdx;
    }

    broadcastJSON(anchorNetID, {
        {"type",       "searchTrialStart"},
        {"netID",      anchorNetID},
        {"trialNetID", trialNetID},
        {"trial",      trialIdx},
        {"total",      totalTrials},
        {"label",      trial.label},
        {"activation", trial.activationFunction},
        {"dropout",    trial.dropoutRate},
        {"target",     trial.trainingSuccessPercentage},
        {"neurons",    trial.neurons}
    });

    try {
        auto c = makeClient(nnsdHost);
        Packet ack = c->train(
            trialNetID, trial.neurons, infileRel, trialMtxRel, "", stsRel,
            0.001f, 0.9f, outputTolerances, trial.trainingSuccessPercentage, 0.0f,
            hasHeader, gtFirst, categorical,
            trial.activationFunction, trial.weightDecay, trial.dropoutRate,
            true, 0.9f, 0.999f, 1e-8f, trial.timeout, maxEpochs, confidenceThreshold);

        if (ack.ccode != 0) {
            logLine("search", modelName + " trial " + std::to_string(trialIdx) +
                    " rejected ccode=" + std::to_string(ack.ccode));
            {
                std::lock_guard lk(m_networksMu);
                m_networks.erase(trialNetID);
            }

            if (ack.ccode == kNnsdBusyCcode && retryCount < kMaxRetries) {
                // nnsd is busy — put the trial back and retry after a delay.
                {
                    std::lock_guard lk(m_searchMu);
                    auto it = m_searchSessions.find(modelName);
                    if (it != m_searchSessions.end()) {
                        it->second.charge();
                        it->second.nextTrial = trialIdx;
                    }  // rewind
                }
                logLine("search", modelName + " trial " + std::to_string(trialIdx) +
                        " nnsd busy, retry in 10s (attempt " +
                        std::to_string(retryCount + 1) + "/" + std::to_string(kMaxRetries) + ")");
                std::thread([this, modelName, retryCount]() {
                    std::this_thread::sleep_for(kRetryDelay);
                    // Check session still exists before retrying.
                    {
                        std::lock_guard lk(m_searchMu);
                        if (!m_searchSessions.count(modelName)) return;
                    }
                    startSearchTrial(modelName, retryCount + 1);
                }).detach();
            } else {
                Packet fake;
                advanceSearch(modelName, trialIdx, fake, false);
            }
        }
    } catch (const std::exception& e) {
        logLine("search", modelName + " trial " + std::to_string(trialIdx) +
                " exception: " + e.what());
        {
            std::lock_guard lk(m_networksMu);
            m_networks.erase(trialNetID);
        }
        Packet fake;
        advanceSearch(modelName, trialIdx, fake, false);
    }
}

void HttpServer::advanceSearch(const std::string& modelName, int trialIdx,
                                const Packet& p, bool success) {
    int   anchorNetID  = -1;
    bool  allDone      = false;
    int   bestIdx      = -1;
    float bestScore    = -1e30f;
    int   totalTrials  = 0;
    std::string finalMtxRel;

    {
        std::lock_guard lk(m_searchMu);
        auto it = m_searchSessions.find(modelName);
        if (it == m_searchSessions.end()) return;
        auto& sess    = it->second;
        anchorNetID   = sess.anchorNetID;
        finalMtxRel   = sess.finalMtxRel;
        totalTrials   = static_cast<int>(sess.trials.size());

        sess.charge();
        success = success && p.numInputRows > 0 && std::isfinite(p.percentFactsCorrect);
        if (success) {
            float score = p.percentFactsCorrect;
            if (score > sess.bestScore) {
                sess.bestScore = score;
                sess.bestIdx   = trialIdx;
            }
        }
        sess.completedTrials++;
        allDone   = (sess.completedTrials >= totalTrials || sess.remaining() < 1.0);
        bestIdx   = sess.bestIdx;
        bestScore = sess.bestScore;
    }

    // Record completed trial scores independently of WebSocket subscribers.
    logLine("search-audit", json{{"anchor", anchorNetID}, {"trial", trialIdx},
        {"success", success}, {"score", success ? p.percentFactsCorrect : 0.0f}}.dump());

    // Broadcast progress (outside mutex).
    float displayScore = success ? p.percentFactsCorrect : 0.0f;
    broadcastJSON(anchorNetID, {
        {"type",      "searchProgress"},
        {"netID",     anchorNetID},
        {"trial",     trialIdx},
        {"total",     totalTrials},
        {"success",   success},
        {"score",     displayScore},
        {"bestTrial", bestIdx},
        {"bestScore", bestIdx >= 0 ? bestScore : 0.0f}
    });

    if (allDone)
        finalizeSearch(modelName);
    else
        startSearchTrial(modelName);
}

void HttpServer::finalizeSearch(const std::string& modelName) {
    int                      anchorNetID = -1;
    int                      bestIdx     = -1;
    float                    bestScore   = -1e30f;
    std::vector<TrialConfig> trials;
    std::string              finalMtxRel;
    bool categorical = true, groundTruthFirst = true, hasHeader = false;
    double serverSeconds = 0, elapsedSeconds = 0;
    int completedTrials = 0;

    {
        std::lock_guard lk(m_searchMu);
        auto it = m_searchSessions.find(modelName);
        if (it == m_searchSessions.end()) return;
        auto& sess  = it->second;
        anchorNetID = sess.anchorNetID;
        bestIdx     = sess.bestIdx;
        bestScore   = sess.bestScore;
        finalMtxRel = sess.finalMtxRel;
        trials      = sess.trials;
        serverSeconds = sess.serverSeconds;
        elapsedSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - sess.started).count();
        completedTrials = sess.completedTrials;
        categorical = sess.categorical;
        groundTruthFirst = sess.groundTruthFirst;
        hasHeader = sess.hasHeader;
    }

    std::string finalMtxAbs = m_cfg.mountPoint + finalMtxRel;
    std::string base = finalMtxAbs;
    auto dot = base.rfind('.');
    if (dot != std::string::npos) base = base.substr(0, dot);
    // Optional acceptance diagnostics: preserve trial checkpoints before cleanup.
    // Disabled by default; the harness supplies an isolated existing directory.
    if (const char* auditDir = std::getenv("NNSD_SEARCH_AUDIT_DIR")) {
        for (int i = 0; i < static_cast<int>(trials.size()); ++i) {
            std::error_code error;
            const auto source = base + "_search_" + std::to_string(i) + ".mtx";
            const auto destination = std::filesystem::path(auditDir) /
                (std::to_string(anchorNetID) + "-" + std::to_string(i) + ".mtx");
            std::filesystem::copy_file(source, destination, error);
            if (error)
                logLine("search-audit", "checkpoint copy failed: " + error.message());
        }
    }
    // Install the selected trial directly. Both paths are in the same directory,
    // so rename replaces the old matrix atomically on the supported POSIX host.
    bool installed = false;
    std::string installError;
    if (bestIdx >= 0) {
        std::string trialMtxAbs = base + "_search_" + std::to_string(bestIdx) + ".mtx";
        std::error_code error;
        std::filesystem::rename(trialMtxAbs, finalMtxAbs, error);
        installed = !error;
        if (error) {
            installError = "install best model failed: " + error.message();
            logLine("search", installError);
        }
    }

    // Cleanup must not prevent completion or registry updates.
    for (int i = 0; i < static_cast<int>(trials.size()); i++) {
        std::string p = base + "_search_" + std::to_string(i) + ".mtx";
        std::error_code error;
        std::filesystem::remove(p, error);
        for (const char* suffix : {".validation.pred.csv", ".validation.fail.csv", ".validation.pred.csv.stats.csv"})
            std::filesystem::remove(p + suffix, error);
        if (error)
            logLine("search", "cleanup failed: " + error.message());
    }

    // Update the model registry with the best trial's hyperparameters.
    if (installed) {
        const auto& bt = trials[bestIdx];
        m_models.update(modelName, [&](ModelEntry& me) {
            me.neurons              = bt.neurons;
            me.categorical          = categorical;
            me.groundTruthFirst     = groundTruthFirst;
            me.inputFileHasHeader   = hasHeader;
            me.dropoutRate          = bt.dropoutRate;
            me.activationFunction   = bt.activationFunction;
            me.trained              = true;
            me.lastAccuracy         = bestScore;
            me.lastTrainDate        = nowISO();
        });
        m_models.save();
    }

    // Broadcast completion.
    json doneMsg = {{"type", "searchComplete"}, {"netID", anchorNetID},
                    {"bestTrial", installed ? bestIdx : -1}, {"trials", static_cast<int>(trials.size())}};
    doneMsg["serverSeconds"] = serverSeconds;
    doneMsg["elapsedSeconds"] = elapsedSeconds;
    doneMsg["completedTrials"] = completedTrials;
    if (installed) {
        const auto& bt = trials[bestIdx];
        doneMsg["bestScore"]      = bestScore;
        doneMsg["bestNeurons"]    = bt.neurons;
        doneMsg["bestDropout"]    = bt.dropoutRate;
        doneMsg["bestActivation"] = bt.activationFunction;
        doneMsg["bestTarget"]     = bt.trainingSuccessPercentage;
    } else {
        doneMsg["error"] = installError.empty() ? "all trials failed" : installError;
    }
    broadcastJSON(anchorNetID, doneMsg);

    // Cleanup anchor entry and session.
    {
        std::lock_guard lk(m_networksMu);
        m_networks.erase(anchorNetID);
    }
    {
        std::lock_guard lk(m_searchMu);
        m_searchSessions.erase(modelName);
    }
}

crow::response HttpServer::handleModelTest(const std::string& name,
                                            const crow::request& req,
                                            const Tenant& tenant) {
    std::lock_guard admission(m_modelRequestsMu);
    if (!req.body.empty()) {
        auto body = json::parse(req.body, nullptr, false);
        if (!body.is_object() || !body.empty())
            return jsonResp(400, {{"error", "test accepts no overrides"}});
    }
    const auto m = m_models.find(name);
    if (m.name.empty()) return jsonResp(404, {{"error", "model not found"}});
    if (m.tenantId != tenant.id)
        return jsonResp(403, {{"error", "test requires the registering tenant"}});
    if (!m.trained || m.problem.is_null())
        return jsonResp(409, {{"error", "trained registered model required"}});
    modeling::BusinessProblem problem;
    try { problem = parseProblem(m.problem); }
    catch (const std::exception& e) { return jsonResp(409, {{"error", e.what()}}); }
    if (!modeling::validateBusinessProblem(problem).empty())
        return jsonResp(409, {{"error", "invalid persisted business problem"}});
    {
        std::lock_guard lk(m_networksMu);
        for (const auto& entry : m_networks)
            if (entry.second.modelName == name || entry.first == m.inferenceNetID)
                return jsonResp(409, {{"error", "model operation in progress"}});
    }
    {
        std::lock_guard lk(m_searchMu);
        if (m_searchSessions.count(name))
            return jsonResp(409, {{"error", "search in progress"}});
    }
    const auto host = selectServer();
    if (host.empty()) return jsonResp(503, {{"error", "no nnsd servers available"}});
    const int id = m_nextNetID.fetch_add(1, std::memory_order_relaxed);
    const auto base = m.mtxFile + ".test-" + std::to_string(id);
    const auto matrix = base + ".mtx";
    std::error_code ec;
    std::filesystem::copy_file(m.mtxFile, matrix, ec);
    if (ec) return jsonResp(500, {{"error", ec.message()}});
    auto waiter = std::make_shared<RunWaiter>();
    { std::lock_guard lk(m_runWaitersMu); m_runWaiters[id] = waiter; }
    { std::lock_guard lk(m_networksMu); m_networks[id].modelName = name; }
    auto cleanup = [&] {
        { std::lock_guard lk(m_runWaitersMu); m_runWaiters.erase(id); }
        { std::lock_guard lk(m_networksMu); m_networks.erase(id); }
        for (const auto& path : {matrix, base + ".pred.csv", base + ".fail.csv", base + ".stats.csv"})
            std::filesystem::remove(path, ec);
    };
    try {
        auto c = makeClient(host);
        auto ack = c->test(id, tenantPath(tenant, problem.datasets.testing),
            m_models.toRelPath(matrix), m_models.toRelPath(base + ".pred.csv"),
            m_models.toRelPath(base + ".fail.csv"), m_models.toRelPath(base + ".stats.csv"),
            m.inputFileHasHeader, m.groundTruthFirst, m.categorical);
        if (ack.ccode != 0) {
            cleanup();
            return jsonResp(500, {{"error", packetStatus(ack)}});
        }
        std::unique_lock lk(waiter->mu);
        if (!waiter->cv.wait_for(lk, std::chrono::seconds(60), [&]{ return waiter->done; })) {
            lk.unlock();
            // The engine may still be reading/writing private test files.
            // Do not delete them until completion is known.
            try { c->cancel(id); } catch (...) {}
            { std::lock_guard guard(m_runWaitersMu); m_runWaiters.erase(id); }
            { std::lock_guard guard(m_networksMu); m_networks.erase(id); }
            return jsonResp(504, {{"error", "test timed out; cancellation requested"}});
        }
        const auto result = waiter->result;
        const bool success = waiter->success;
        lk.unlock();
        cleanup();
        if (!success || result.numInputRows <= 0 || !std::isfinite(result.percentFactsCorrect))
            return jsonResp(500, {{"error", "test failed or empty population"}});
        json evaluation = {{"model", name}, {"task", m.problem.at("task")},
            {"population", "testing"}, {"rows", result.numInputRows},
            {"percentFactsCorrect", result.percentFactsCorrect},
            {"minimumCorrectPercentage", problem.success.minimumCorrectPercentage},
            {"passed", result.percentFactsCorrect >= problem.success.minimumCorrectPercentage},
            {"meanObjectiveLoss", result.meanObjectiveLoss}};
        if (!m.categorical) {
            evaluation["mae"] = result.mae;
            evaluation["rmse"] = result.rmse;
            evaluation["absoluteOutputTolerances"] = problem.success.absoluteOutputTolerances;
        }
        return jsonResp(200, evaluation);
    } catch (const std::exception& e) {
        // A transport failure may occur after dispatch; leave private files intact.
        { std::lock_guard lk(m_runWaitersMu); m_runWaiters.erase(id); }
        { std::lock_guard lk(m_networksMu); m_networks.erase(id); }
        return jsonResp(502, {{"error", e.what()}});
    }
}

crow::response HttpServer::handleModelPredict(const std::string& name,
                                               const crow::request& req,
                                               const Tenant& tenant) {
    std::lock_guard admission(m_modelRequestsMu);
    json body;
    try { body = json::parse(req.body); }
    catch (...) { return jsonResp(400, {{"error", "invalid JSON body"}}); }

    ModelEntry m = m_models.find(name);
    if (m.name.empty())
        return jsonResp(404, {{"error", "model not found: " + name}});
    if (!tenant.isAdmin && !m.tenantId.empty() && m.tenantId != tenant.id)
        return jsonResp(403, {{"error", "model belongs to another tenant"}});
    {
        std::lock_guard lk(m_networksMu);
        for (const auto& entry : m_networks)
            if (entry.second.modelName == name)
                return jsonResp(409, {{"error", "model operation in progress"}});
    }
    {
        std::lock_guard lk(m_searchMu);
        if (m_searchSessions.count(name))
            return jsonResp(409, {{"error", "search in progress"}});
    }
    if (!m.trained)
        return jsonResp(409, {{"error", "model not yet trained: " + name}});

    if (!body.contains("rows") || !body["rows"].is_array())
        return jsonResp(400, {{"error", "rows array required"}});
    const auto& rows = body["rows"];
    if (rows.empty())
        return jsonResp(400, {{"error", "rows array is empty"}});

    if (m.neurons.size() < 2 || m.neurons.front() <= 0 || m.neurons.back() <= 0)
        return jsonResp(500, {{"error", "invalid model architecture"}});
    for (const auto& row : rows) {
        if (!row.is_array() || row.size() != static_cast<std::size_t>(m.neurons.front()))
            return jsonResp(400, {{"error", "invalid prediction input dimensions"}});
        for (const auto& value : row)
            if (!value.is_number() || !std::isfinite(value.get<double>()))
                return jsonResp(400, {{"error", "invalid prediction input number"}});
    }

    const int inferID = m.inferenceNetID;
    {
        std::lock_guard lk(m_networksMu);
        if (m_networks.count(inferID))
            return jsonResp(503, {{"error", "inference already in progress for this model"}});
        m_networks[inferID].categorical = m.categorical;
        m_networks[inferID].tenantId    = tenant.id;
    }

    {
        std::ofstream f(m.predInFile);
        if (!f) {
            std::lock_guard lk(m_networksMu);
            m_networks.erase(inferID);
            return jsonResp(500, {{"error", "cannot write predict input file"}});
        }
        f << std::setprecision(std::numeric_limits<double>::max_digits10);
        for (const auto& row : rows) {
            bool first = true;
            for (const auto& v : row) {
                if (!first) f << ',';
                f << v.template get<double>();
                first = false;
            }
            f << '\n';
        }
    }

    std::string host = selectServer();
    if (host.empty()) {
        std::lock_guard lk(m_networksMu);
        m_networks.erase(inferID);
        return jsonResp(503, {{"error", "no nnsd servers available"}});
    }
    { std::lock_guard lk(m_networksMu); m_networks[inferID].nnsdHost = host; }

    auto waiter = std::make_shared<RunWaiter>();
    { std::lock_guard lk(m_runWaitersMu); m_runWaiters[inferID] = waiter; }

    try {
        auto c = makeClient(host);
        // Match the persisted task; the engine determines classification labels.
        Packet r = c->run(inferID,
            m_models.toRelPath(m.predInFile),
            m_models.toRelPath(m.mtxFile),
            m_models.toRelPath(m.predOutFile),
            false, m.categorical, false);

        if (r.ccode != 0) {
            { std::lock_guard lk(m_runWaitersMu); m_runWaiters.erase(inferID); }
            std::lock_guard lk(m_networksMu);
            m_networks.erase(inferID);
            return jsonResp(500, {{"ccode", r.ccode}, {"status", packetStatus(r)}});
        }
    } catch (const std::exception& e) {
        { std::lock_guard lk(m_runWaitersMu); m_runWaiters.erase(inferID); }
        std::lock_guard lk(m_networksMu);
        m_networks.erase(inferID);
        return jsonResp(502, {{"error", e.what()}});
    }

    {
        std::unique_lock lk(waiter->mu);
        bool done = waiter->cv.wait_for(lk, std::chrono::seconds(60),
                                         [&]{ return waiter->done; });
        if (!done || !waiter->success) {
            std::lock_guard nlk(m_networksMu);
            m_networks.erase(inferID);
            if (!done) return jsonResp(504, {{"error", "inference timed out"}});
            return jsonResp(500, {{"error", "nnsd inference failed"}});
        }
    }

    json predictions = json::array();
    try {
        std::ifstream f(m.predOutFile);
        if (!f) throw std::runtime_error("cannot read predict output file");
        for (const auto& values : readPredictionOutput(
                 f, m.neurons.front(), m.neurons.back(), m.categorical, rows.size())) {
            if (m.categorical)
                predictions.push_back({{"class", static_cast<int>(values.front())}});
            else if (values.size() == 1)
                predictions.push_back({{"value", values.front()}});
            else
                predictions.push_back({{"values", values}});
        }
    } catch (const std::exception& e) {
        std::lock_guard lk(m_networksMu);
        m_networks.erase(inferID);
        return jsonResp(500, {{"error", e.what()}});
    }
    { std::lock_guard lk(m_networksMu); m_networks.erase(inferID); }
    return jsonResp(200, {{"predictions", predictions}, {"model", name}});
}

crow::response HttpServer::handleModelHistory(const std::string& name,
                                               const Tenant& tenant) {
    ModelEntry m = m_models.find(name);
    if (m.name.empty())
        return jsonResp(404, {{"error", "model not found: " + name}});
    if (!tenant.isAdmin && !m.tenantId.empty() && m.tenantId != tenant.id)
        return jsonResp(403, {{"error", "model belongs to another tenant"}});

    json arr = json::array();
    std::ifstream f(m.stsFile);
    if (!f.is_open()) return jsonResp(200, arr);

    auto unquote = [](std::string s) {
        if (s.size() >= 2 && s.front() == '"' && s.back() == '"')
            s = s.substr(1, s.size() - 2);
        return s;
    };

    std::string line;
    bool firstLine = true;
    while (std::getline(f, line)) {
        if (firstLine) { firstLine = false; continue; }
        if (line.empty()) continue;
        std::istringstream ss(line);
        std::string date, time, filePass, passFail, sse, pct;
        std::getline(ss, date,     ',');
        std::getline(ss, time,     ',');
        std::getline(ss, filePass, ',');
        std::getline(ss, passFail, ',');
        std::getline(ss, sse,      ',');
        std::getline(ss, pct,      ',');
        try {
            arr.push_back({
                {"date",     unquote(date)},
                {"time",     unquote(time)},
                {"pass",     std::stoi(filePass)},
                {"result",   unquote(passFail)},
                {"sse",      std::stof(sse)},
                {"accuracy", std::stof(pct)},
            });
        } catch (...) {}
    }
    return jsonResp(200, arr);
}
