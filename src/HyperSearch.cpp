#include "HyperSearch.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

using json = nlohmann::json;

// ── Activation name helper ────────────────────────────────────────────────────

const char* HyperSearch::activationName(int fn) {
    switch (fn) {
        case ACTIVATION_TANH:       return "Tanh";
        case ACTIVATION_RELU:       return "ReLU";
        case ACTIVATION_LEAKY_RELU: return "LeakyReLU";
        default:                    return "Sigmoid";
    }
}

// ── Architecture builders ─────────────────────────────────────────────────────

// Single hidden layer, modest width — suits Tiny/Small datasets.
std::vector<int> HyperSearch::makeSmallArch(int F, int nOut) {
    int w = std::max(8, std::min(32, F / 4));
    return {F, w, nOut};
}

// Two hidden layers — suits Medium datasets and as a lighter alternative for Large.
std::vector<int> HyperSearch::makeMediumArch(int F, int nOut) {
    int w1 = std::min(128, std::max(16, F / 4));
    int w2 = std::max(8,   w1 / 4);
    if (w2 >= w1) return {F, w1, nOut};
    return {F, w1, w2, nOut};
}

// ── File analyser ─────────────────────────────────────────────────────────────

DatasetStats HyperSearch::analyzeFile(const std::string& absPath,
                                       bool hasHeader,
                                       bool labelFirst,
                                       bool categorical, int outputCount) {
    DatasetStats s;
    s.categorical = categorical;
    if (outputCount <= 0) return s;
    s.nOut = outputCount;

    std::ifstream f(absPath);
    if (!f.is_open()) return s;

    std::string line;
    if (hasHeader && !std::getline(f, line)) return s;

    int posCount = 0, negCount = 0;
    bool firstDataLine = true;

    while (std::getline(f, line)) {
        if (line.empty()) continue;
        s.N++;

        int cols = 1;
        for (char c : line) if (c == ',') cols++;
        if (firstDataLine) {
            s.F = cols - (categorical ? 1 : outputCount);
            if (s.F <= 0) return DatasetStats{};
            firstDataLine = false;
        } else if (cols != s.F + (categorical ? 1 : outputCount)) {
            return DatasetStats{};
        }

        if (categorical) {
            std::string labelStr;
            if (labelFirst) {
                auto pos = line.find(',');
                labelStr = (pos != std::string::npos) ? line.substr(0, pos) : line;
            } else {
                auto pos = line.rfind(',');
                labelStr = (pos != std::string::npos) ? line.substr(pos + 1) : line;
            }
            try {
                if (std::stoi(labelStr) == 1) posCount++;
                else negCount++;
            } catch (...) {}
        }
    }

    if (categorical && (posCount + negCount) > 0) {
        s.positiveRate   = static_cast<float>(posCount) / static_cast<float>(posCount + negCount);
        int maj          = std::max(posCount, negCount);
        int mn           = std::min(posCount, negCount);
        s.imbalanceRatio = (mn > 0) ? static_cast<float>(maj) / static_cast<float>(mn) : 100.0f;
    }

    return s;
}

// ── Trial builder ─────────────────────────────────────────────────────────────

std::vector<TrialConfig> HyperSearch::buildTrials(const DatasetStats& s,
                                                   const json& body,
                                                   int maxTrials) {
    if (maxTrials <= 0 || s.N <= 0 || s.F <= 0 || s.nOut <= 0) return {};
    // Size bucket
    enum Bucket { TINY, SMALL, MEDIUM, LARGE };
    Bucket bucket = (s.N < 300)   ? TINY  :
                    (s.N < 2000)  ? SMALL :
                    (s.N < 15000) ? MEDIUM : LARGE;

    // Per-trial timeout: respect caller's timeoutTotal or derive from N
    long totalBudget = body.value("timeoutTotal", std::max(600L, static_cast<long>(s.N) * 2));
    long perTrial    = std::max(60L, totalBudget / maxTrials);

    // Weight decay: fixed per bucket (overridable)
    float wdecay = (bucket == TINY)  ? 1e-3f :
                   (bucket == LARGE) ? 1e-5f : 1e-4f;
    if (body.contains("weightDecay"))
        wdecay = body["weightDecay"].get<float>();

    // ── Feasible sets for each free dimension ─────────────────────────────

    // Architectures
    std::vector<std::vector<int>> archs;
    std::vector<int> pyramid = {s.F};
    int width = s.F;
    while (width > 32 && pyramid.size() < MAX_LAYERS - 1) {
        width /= 4;
        pyramid.push_back(width);
    }
    pyramid.push_back(s.nOut);
    if (body.contains("neurons")) {
        archs.push_back(body["neurons"].get<std::vector<int>>());
    } else {
        switch (bucket) {
            case TINY:
                archs.push_back(makeSmallArch(s.F, s.nOut));
                archs.push_back(pyramid);
                break;
            case SMALL:
                archs.push_back(makeSmallArch(s.F, s.nOut));
                archs.push_back(makeMediumArch(s.F, s.nOut));
                archs.push_back(pyramid);
                break;
            case MEDIUM:
                archs.push_back(makeMediumArch(s.F, s.nOut));
                archs.push_back(pyramid);
                break;
            case LARGE:
                archs.push_back(pyramid);
                break;
        }
        // Deduplicate identical architectures (can occur for small F)
        archs.erase(std::unique(archs.begin(), archs.end()), archs.end());
    }

    for (const auto& arch : archs) {
        if (arch.size() < 2 || arch.size() > MAX_LAYERS ||
            arch.front() != s.F || arch.back() != s.nOut ||
            std::any_of(arch.begin(), arch.end(), [](int n) { return n <= 0; }))
            return {};
    }

    // Dropout rates
    std::vector<float> dropouts;
    if (body.contains("dropoutRate")) {
        dropouts.push_back(body["dropoutRate"].get<float>());
    } else {
        switch (bucket) {
            case TINY:
            case SMALL:
                dropouts = {0.0f};
                break;
            case MEDIUM:
                dropouts = {0.0f, 0.2f};
                break;
            case LARGE:
                dropouts = {0.2f, 0.3f, 0.5f};
                break;
        }
    }

    // Activation functions
    std::vector<int> activations;
    if (body.contains("activationFunction")) {
        activations.push_back(body["activationFunction"].get<int>());
    } else {
        activations = {ACTIVATION_SIGMOID, ACTIVATION_RELU, ACTIVATION_LEAKY_RELU};
        if (bucket == TINY || bucket == SMALL)
            activations.push_back(ACTIVATION_TANH);
    }

    // Training success targets
    std::vector<float> targets;
    if (body.contains("trainingSuccessPercentage")) {
        targets.push_back(body["trainingSuccessPercentage"].get<float>());
    } else if (s.categorical) {
        float cap = (bucket == TINY || bucket == SMALL) ? 90.0f : 95.0f;
        if (s.imbalanceRatio > 10.0f) {
            targets = {std::min(75.0f, cap), std::min(70.0f, cap)};
        } else if (s.imbalanceRatio > 3.0f) {
            targets = {std::min(85.0f, cap), std::min(80.0f, cap)};
        } else {
            targets = {cap, std::min(90.0f, cap)};
        }
        if (targets.size() > 1 && targets[0] == targets[1]) targets.pop_back();
    } else {
        targets = {100.0f};  // regression can reach 100% within business tolerances
    }

    // ── Generate cross-product: activation × dropout × arch × target ──────
    // Order matters for diversity: activation is the outermost loop so the
    // trimming pass at the end naturally keeps one trial per activation first.

    std::vector<TrialConfig> candidates;
    for (int af : activations) {
        for (float dr : dropouts) {
            for (const auto& arch : archs) {
                // Cap dropout for very shallow architectures
                float effectiveDr = dr;
                if (arch.size() <= 2) effectiveDr = 0.0f;         // no hidden layer
                else if (arch.size() == 3 && effectiveDr > 0.2f)  // one hidden layer
                    effectiveDr = 0.2f;

                for (float tsp : targets) {
                    TrialConfig tc;
                    tc.neurons                   = arch;
                    tc.dropoutRate               = effectiveDr;
                    tc.activationFunction        = af;
                    tc.trainingSuccessPercentage = tsp;
                    tc.weightDecay               = wdecay;
                    tc.timeout                   = perTrial;

                    // Human-readable label for WS messages
                    std::ostringstream lbl;
                    lbl << activationName(af)
                        << " arch=" << arch.size() - 2 << "hl"
                        << " dr=" << effectiveDr
                        << " tsp=" << tsp << "%";
                    tc.label = lbl.str();

                    candidates.push_back(tc);
                }
            }
        }
    }

    // ── Deduplicate ───────────────────────────────────────────────────────
    auto isDup = [](const TrialConfig& a, const TrialConfig& b) {
        return a.neurons == b.neurons &&
               a.dropoutRate == b.dropoutRate &&
               a.activationFunction == b.activationFunction &&
               a.trainingSuccessPercentage == b.trainingSuccessPercentage;
    };
    std::vector<TrialConfig> unique;
    for (auto& c : candidates) {
        bool dup = false;
        for (auto& u : unique) if (isDup(c, u)) { dup = true; break; }
        if (!dup) unique.push_back(c);
    }

    if (static_cast<int>(unique.size()) <= maxTrials) return unique;

    // ── Trim to maxTrials preserving activation diversity ─────────────────
    // First pass: one trial per activation function
    std::vector<TrialConfig> result;
    std::vector<int> coveredActs;
    for (auto& c : unique) {
        if (static_cast<int>(result.size()) >= maxTrials) break;
        if (std::find(coveredActs.begin(), coveredActs.end(), c.activationFunction)
                == coveredActs.end()) {
            result.push_back(c);
            coveredActs.push_back(c.activationFunction);
        }
    }
    // Second pass: fill remaining slots with remaining unique configs
    for (auto& c : unique) {
        if (static_cast<int>(result.size()) >= maxTrials) break;
        bool already = false;
        for (auto& r : result) if (isDup(c, r)) { already = true; break; }
        if (!already) result.push_back(c);
    }
    return result;
}
