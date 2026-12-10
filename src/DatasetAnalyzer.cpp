#include "DatasetAnalyzer.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <unordered_set>

using json = nlohmann::json;

// ─── JSON serialisation ───────────────────────────────────────────────────────

json DatasetInfo::toJSON() const {
    json j;
    j["rows"]          = rows;
    j["inputFeatures"] = inputFeatures;
    j["categorical"]   = categorical;
    j["allBinary"]     = allBinary;
    j["numClasses"]    = numClasses;
    j["majorityPct"]   = majorityPct;

    json cd = json::array();
    for (auto& [cls, cs] : classDist)
        cd.push_back({{"class", cls}, {"count", cs.count}, {"pct", cs.pct}});
    j["classDist"] = cd;

    j["conflictPairs"]    = conflictPairs;
    j["conflictRows"]     = conflictRows;
    j["accuracyCeiling"]  = accuracyCeiling;

    j["constantFeatures"]        = constantFeatures;
    j["constantFeatureIndices"]  = constantFeatureIndices;
    return j;
}

json PrepareResult::toJSON() const {
    json j;
    j["trainFile"]   = trainFile;
    j["valFile"]     = valFile;
    j["pcaFile"]     = pcaFile;
    j["trainRows"]   = trainRows;
    j["valRows"]     = valRows;
    j["removedFeats"] = removedFeats;
    j["oversampled"] = oversampled;
    j["pcaDim"]      = pcaDim;
    j["error"]       = error;
    return j;
}

json ConfusionMatrix::toJSON() const {
    return {
        {"tp", tp}, {"fp", fp}, {"tn", tn}, {"fn", fn},
        {"accuracy",    accuracy()},
        {"precision",   precision()},
        {"recall",      recall()},
        {"specificity", specificity()},
        {"f1",          f1()}
    };
}

// ─── CSV parsing helper ───────────────────────────────────────────────────────

static std::vector<float> parseLine(const std::string& line) {
    std::vector<float> vals;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        // strip quotes and whitespace
        auto i = tok.find_first_not_of(" \t\"");
        auto e = tok.find_last_not_of(" \t\"");
        if (i == std::string::npos) continue;
        try { vals.push_back(std::stof(tok.substr(i, e - i + 1))); }
        catch (...) { vals.push_back(0.0f); }
    }
    return vals;
}

// ─── Load ─────────────────────────────────────────────────────────────────────

bool DatasetAnalyzer::load(const std::string& mountPoint,
                            const std::string& infile,
                            bool groundTruthFirst,
                            bool inputFileHasHeader,
                            bool categoricalOutput,
                            int  nOut) {
    m_rows.clear();
    m_packed.clear();
    m_err.clear();

    // Construct absolute path
    std::string path = mountPoint;
    if (!infile.empty() && infile[0] != '/')
        path += '/';
    path += infile;

    std::ifstream f(path);
    if (!f) { m_err = "Cannot open: " + path; return false; }

    m_categorical = categoricalOutput;
    int labelCols = categoricalOutput ? 1 : nOut;

    bool firstDataLine = true;
    std::string line;
    bool skippedHeader = false;

    while (std::getline(f, line)) {
        // trim
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n'))
            line.pop_back();
        if (line.empty()) continue;

        if (inputFileHasHeader && !skippedHeader) {
            skippedHeader = true;
            continue;
        }

        auto vals = parseLine(line);
        if (vals.empty()) continue;

        if (firstDataLine) {
            m_nIn = (int)vals.size() - labelCols;
            if (m_nIn <= 0) { m_err = "Not enough columns in row"; return false; }
            firstDataLine = false;
        } else if ((int)vals.size() < labelCols + m_nIn) {
            continue; // skip malformed rows
        }

        Row row;
        if (groundTruthFirst) {
            row.classLabel = (categoricalOutput) ? (int)vals[0] : 0;
            row.inputs.assign(vals.begin() + labelCols, vals.begin() + labelCols + m_nIn);
        } else {
            row.inputs.assign(vals.begin(), vals.begin() + m_nIn);
            row.classLabel = (categoricalOutput) ? (int)vals[m_nIn] : 0;
        }
        m_rows.push_back(std::move(row));
    }

    if (m_rows.empty()) { m_err = "No data rows loaded from " + path; return false; }

    if (isBinary()) buildPacked();
    return true;
}

// ─── Binary detection and packing ─────────────────────────────────────────────

bool DatasetAnalyzer::isBinary() const {
    for (auto& row : m_rows)
        for (float v : row.inputs)
            if (v != 0.0f && v != 1.0f) return false;
    return true;
}

void DatasetAnalyzer::buildPacked() {
    int words = (m_nIn + 63) / 64;
    m_packed.resize(m_rows.size(), std::vector<uint64_t>(words, 0ULL));
    for (int i = 0; i < (int)m_rows.size(); i++)
        for (int j = 0; j < m_nIn; j++)
            if (m_rows[i].inputs[j] > 0.5f)
                m_packed[i][j / 64] |= (1ULL << (j % 64));
}

float DatasetAnalyzer::tanimoto(int a, int b) const {
    int both = 0, either = 0;
    for (int w = 0; w < (int)m_packed[a].size(); w++) {
        both   += __builtin_popcountll(m_packed[a][w] & m_packed[b][w]);
        either += __builtin_popcountll(m_packed[a][w] | m_packed[b][w]);
    }
    return either ? float(both) / float(either) : 1.0f;
}

// ─── Constant feature detection ───────────────────────────────────────────────

std::vector<int> DatasetAnalyzer::findConstantFeatures() const {
    std::vector<float> mn(m_nIn, std::numeric_limits<float>::max());
    std::vector<float> mx(m_nIn, -std::numeric_limits<float>::max());
    for (auto& row : m_rows)
        for (int j = 0; j < m_nIn; j++) {
            mn[j] = std::min(mn[j], row.inputs[j]);
            mx[j] = std::max(mx[j], row.inputs[j]);
        }
    std::vector<int> consts;
    for (int j = 0; j < m_nIn; j++)
        if (mx[j] - mn[j] < 1e-9f) consts.push_back(j);
    return consts;
}

// ─── Analyze ──────────────────────────────────────────────────────────────────

DatasetInfo DatasetAnalyzer::analyze(float threshold) const {
    DatasetInfo info;
    info.rows          = (int)m_rows.size();
    info.inputFeatures = m_nIn;
    info.categorical   = m_categorical;
    info.allBinary     = !m_packed.empty();

    // Class distribution
    if (m_categorical) {
        for (auto& row : m_rows) info.classDist[row.classLabel].count++;
        int maxCount = 0;
        for (auto& [cls, cs] : info.classDist) {
            cs.pct = 100.0f * cs.count / info.rows;
            if (cs.count > maxCount) { maxCount = cs.count; info.majorityPct = cs.pct; }
        }
        info.numClasses = (int)info.classDist.size();
    }

    // Constant features
    auto constFeats = findConstantFeatures();
    info.constantFeatures         = (int)constFeats.size();
    info.constantFeatureIndices   = constFeats;

    // Conflict detection (only for categorical classification)
    if (m_categorical) {
        std::unordered_set<int> conflictRowSet;

        if (info.allBinary && !m_packed.empty()) {
            // Fast path: use packed Tanimoto with popcount-bucketing
            int n = (int)m_rows.size();

            // Precompute popcounts
            std::vector<int> popc(n, 0);
            for (int i = 0; i < n; i++)
                for (auto w : m_packed[i]) popc[i] += __builtin_popcountll(w);

            // Sort by popcount
            std::vector<int> order(n);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return popc[a] < popc[b];
            });

            for (int ii = 0; ii < n; ii++) {
                int i   = order[ii];
                int pi  = popc[i];
                float maxPj = float(pi) / threshold;  // beyond this T(i,j) < threshold

                for (int jj = ii + 1; jj < n; jj++) {
                    int j  = order[jj];
                    int pj = popc[j];
                    if (float(pj) > maxPj) break;  // sorted, so no later j can qualify

                    // Tanimoto upper bound = pi/pj already implies T might qualify
                    float t = tanimoto(i, j);
                    if (t >= threshold && m_rows[i].classLabel != m_rows[j].classLabel) {
                        info.conflictPairs++;
                        conflictRowSet.insert(i);
                        conflictRowSet.insert(j);
                    }
                }
            }
        } else {
            // Float path: all-pairs, % difference threshold
            // For large datasets this can be slow; cap at 50K rows
            int n = std::min((int)m_rows.size(), 50000);
            for (int i = 0; i < n; i++) {
                for (int j = i + 1; j < n; j++) {
                    if (m_rows[i].classLabel == m_rows[j].classLabel) continue;
                    // Check if ALL features are within (1 - threshold) of each other
                    bool similar = true;
                    for (int k = 0; k < m_nIn && similar; k++) {
                        float a = m_rows[i].inputs[k], b = m_rows[j].inputs[k];
                        float range = std::max(std::abs(a), std::abs(b));
                        if (range > 1e-9f && std::abs(a - b) / range > (1.0f - threshold))
                            similar = false;
                    }
                    if (similar) {
                        info.conflictPairs++;
                        conflictRowSet.insert(i);
                        conflictRowSet.insert(j);
                    }
                }
            }
        }

        info.conflictRows = (int)conflictRowSet.size();
        // Accuracy ceiling: each conflict row contributes at most 0.5 correct answers
        float conflictAccuracy = info.conflictRows > 0
            ? 0.5f * info.conflictRows / info.rows
            : 0.0f;
        info.accuracyCeiling = 100.0f * (1.0f - conflictAccuracy);
    }

    return info;
}

// ─── PCA via power iteration ──────────────────────────────────────────────────

std::vector<std::vector<float>> DatasetAnalyzer::computePCA(
        int k, std::vector<float>& means) const {
    int n = (int)m_rows.size();
    int p = m_nIn;
    k = std::min(k, p);

    // Compute means
    means.assign(p, 0.0f);
    for (auto& row : m_rows)
        for (int j = 0; j < p; j++) means[j] += row.inputs[j];
    for (int j = 0; j < p; j++) means[j] /= n;

    // Helper: matrix-vector products using centered data
    // Xc * v (n-vector)
    auto Xv = [&](const std::vector<float>& v) {
        std::vector<float> u(n, 0.0f);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < p; j++)
                u[i] += (m_rows[i].inputs[j] - means[j]) * v[j];
        return u;
    };
    // Xc^T * u (p-vector)
    auto XTu = [&](const std::vector<float>& u) {
        std::vector<float> v(p, 0.0f);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < p; j++)
                v[j] += (m_rows[i].inputs[j] - means[j]) * u[i];
        return v;
    };

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<std::vector<float>> components(k, std::vector<float>(p));

    for (int c = 0; c < k; c++) {
        // Random initialisation
        std::vector<float> v(p);
        for (float& x : v) x = dist(rng);

        // Normalise
        auto norm = [](std::vector<float>& x) {
            float s = 0.0f;
            for (float xi : x) s += xi * xi;
            s = std::sqrt(s);
            if (s > 1e-12f) for (float& xi : x) xi /= s;
        };
        norm(v);

        // Power iterations
        for (int iter = 0; iter < 30; iter++) {
            auto u = Xv(v);
            v = XTu(u);

            // Gram-Schmidt: orthogonalise against previous components
            for (int prev = 0; prev < c; prev++) {
                float dot = 0.0f;
                for (int j = 0; j < p; j++) dot += v[j] * components[prev][j];
                for (int j = 0; j < p; j++) v[j] -= dot * components[prev][j];
            }
            norm(v);
        }
        components[c] = v;
    }
    return components;
}

// ─── Write helpers ────────────────────────────────────────────────────────────

bool DatasetAnalyzer::writeCSV(const std::string& path,
                                const std::vector<int>& rowIdx,
                                const std::vector<int>& featIdx) const {
    std::ofstream f(path);
    if (!f) return false;
    for (int ri : rowIdx) {
        const auto& row = m_rows[ri];
        f << row.classLabel;
        for (int fi : featIdx) f << ',' << row.inputs[fi];
        f << '\n';
    }
    return true;
}

bool DatasetAnalyzer::writePCACSV(const std::string& path,
                                   const std::vector<int>& rowIdx,
                                   const std::vector<int>& featIdx,
                                   const std::vector<std::vector<float>>& comp,
                                   const std::vector<float>& means) const {
    std::ofstream f(path);
    if (!f) return false;
    for (int ri : rowIdx) {
        const auto& row = m_rows[ri];
        f << row.classLabel;
        // Project: for each component, dot(x_centered, comp[c])
        for (auto& cv : comp) {
            float proj = 0.0f;
            for (int fi = 0; fi < (int)featIdx.size(); fi++) {
                int origFeat = featIdx[fi];
                proj += (row.inputs[origFeat] - means[origFeat]) * cv[origFeat];
            }
            f << ',' << proj;
        }
        f << '\n';
    }
    return true;
}

bool DatasetAnalyzer::writePCAMatrix(const std::string& path,
                                      int origDim,
                                      const std::vector<std::vector<float>>& comp,
                                      const std::vector<float>& means,
                                      const std::vector<int>& featIdx) {
    std::ofstream f(path);
    if (!f) return false;
    int k = (int)comp.size();
    // Header: origDim, keptDim, components
    f << origDim << ' ' << (int)featIdx.size() << ' ' << k << '\n';
    // Feature index map: kept feature indices in the original space
    for (int j = 0; j < (int)featIdx.size(); j++) {
        f << featIdx[j];
        if (j + 1 < (int)featIdx.size()) f << ' ';
    }
    f << '\n';
    // Means for each kept feature (indexed by kept-feature position)
    for (int j = 0; j < (int)featIdx.size(); j++) {
        f << means[featIdx[j]];
        if (j + 1 < (int)featIdx.size()) f << ' ';
    }
    f << '\n';
    // Component vectors (one per line, values correspond to kept features)
    for (auto& cv : comp) {
        for (int j = 0; j < (int)featIdx.size(); j++) {
            f << cv[featIdx[j]];
            if (j + 1 < (int)featIdx.size()) f << ' ';
        }
        f << '\n';
    }
    return true;
}

// ─── Prepare ──────────────────────────────────────────────────────────────────

PrepareResult DatasetAnalyzer::prepare(const std::string& mountPoint,
                                        const std::string& infileRel,
                                        const PrepareOptions& opts) const {
    PrepareResult res;

    if (m_rows.empty()) { res.error = "Dataset not loaded"; return res; }

    int n = (int)m_rows.size();

    // ── 1. Feature selection: remove constant features ─────────────────────
    std::vector<int> keepFeats;
    if (opts.removeConstantFeatures) {
        auto consts = findConstantFeatures();
        std::set<int> constSet(consts.begin(), consts.end());
        for (int j = 0; j < m_nIn; j++)
            if (!constSet.count(j)) keepFeats.push_back(j);
        res.removedFeats = (int)consts.size();
    } else {
        keepFeats.resize(m_nIn);
        std::iota(keepFeats.begin(), keepFeats.end(), 0);
    }

    // ── 2. Train / validation split (stratified) ───────────────────────────
    std::vector<int> trainIdx, valIdx;
    if (opts.valSplitFraction > 0.0f && opts.valSplitFraction < 1.0f) {
        // Group by class, split each class proportionally
        std::map<int, std::vector<int>> byClass;
        for (int i = 0; i < n; i++) byClass[m_rows[i].classLabel].push_back(i);

        std::mt19937 rng(opts.seed);
        for (auto& [cls, idxs] : byClass) {
            std::shuffle(idxs.begin(), idxs.end(), rng);
            int nVal = std::max(1, (int)(idxs.size() * opts.valSplitFraction));
            for (int k = 0; k < (int)idxs.size(); k++) {
                if (k < nVal) valIdx.push_back(idxs[k]);
                else          trainIdx.push_back(idxs[k]);
            }
        }
        std::shuffle(trainIdx.begin(), trainIdx.end(), rng);
        std::shuffle(valIdx.begin(),   valIdx.end(),   rng);
    } else {
        trainIdx.resize(n);
        std::iota(trainIdx.begin(), trainIdx.end(), 0);
    }

    // ── 3. Class rebalancing (on training split only) ─────────────────────
    if (opts.rebalance && m_categorical) {
        std::map<int, std::vector<int>> byClass;
        for (int i : trainIdx) byClass[m_rows[i].classLabel].push_back(i);

        int maxCount = 0;
        for (auto& [cls, idxs] : byClass)
            maxCount = std::max(maxCount, (int)idxs.size());

        std::mt19937 rng(opts.seed + 1);
        std::vector<int> balanced;
        for (auto& [cls, idxs] : byClass) {
            balanced.insert(balanced.end(), idxs.begin(), idxs.end());
            int need = maxCount - (int)idxs.size();
            for (int k = 0; k < need; k++)
                balanced.push_back(idxs[k % idxs.size()]);
            res.oversampled += need;
        }
        std::shuffle(balanced.begin(), balanced.end(), rng);
        trainIdx = balanced;
    }

    // ── 4. Build output file paths ─────────────────────────────────────────
    // Strip .csv suffix from infileRel for naming
    std::string base = infileRel;
    if (base.size() > 4 && base.substr(base.size() - 4) == ".csv")
        base = base.substr(0, base.size() - 4);

    std::string suffix;
    if (opts.rebalance)              suffix += "_bal";
    if (opts.removeConstantFeatures) suffix += "_noc";
    if (opts.pcaComponents > 0)      suffix += "_pca" + std::to_string(opts.pcaComponents);

    std::string trainRel  = base + suffix + "_train.csv";
    std::string valRel    = base + suffix + "_val.csv";
    std::string pcaRel    = base + suffix + "_pca.mat";

    std::string trainAbs  = mountPoint + trainRel;
    std::string valAbs    = mountPoint + valRel;
    std::string pcaAbs    = mountPoint + pcaRel;

    res.trainFile = trainAbs;
    res.trainRows = (int)trainIdx.size();

    // ── 5. PCA or plain write ──────────────────────────────────────────────
    if (opts.pcaComponents > 0) {
        int k = std::min(opts.pcaComponents, (int)keepFeats.size());
        std::vector<float> means;

        // Temporarily restrict m_nIn view — pass keepFeats to computePCA
        // computePCA uses m_rows directly; we need to be careful here.
        // For simplicity: computePCA operates on all m_nIn features, then
        // the components are indexed by featIdx.
        auto comp = computePCA(k, means);

        if (!writePCACSV(trainAbs, trainIdx, keepFeats, comp, means)) {
            res.error = "Failed to write PCA train file: " + trainAbs;
            return res;
        }
        if (!valIdx.empty()) {
            if (!writePCACSV(valAbs, valIdx, keepFeats, comp, means)) {
                res.error = "Failed to write PCA val file: " + valAbs;
                return res;
            }
            res.valFile = valAbs;
            res.valRows = (int)valIdx.size();
        }
        if (!writePCAMatrix(pcaAbs, m_nIn, comp, means, keepFeats)) {
            res.error = "Failed to write PCA matrix: " + pcaAbs;
            return res;
        }
        res.pcaFile = pcaAbs;
        res.pcaDim  = k;
    } else {
        if (!writeCSV(trainAbs, trainIdx, keepFeats)) {
            res.error = "Failed to write train file: " + trainAbs;
            return res;
        }
        if (!valIdx.empty()) {
            if (!writeCSV(valAbs, valIdx, keepFeats)) {
                res.error = "Failed to write val file: " + valAbs;
                return res;
            }
            res.valFile = valAbs;
            res.valRows = (int)valIdx.size();
        }
    }

    return res;
}

// ─── Confusion matrix from output files ──────────────────────────────────────

ConfusionMatrix DatasetAnalyzer::computeConfusion(const std::string& gtFile,
                                                   const std::string& predFile,
                                                   bool gtHasHeader) {
    ConfusionMatrix cm;
    std::ifstream gt(gtFile), pred(predFile);
    if (!gt || !pred) return cm;

    std::string gtLine, predLine;
    bool skippedHeader = false;
    while (std::getline(gt, gtLine) && std::getline(pred, predLine)) {
        while (!gtLine.empty()   && (gtLine.back()   == '\r' || gtLine.back()   == '\n')) gtLine.pop_back();
        while (!predLine.empty() && (predLine.back() == '\r' || predLine.back() == '\n')) predLine.pop_back();
        if (gtLine.empty() || predLine.empty()) continue;
        if (gtHasHeader && !skippedHeader) { skippedHeader = true; continue; }

        // Ground truth: first column
        auto gtVals = parseLine(gtLine);
        if (gtVals.empty()) continue;
        int actual = (int)gtVals[0];

        // Prediction: first column
        auto pVals = parseLine(predLine);
        if (pVals.empty()) continue;
        int predicted = (int)pVals[0];

        // Binary: positive = 1, negative = 0
        if      (actual == 1 && predicted == 1) cm.tp++;
        else if (actual == 0 && predicted == 1) cm.fp++;
        else if (actual == 0 && predicted == 0) cm.tn++;
        else if (actual == 1 && predicted == 0) cm.fn++;
    }
    return cm;
}

// ─── Regression metrics from output files ────────────────────────────────────

DatasetAnalyzer::RegressionMetrics
DatasetAnalyzer::computeRegressionMetrics(const std::string& gtFile,
                                           const std::string& predFile,
                                           bool gtHasHeader) {
    RegressionMetrics rm;
    std::ifstream gt(gtFile), pred(predFile);
    if (!gt || !pred) return rm;

    std::vector<float> actuals, preds;
    std::string gtLine, predLine;
    bool skippedHeader = false;
    while (std::getline(gt, gtLine) && std::getline(pred, predLine)) {
        while (!gtLine.empty()   && (gtLine.back()   == '\r' || gtLine.back()   == '\n')) gtLine.pop_back();
        while (!predLine.empty() && (predLine.back() == '\r' || predLine.back() == '\n')) predLine.pop_back();
        if (gtLine.empty() || predLine.empty()) continue;
        if (gtHasHeader && !skippedHeader) { skippedHeader = true; continue; }

        auto gtVals = parseLine(gtLine);
        auto pVals  = parseLine(predLine);
        if (gtVals.empty() || pVals.empty()) continue;

        actuals.push_back(gtVals[0]);
        preds.push_back(pVals[0]);
    }

    int n = (int)actuals.size();
    if (n < 2) return rm;
    rm.n = n;

    // R²
    float mean_a = 0.0f;
    for (float v : actuals) mean_a += v;
    mean_a /= (float)n;

    float ss_res = 0.0f, ss_tot = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = actuals[i] - preds[i];
        ss_res += d * d;
        float dt = actuals[i] - mean_a;
        ss_tot += dt * dt;
    }
    rm.r2 = (ss_tot > 0.0f) ? 1.0f - ss_res / ss_tot : 0.0f;

    // Spearman: rank both vectors, then compute Pearson r of ranks
    auto rankVec = [&](const std::vector<float>& v) {
        std::vector<int> idx(n);
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b){ return v[a] < v[b]; });
        std::vector<float> ranks(n);
        for (int i = 0; i < n; ) {
            int j = i;
            while (j < n && v[idx[j]] == v[idx[i]]) j++;
            float avgRank = (float)(i + j - 1) / 2.0f + 1.0f;
            for (int k = i; k < j; k++) ranks[idx[k]] = avgRank;
            i = j;
        }
        return ranks;
    };

    auto ra = rankVec(actuals);
    auto rp = rankVec(preds);

    float mean_ra = (float)(n + 1) / 2.0f;
    float mean_rp = mean_ra;
    float num = 0.0f, den_a = 0.0f, den_p = 0.0f;
    for (int i = 0; i < n; i++) {
        float da = ra[i] - mean_ra;
        float dp = rp[i] - mean_rp;
        num   += da * dp;
        den_a += da * da;
        den_p += dp * dp;
    }
    rm.spearman = (den_a > 0.0f && den_p > 0.0f)
                    ? num / std::sqrt(den_a * den_p)
                    : 0.0f;

    return rm;
}

// ─── Apply PCA transform to an inference CSV ─────────────────────────────────

bool DatasetAnalyzer::applyPCA(const std::string& pcaFile,
                                const std::string& inCsvPath,
                                const std::string& outCsvPath,
                                bool hasHeader,
                                bool groundTruthFirst,
                                int  labelCols) {
    // Parse .pca file
    std::ifstream pf(pcaFile);
    if (!pf) return false;

    int origDim, keptDim, k;
    pf >> origDim >> keptDim >> k;

    std::vector<int> featIdx(keptDim);
    for (int j = 0; j < keptDim; j++) pf >> featIdx[j];

    std::vector<float> means(keptDim);
    for (int j = 0; j < keptDim; j++) pf >> means[j];

    std::vector<std::vector<float>> comp(k, std::vector<float>(keptDim));
    for (int c = 0; c < k; c++)
        for (int j = 0; j < keptDim; j++) pf >> comp[c][j];

    std::ifstream in(inCsvPath);
    std::ofstream out(outCsvPath);
    if (!in || !out) return false;

    std::string line;
    bool skippedHeader = false;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n'))
            line.pop_back();
        if (line.empty()) continue;
        if (hasHeader && !skippedHeader) { skippedHeader = true; continue; }

        auto vals = parseLine(line);
        if ((int)vals.size() < labelCols + origDim) continue;

        // Extract inputs
        int inputOff = groundTruthFirst ? labelCols : 0;
        int labelOff = groundTruthFirst ? 0 : origDim;

        // Write labels
        for (int j = 0; j < labelCols; j++) {
            if (j > 0) out << ',';
            out << vals[labelOff + j];
        }

        // Project inputs using kept features
        for (int c = 0; c < k; c++) {
            float proj = 0.0f;
            for (int fi = 0; fi < keptDim; fi++)
                proj += (vals[inputOff + featIdx[fi]] - means[fi]) * comp[c][fi];
            out << ',' << proj;
        }
        out << '\n';
    }
    return true;
}
