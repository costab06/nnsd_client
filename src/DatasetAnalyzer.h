#pragma once
#include <map>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

// ─── Analysis results ─────────────────────────────────────────────────────────

struct ClassStat {
    int   count = 0;
    float pct   = 0.0f;
};

struct DatasetInfo {
    int  rows          = 0;
    int  inputFeatures = 0;
    bool categorical   = false;

    std::map<int, ClassStat> classDist;   // class → {count, pct}
    int   numClasses     = 0;
    float majorityPct    = 0.0f;

    int   conflictPairs   = 0;   // pairs with similar input, different output
    int   conflictRows    = 0;   // unique rows involved in at least one conflict
    float accuracyCeiling = 100.0f;  // estimated theoretical max accuracy

    int              constantFeatures = 0;
    std::vector<int> constantFeatureIndices;

    bool allBinary = false;  // all input values are 0 or 1

    nlohmann::json toJSON() const;
};

// ─── Preprocessing options ────────────────────────────────────────────────────

struct PrepareOptions {
    bool  rebalance              = false;  // oversample minority class
    bool  removeConstantFeatures = false;  // drop zero-variance columns
    int   pcaComponents          = 0;      // 0 = no PCA
    float valSplitFraction       = 0.0f;  // 0 = no validation split
    float conflictThreshold      = 0.85f; // Tanimoto (binary) or 1-pctDiff (float)
    int   seed                   = 42;
};

struct PrepareResult {
    std::string trainFile;   // absolute path to processed training CSV
    std::string valFile;     // empty if no split
    std::string pcaFile;     // empty if no PCA (stores projection matrix)
    int         trainRows   = 0;
    int         valRows     = 0;
    int         removedFeats = 0;
    int         oversampled  = 0;
    int         pcaDim       = 0;
    std::string error;

    bool ok() const { return error.empty(); }
    nlohmann::json toJSON() const;
};

// ─── Confusion matrix ─────────────────────────────────────────────────────────

struct ConfusionMatrix {
    int tp = 0, fp = 0, tn = 0, fn = 0;

    int   total()       const { return tp + fp + tn + fn; }
    float accuracy()    const { return total() ? float(tp + tn) / total() : 0.f; }
    float precision()   const { return (tp + fp) ? float(tp) / (tp + fp) : 0.f; }
    float recall()      const { return (tp + fn) ? float(tp) / (tp + fn) : 0.f; }
    float specificity() const { return (tn + fp) ? float(tn) / (tn + fp) : 0.f; }
    float f1() const {
        float p = precision(), r = recall();
        return (p + r) > 0.f ? 2.f * p * r / (p + r) : 0.f;
    }
    nlohmann::json toJSON() const;
};

// ─── Main class ───────────────────────────────────────────────────────────────

class DatasetAnalyzer {
public:
    // mountPoint: root dir on disk (e.g. "/opt/neural/data").
    // infile: nnsd-relative path (e.g. "/tox21/train.csv").
    bool load(const std::string& mountPoint,
              const std::string& infile,
              bool groundTruthFirst,
              bool inputFileHasHeader,
              bool categoricalOutput,
              int  nOut);

    DatasetInfo analyze(float conflictThreshold = 0.85f) const;

    PrepareResult prepare(const std::string& mountPoint,
                          const std::string& infileRel,
                          const PrepareOptions& opts) const;

    // Compute binary confusion matrix from ground-truth CSV and predictions CSV.
    // gtFile:   label-first (groundTruthFirst) CSV, absolute path.
    // predFile: first column = predicted class label, absolute path.
    static ConfusionMatrix computeConfusion(const std::string& gtFile,
                                            const std::string& predFile,
                                            bool gtHasHeader);

    struct RegressionMetrics {
        float r2      = 0.0f;  // coefficient of determination
        float spearman = 0.0f; // Spearman rank correlation
        int   n        = 0;    // number of rows compared
    };

    // Compute R² and Spearman correlation between ground truth and predictions.
    // gtFile:   label-first CSV, first column is continuous ground-truth value.
    // predFile: first column is predicted value.
    static RegressionMetrics computeRegressionMetrics(const std::string& gtFile,
                                                       const std::string& predFile,
                                                       bool gtHasHeader);

    // Load a .pca projection file and transform inCsvPath, writing to outCsvPath.
    static bool applyPCA(const std::string& pcaFile,
                         const std::string& inCsvPath,
                         const std::string& outCsvPath,
                         bool hasHeader,
                         bool groundTruthFirst,
                         int  labelCols);

    int numFeatures() const { return m_nIn; }
    int numRows()     const { return (int)m_rows.size(); }
    const std::string& error() const { return m_err; }

private:
    struct Row {
        std::vector<float> inputs;
        int                classLabel = 0;
    };

    std::vector<Row>                   m_rows;
    std::vector<std::vector<uint64_t>> m_packed;  // bit-packed for fast Tanimoto
    int                                m_nIn  = 0;
    bool                               m_categorical = false;
    std::string                        m_err;

    void  buildPacked();
    bool  isBinary() const;
    float tanimoto(int a, int b) const;

    std::vector<int> findConstantFeatures() const;

    // Power-iteration PCA. Returns (k × m_nIn) component matrix; fills means.
    std::vector<std::vector<float>> computePCA(int k, std::vector<float>& means) const;

    // Write a subset of rows (by index) keeping only selected features to CSV.
    bool writeCSV(const std::string& path,
                  const std::vector<int>& rowIdx,
                  const std::vector<int>& featIdx) const;

    // Write PCA-projected rows.
    bool writePCACSV(const std::string& path,
                     const std::vector<int>& rowIdx,
                     const std::vector<int>& featIdx,
                     const std::vector<std::vector<float>>& comp,
                     const std::vector<float>& means) const;

    // Write projection matrix to a .pca file.
    static bool writePCAMatrix(const std::string& path,
                                int origDim,
                                const std::vector<std::vector<float>>& comp,
                                const std::vector<float>& means,
                                const std::vector<int>& featIdx);
};
