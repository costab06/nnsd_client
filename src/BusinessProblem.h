#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace modeling {

enum class TaskType { BinaryClassification, MulticlassClassification, Regression };
enum class TargetPosition { First, Last };

// Dataset identifiers are opaque to the contract. Storage resolves them later.
struct DatasetPopulations {
    std::string training;
    std::string validation;
    std::string testing;
};

struct ProblemSchema {
    std::vector<std::string> inputNames;
    // Regression: one name per output. Classification: one label column.
    std::vector<std::string> targetNames;
    // Classification labels in network output order; CSV encodes their indices.
    std::vector<std::string> classNames;
    bool hasHeader = false;
    TargetPosition targetPosition = TargetPosition::First;
};

struct SuccessCriteria {
    double minimumCorrectPercentage = 0.0;
    // Absolute tolerances in original target units, one per regression output.
    // A regression fact is correct only when every output meets its tolerance.
    std::vector<double> absoluteOutputTolerances;
};

struct SearchBudget {
    int maximumCandidates = 0;
    int maximumConcurrentCandidates = 0;
    double maximumElapsedSeconds = 0.0;
    double maximumServerSeconds = 0.0;
};

struct BusinessProblem {
    TaskType task = TaskType::Regression;
    DatasetPopulations datasets;
    ProblemSchema schema;
    SuccessCriteria success;
    SearchBudget budget;
};

struct ValidationIssue {
    std::string field;
    std::string message;
};

// Validates the submission metadata, not the contents of the datasets.
std::vector<ValidationIssue> validateBusinessProblem(const BusinessProblem& problem);
// Call only after successful validation.
std::size_t networkOutputWidth(const BusinessProblem& problem);

} // namespace modeling
