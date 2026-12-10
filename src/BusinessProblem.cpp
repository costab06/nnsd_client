#include "BusinessProblem.h"

#include <cmath>
#include <set>

namespace modeling {
namespace {
bool blank(const std::string& value) {
    return value.find_first_not_of(" \t\r\n") == std::string::npos;
}
}

std::size_t networkOutputWidth(const BusinessProblem& problem) {
    switch (problem.task) {
        case TaskType::BinaryClassification: return 1;
        case TaskType::MulticlassClassification: return problem.schema.classNames.size();
        case TaskType::Regression: return problem.schema.targetNames.size();
    }
    return 0;
}

std::vector<ValidationIssue> validateBusinessProblem(const BusinessProblem& problem) {
    std::vector<ValidationIssue> issues;
    auto reject = [&](const std::string& field, const std::string& message) {
        issues.push_back({field, message});
    };
    const auto& datasets = problem.datasets;
    if (blank(datasets.training)) reject("datasets.training", "Training dataset is required");
    if (blank(datasets.validation)) reject("datasets.validation", "Validation dataset is required");
    if (blank(datasets.testing)) reject("datasets.testing", "Testing dataset is required");
    if (datasets.training == datasets.validation || datasets.training == datasets.testing ||
        datasets.validation == datasets.testing)
        reject("datasets", "Population identifiers must be distinct");

    const auto& schema = problem.schema;
    if (schema.inputNames.empty()) reject("schema.inputNames", "At least one input is required");
    if (schema.targetNames.empty()) reject("schema.targetNames", "At least one target is required");
    std::set<std::string> columnNames;
    for (const auto* names : {&schema.inputNames, &schema.targetNames}) {
        for (const auto& name : *names) {
            if (blank(name) || !columnNames.insert(name).second)
                reject("schema", "Column names must be nonblank and unique");
        }
    }
    if (schema.targetPosition != TargetPosition::First && schema.targetPosition != TargetPosition::Last)
        reject("schema.targetPosition", "Unsupported target position");
    const auto& success = problem.success;
    if (!std::isfinite(success.minimumCorrectPercentage) || success.minimumCorrectPercentage < 0.0 ||
        success.minimumCorrectPercentage > 100.0)
        reject("success.minimumCorrectPercentage", "Expected a finite percentage in [0, 100]");

    switch (problem.task) {
        case TaskType::Regression:
            if (!schema.classNames.empty()) reject("schema.classNames", "Regression has no class labels");
            if (success.absoluteOutputTolerances.size() != schema.targetNames.size())
                reject("success.absoluteOutputTolerances", "One tolerance per regression output is required");
            for (double tolerance : success.absoluteOutputTolerances)
                if (!std::isfinite(tolerance) || tolerance < 0.0)
                    reject("success.absoluteOutputTolerances", "Tolerances must be finite and nonnegative");
            break;
        case TaskType::BinaryClassification:
        case TaskType::MulticlassClassification: {
            if (schema.targetNames.size() != 1) reject("schema.targetNames", "Classification requires one label column");
            const bool binary = problem.task == TaskType::BinaryClassification;
            if (binary ? schema.classNames.size() != 2 : schema.classNames.size() < 3)
                reject("schema.classNames", "Class count does not match task type");
            std::set<std::string> classes;
            for (const auto& name : schema.classNames)
                if (blank(name) || !classes.insert(name).second)
                    reject("schema.classNames", "Class names must be nonblank and unique");
            if (!success.absoluteOutputTolerances.empty())
                reject("success.absoluteOutputTolerances", "Regression tolerances do not apply to classification");
            break;
        }
        default: reject("task", "Unsupported task type");
    }
    const auto& budget = problem.budget;
    if (budget.maximumCandidates <= 0) reject("budget.maximumCandidates", "Must be positive");
    if (budget.maximumConcurrentCandidates <= 0 || budget.maximumConcurrentCandidates > budget.maximumCandidates)
        reject("budget.maximumConcurrentCandidates", "Must be positive and no greater than candidate limit");
    if (!std::isfinite(budget.maximumElapsedSeconds) || budget.maximumElapsedSeconds <= 0.0)
        reject("budget.maximumElapsedSeconds", "Must be finite and positive");
    if (!std::isfinite(budget.maximumServerSeconds) || budget.maximumServerSeconds <= 0.0)
        reject("budget.maximumServerSeconds", "Must be finite and positive");
    return issues;
}
} // namespace modeling
