#include "BusinessProblem.h"
#include <gtest/gtest.h>
#include <limits>

using namespace modeling;
namespace {
BusinessProblem regression() {
    BusinessProblem problem;
    problem.datasets = {"train.csv", "validation.csv", "test.csv"};
    problem.schema.inputNames = {"temperature", "pressure"};
    problem.schema.targetNames = {"yield", "cost"};
    problem.success = {90.0, {0.5, 2.0}};
    problem.budget = {8, 2, 600, 1200};
    return problem;
}
BusinessProblem classification(TaskType task) {
    auto problem = regression();
    problem.task = task;
    problem.schema.targetNames = {"label"};
    problem.schema.classNames = {"normal", "failure"};
    if (task == TaskType::MulticlassClassification) problem.schema.classNames.push_back("warning");
    problem.success.absoluteOutputTolerances.clear();
    return problem;
}
bool rejects(const BusinessProblem& problem, const std::string& field) {
    for (const auto& issue : validateBusinessProblem(problem))
        if (issue.field == field) return true;
    return false;
}
}
TEST(BusinessProblem, ValidTasksAndOutputWidths) {
    auto problem = regression();
    EXPECT_TRUE(validateBusinessProblem(problem).empty());
    EXPECT_EQ(networkOutputWidth(problem), 2u);
    problem.schema.targetNames.resize(1);
    problem.success.absoluteOutputTolerances.resize(1);
    EXPECT_TRUE(validateBusinessProblem(problem).empty());
    EXPECT_EQ(networkOutputWidth(problem), 1u);
    for (auto task : {TaskType::BinaryClassification, TaskType::MulticlassClassification}) {
        problem = classification(task);
        EXPECT_TRUE(validateBusinessProblem(problem).empty());
        EXPECT_EQ(networkOutputWidth(problem), task == TaskType::BinaryClassification ? 1u : 3u);
    }
}
TEST(BusinessProblem, RejectsMissingOrReusedPopulations) {
    auto problem = regression();
    problem.datasets.testing = " ";
    EXPECT_TRUE(rejects(problem, "datasets.testing"));
    problem.datasets.testing = problem.datasets.training;
    EXPECT_TRUE(rejects(problem, "datasets"));
}
TEST(BusinessProblem, RejectsInvalidSchema) {
    auto problem = regression();
    problem.schema.inputNames.push_back("yield");
    EXPECT_TRUE(rejects(problem, "schema"));
    problem.schema.inputNames.clear();
    EXPECT_TRUE(rejects(problem, "schema.inputNames"));
    problem.schema.targetPosition = static_cast<TargetPosition>(99);
    EXPECT_TRUE(rejects(problem, "schema.targetPosition"));
}
TEST(BusinessProblem, RejectsInvalidTaskSemantics) {
    auto problem = classification(TaskType::BinaryClassification);
    problem.schema.classNames.push_back("normal");
    problem.schema.targetNames.push_back("other");
    problem.success.absoluteOutputTolerances = {1.0};
    EXPECT_TRUE(rejects(problem, "schema.classNames"));
    EXPECT_TRUE(rejects(problem, "schema.targetNames"));
    EXPECT_TRUE(rejects(problem, "success.absoluteOutputTolerances"));
    problem.task = static_cast<TaskType>(99);
    EXPECT_TRUE(rejects(problem, "task"));
}
TEST(BusinessProblem, RejectsInvalidSuccessCriteria) {
    auto problem = regression();
    problem.success.minimumCorrectPercentage = std::numeric_limits<double>::quiet_NaN();
    problem.success.absoluteOutputTolerances = {-1.0};
    EXPECT_TRUE(rejects(problem, "success.minimumCorrectPercentage"));
    EXPECT_TRUE(rejects(problem, "success.absoluteOutputTolerances"));
    problem.success.absoluteOutputTolerances = {1.0, std::numeric_limits<double>::infinity()};
    EXPECT_TRUE(rejects(problem, "success.absoluteOutputTolerances"));
}
TEST(BusinessProblem, RejectsUnboundedOrInconsistentBudget) {
    auto problem = regression();
    problem.budget = {0, 2, std::numeric_limits<double>::infinity(), 0};
    EXPECT_TRUE(rejects(problem, "budget.maximumCandidates"));
    EXPECT_TRUE(rejects(problem, "budget.maximumConcurrentCandidates"));
    EXPECT_TRUE(rejects(problem, "budget.maximumElapsedSeconds"));
    EXPECT_TRUE(rejects(problem, "budget.maximumServerSeconds"));
}
