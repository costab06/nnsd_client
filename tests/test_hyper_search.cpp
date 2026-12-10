#include "HyperSearch.h"
#include <gtest/gtest.h>
#include <fstream>
#include <cstdio>
#include <unistd.h>

TEST(HyperSearch, RegressionDimensions) {
    char path[] = "/tmp/nnsd-search-XXXXXX";
    int fd = mkstemp(path);
    ASSERT_GE(fd, 0);
    close(fd);
    { std::ofstream file(path); file << "1,2,3,4,5\n6,7,8,9,10\n"; }
    auto stats = HyperSearch::analyzeFile(path, false, false, false, 2);
    auto classification = HyperSearch::analyzeFile(path, false, true, true, 3);
    std::remove(path);
    EXPECT_EQ(stats.N, 2);
    EXPECT_EQ(stats.F, 3);
    EXPECT_EQ(stats.nOut, 2);
    EXPECT_EQ(classification.F, 4);
    EXPECT_EQ(classification.nOut, 3);
    for (int rows : {2, 500, 5000, 20000}) {
        stats.N = rows;
        auto trials = HyperSearch::buildTrials(stats, nlohmann::json::object());
        ASSERT_FALSE(trials.empty());
        for (const auto& trial : trials) {
            EXPECT_EQ(trial.neurons.front(), 3);
            EXPECT_EQ(trial.neurons.back(), 2);
            EXPECT_FLOAT_EQ(trial.trainingSuccessPercentage, 100.0f);
        }
    }
}

TEST(HyperSearch, RejectInvalidArchitectureAndTrialCount) {
    DatasetStats stats;
    stats.N = 10;
    stats.F = 3;
    stats.nOut = 2;
    stats.categorical = false;
    EXPECT_TRUE(HyperSearch::buildTrials(stats, {{"neurons", {4, 2}}}).empty());
    EXPECT_TRUE(HyperSearch::buildTrials(stats, {{"neurons", {3, 1}}}).empty());
    EXPECT_TRUE(HyperSearch::buildTrials(stats, {{"neurons", {3, 0, 2}}}).empty());
    EXPECT_TRUE(HyperSearch::buildTrials(stats, nlohmann::json::object(), 0).empty());
    auto trials = HyperSearch::buildTrials(stats, {{"neurons", {3, 5, 2}}});
    ASSERT_FALSE(trials.empty());
    EXPECT_EQ(trials.front().neurons, (std::vector<int>{3, 5, 2}));
}
