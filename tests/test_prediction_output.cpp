#include <gtest/gtest.h>
#include "PredictionOutput.h"
#include <sstream>

TEST(PredictionOutput, BinaryLabels) {
    std::istringstream input("Input0,PredictedClass\n1,0\n2,1\n");
    EXPECT_EQ(readPredictionOutput(input, 1, 1, true, 2),
              (std::vector<std::vector<double>>{{0}, {1}}));
}
TEST(PredictionOutput, MulticlassLabel) {
    std::istringstream input("Input0,PredictedClass\n1,2\n");
    EXPECT_EQ(readPredictionOutput(input, 1, 3, true, 1).front().front(), 2);
}
TEST(PredictionOutput, Regression) {
    std::istringstream scalar("Input0,Output0\n1,0.123456\n");
    EXPECT_DOUBLE_EQ(readPredictionOutput(scalar, 1, 1, false, 1)[0][0], 0.123456);
    std::istringstream multi("Input0,Output0,Output1\n1,-2.5,19.7\n");
    EXPECT_EQ(readPredictionOutput(multi, 1, 2, false, 1),
              (std::vector<std::vector<double>>{{-2.5, 19.7}}));
}
TEST(PredictionOutput, RejectMalformedRows) {
    for (const char* row : {"1", "1,2,3", "1,", "1,NaN", "1,2junk", "", "1,inf"}) {
        std::istringstream input(std::string("Input0,Output0\n") + row + "\n");
        EXPECT_THROW(readPredictionOutput(input, 1, 1, false, 1), std::exception);
    }
}
TEST(PredictionOutput, RejectInvalidClass) {
    for (const char* row : {"1,-1", "1,2", "1,0.5"}) {
        std::istringstream input(std::string("Input0,PredictedClass\n") + row + "\n");
        EXPECT_THROW(readPredictionOutput(input, 1, 1, true, 1), std::exception);
    }
}
TEST(PredictionOutput, RejectHeaderAndRowCountMismatch) {
    std::istringstream wrong("Input0,Output0\n1,0\n");
    EXPECT_THROW(readPredictionOutput(wrong, 1, 1, true, 1), std::exception);
    std::istringstream shortFile("Input0,Output0\n1,0\n");
    EXPECT_THROW(readPredictionOutput(shortFile, 1, 1, false, 2), std::exception);
    std::istringstream longFile("Input0,Output0\n1,0\n2,0\n");
    EXPECT_THROW(readPredictionOutput(longFile, 1, 1, false, 1), std::exception);
}
