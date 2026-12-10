#pragma once

#include <cmath>
#include <istream>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>

// RUN writes a header followed by original input columns and either a class
// label or original-domain regression outputs (outputLabelFirst=false).
inline std::vector<std::vector<double>> readPredictionOutput(
    std::istream& input, int inputCount, int outputCount, bool categorical,
    std::size_t expectedRows) {
    if (inputCount <= 0 || outputCount <= 0)
        throw std::runtime_error("invalid prediction dimensions");
    std::string expectedHeader;
    for (int i = 0; i < inputCount; ++i)
        expectedHeader += "Input" + std::to_string(i) + ",";
    if (categorical) expectedHeader += "PredictedClass";
    else for (int i = 0; i < outputCount; ++i) {
        if (i) expectedHeader += ',';
        expectedHeader += "Output" + std::to_string(i);
    }
    std::string line;
    if (!std::getline(input, line) || line != expectedHeader)
        throw std::runtime_error("invalid prediction output header");
    const auto columns = static_cast<std::size_t>(inputCount) +
                         (categorical ? 1 : outputCount);
    std::vector<std::vector<double>> predictions;
    while (std::getline(input, line)) {
        std::vector<double> values;
        std::size_t start = 0;
        do {
            auto end = line.find(',', start);
            auto token = line.substr(start, end - start);
            std::size_t consumed = 0;
            double value = std::stod(token, &consumed);
            if (consumed != token.size() || !std::isfinite(value))
                throw std::runtime_error("invalid prediction output number");
            values.push_back(value);
            if (end == std::string::npos) break;
            start = end + 1;
        } while (true);
        if (values.size() != columns || predictions.size() >= expectedRows)
            throw std::runtime_error("invalid prediction output dimensions");
        values.erase(values.begin(), values.begin() + inputCount);
        if (categorical) {
            double label = values.front();
            int classCount = outputCount == 1 ? 2 : outputCount;
            if (label < 0 || label >= classCount || std::floor(label) != label)
                throw std::runtime_error("invalid predicted class");
        }
        predictions.push_back(std::move(values));
    }
    if (input.bad() || predictions.size() != expectedRows)
        throw std::runtime_error("incomplete prediction output");
    return predictions;
}
