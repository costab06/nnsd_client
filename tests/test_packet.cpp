#include <gtest/gtest.h>
#include "Packet.h"

// ---------------------------------------------------------------------------
// Packet constants
// ---------------------------------------------------------------------------

TEST(PacketConstants, PacketTypeValues) {
    EXPECT_EQ(COEF_PACKET,          100);
    EXPECT_EQ(RUN_PACKET,           101);
    EXPECT_EQ(TRAIN_PACKET,         102);
    EXPECT_EQ(CONTINUE_TRAINING_PACKET,       103);
    EXPECT_EQ(TEST_PACKET,          104);
    EXPECT_EQ(STATS_PACKET,         105);
    EXPECT_EQ(CANCEL_PACKET,        106);
    EXPECT_EQ(ERROR_PACKET,         107);
    EXPECT_EQ(NETFINISHED_PACKET,   108);
    EXPECT_EQ(NUDGE_PACKET,         109);
    EXPECT_EQ(SHUTDOWN_PACKET,      110);
    EXPECT_EQ(REMOVENETWORK_PACKET, 111);
}

TEST(PacketConstants, CompletionCodeValues) {
    EXPECT_EQ(FAILURE, -1);
    EXPECT_EQ(SUCCESS, 0);
    EXPECT_EQ(FOPENERROR, 1);
    EXPECT_EQ(FREADERROR, 2);
    EXPECT_EQ(FCLOSEERROR, 3);
    EXPECT_EQ(FILENOTEXISTERROR, 4);
    EXPECT_EQ(MALLOCERROR, 5);
    EXPECT_EQ(FWRITEERROR, 6);
    EXPECT_EQ(PACKETTYPEERROR, 7);
    EXPECT_EQ(PACKETVALIDATIONERROR, 8);
    EXPECT_EQ(NETWORKERROR, 9);
    EXPECT_EQ(CREATEMTXERROR, 10);
    EXPECT_EQ(DESTROYMTXERROR, 11);
    EXPECT_EQ(FACTERROR, 12);
    EXPECT_EQ(NETWORKCANCELEDERROR, 13);
    EXPECT_EQ(MATHERROR, 14);
    EXPECT_EQ(NETNOTFOUNDERROR, 15);
    EXPECT_EQ(NETALREADYPROCESSINGERROR, 16);
    EXPECT_EQ(BEGINTHREADERROR, 17);
    EXPECT_EQ(MALFORMEDINPUTFILEERROR, 18);
    EXPECT_EQ(CPUEXECUTIONERROR, 20);
    EXPECT_EQ(CUDAEXECUTIONERROR, 21);
    EXPECT_EQ(RPCFUNCERROR, 19);
}

TEST(PacketConstants, LengthAndPortValues) {
    EXPECT_EQ(MAX_PACKET_LENGTH, 16777216u);
    EXPECT_EQ(NNSD_PORT,    2122);
    EXPECT_EQ(NNCD_PORT,    2123);
    EXPECT_EQ(MAX_LAYERS,      8);
}

// ---------------------------------------------------------------------------
// Default construction
// ---------------------------------------------------------------------------

TEST(PacketDefaults, ZeroInitialized) {
    Packet p;
    EXPECT_EQ(p.netID,      0);
    EXPECT_EQ(p.packetType, 0);
    EXPECT_EQ(p.ccode,      0);
    EXPECT_EQ(p.layers,     0);
    EXPECT_EQ(p.neurons.size(), static_cast<size_t>(MAX_LAYERS));
    for (int n : p.neurons) EXPECT_EQ(n, 0);
    EXPECT_FLOAT_EQ(p.learningRate,             0.0f);
    EXPECT_FLOAT_EQ(p.momentum,                 0.0f);
    EXPECT_TRUE(p.outputTolerances.empty());
    EXPECT_FLOAT_EQ(p.trainingSuccessPercentage,0.0f);
    EXPECT_FLOAT_EQ(p.nudgeAmount,              0.0f);
    EXPECT_FLOAT_EQ(p.loadAvg,                  0.0f);
    EXPECT_EQ(p.memFree,  0);
    EXPECT_EQ(p.swapFree, 0);
    EXPECT_EQ(p.inputFileHasHeader, 0);
    EXPECT_EQ(p.numInputRows,       0);
    EXPECT_FLOAT_EQ(p.meanSumSquaredError,  0.0f);
    EXPECT_FLOAT_EQ(p.percentFactsCorrect, 0.0f);
    EXPECT_EQ(p.numberOfPasses, 0);
    EXPECT_TRUE(p.status.empty());
    EXPECT_TRUE(p.src.empty());
    EXPECT_TRUE(p.dest.empty());
    EXPECT_TRUE(p.mtxfile.empty());
    EXPECT_TRUE(p.infile.empty());
    EXPECT_TRUE(p.outfile.empty());
    EXPECT_TRUE(p.stsfile.empty());
    EXPECT_TRUE(p.failedfactsfile.empty());
}

// ---------------------------------------------------------------------------
// JSON round-trip
// ---------------------------------------------------------------------------

TEST(PacketJSON, RoundTripAllFields) {
    Packet orig;
    orig.netID                      = 42;
    orig.packetType                 = TRAIN_PACKET;
    orig.ccode                      = SUCCESS;
    orig.status                     = "ok";
    orig.src                        = "192.168.1.10";
    orig.dest                       = "192.168.1.1";
    orig.neurons                    = {4, 8, 4, 1, 0, 0, 0, 0};
    orig.layers                     = 4;
    orig.learningRate               = 0.1f;
    orig.momentum                   = 0.9f;
    orig.outputTolerances = {0.0, 0.125, 2.5};
    orig.trainingSuccessPercentage  = 95.0f;
    orig.nudgeAmount                = 0.01f;
    orig.mtxfile                    = "/opt/neural/data/net1.mtx";
    orig.infile                     = "/opt/neural/data/train.csv";
    orig.outfile                    = "/opt/neural/data/out.csv";
    orig.stsfile                    = "/opt/neural/data/sts.csv";
    orig.failedfactsfile            = "/opt/neural/data/failed.csv";
    orig.inputFileHasHeader         = 1;
    orig.loadAvg                    = 1.23f;
    orig.memFree                    = 512000L;
    orig.swapFree                   = 204800L;
    orig.numInputRows               = 1000;
    orig.meanSumSquaredError        = 0.003f;
    orig.percentFactsCorrect        = 97.5f;
    orig.numberOfPasses             = 250;

    Packet copy = Packet::fromJSON(orig.toJSON());

    EXPECT_EQ(copy.netID,      orig.netID);
    EXPECT_EQ(copy.packetType, orig.packetType);
    EXPECT_EQ(copy.ccode,      orig.ccode);
    EXPECT_EQ(copy.status,     orig.status);
    EXPECT_EQ(copy.src,        orig.src);
    EXPECT_EQ(copy.dest,       orig.dest);
    EXPECT_EQ(copy.neurons,    orig.neurons);
    EXPECT_EQ(copy.layers,     orig.layers);
    EXPECT_NEAR(copy.learningRate,              orig.learningRate,              1e-5f);
    EXPECT_NEAR(copy.momentum,                  orig.momentum,                  1e-5f);
    EXPECT_EQ(copy.outputTolerances, orig.outputTolerances);
    EXPECT_NEAR(copy.trainingSuccessPercentage, orig.trainingSuccessPercentage, 1e-5f);
    EXPECT_NEAR(copy.nudgeAmount,               orig.nudgeAmount,               1e-5f);
    EXPECT_EQ(copy.mtxfile,          orig.mtxfile);
    EXPECT_EQ(copy.infile,           orig.infile);
    EXPECT_EQ(copy.outfile,          orig.outfile);
    EXPECT_EQ(copy.stsfile,          orig.stsfile);
    EXPECT_EQ(copy.failedfactsfile,  orig.failedfactsfile);
    EXPECT_EQ(copy.inputFileHasHeader, orig.inputFileHasHeader);
    EXPECT_NEAR(copy.loadAvg, orig.loadAvg, 1e-5f);
    EXPECT_EQ(copy.memFree,   orig.memFree);
    EXPECT_EQ(copy.swapFree,  orig.swapFree);
    EXPECT_EQ(copy.numInputRows, orig.numInputRows);
    EXPECT_NEAR(copy.meanSumSquaredError, orig.meanSumSquaredError, 1e-5f);
    EXPECT_NEAR(copy.percentFactsCorrect, orig.percentFactsCorrect, 1e-5f);
    EXPECT_EQ(copy.numberOfPasses, orig.numberOfPasses);
}

TEST(PacketJSON, EmptyStringFields) {
    Packet p;
    p.packetType = COEF_PACKET;
    Packet copy = Packet::fromJSON(p.toJSON());
    EXPECT_TRUE(copy.mtxfile.empty());
    EXPECT_TRUE(copy.infile.empty());
    EXPECT_TRUE(copy.outfile.empty());
    EXPECT_TRUE(copy.stsfile.empty());
    EXPECT_TRUE(copy.failedfactsfile.empty());
}

TEST(PacketJSON, NeuronsPreservedExactly) {
    Packet p;
    p.neurons = {2, 16, 16, 8, 1, 0, 0, 0};
    Packet copy = Packet::fromJSON(p.toJSON());
    ASSERT_EQ(copy.neurons.size(), static_cast<size_t>(MAX_LAYERS));
    EXPECT_EQ(copy.neurons[0], 2);
    EXPECT_EQ(copy.neurons[1], 16);
    EXPECT_EQ(copy.neurons[2], 16);
    EXPECT_EQ(copy.neurons[3], 8);
    EXPECT_EQ(copy.neurons[4], 1);
    EXPECT_EQ(copy.neurons[5], 0);
    EXPECT_EQ(copy.neurons[6], 0);
    EXPECT_EQ(copy.neurons[7], 0);
}

TEST(PacketJSON, MissingFieldsGetDefaults) {
    // Minimal JSON — only packetType present
    std::string json = R"({"packetType":102})";
    Packet p = Packet::fromJSON(json);
    EXPECT_EQ(p.packetType, TRAIN_PACKET);
    EXPECT_EQ(p.netID,  0);
    EXPECT_EQ(p.ccode,  0);
    EXPECT_EQ(p.layers, 0);
    EXPECT_FLOAT_EQ(p.learningRate, 0.0f);
    EXPECT_TRUE(p.status.empty());
}

TEST(PacketJSON, InvalidJSONThrows) {
    EXPECT_THROW(Packet::fromJSON("not valid json {{{"), nlohmann::json::exception);
}

TEST(PacketJSON, JSONFitsInPacketLimit) {
    // A typical fully-populated packet must fit within the protocol limit
    Packet p;
    p.netID                      = 999;
    p.packetType                 = TRAIN_PACKET;
    p.neurons                    = {128, 256, 256, 128, 64, 32, 16, 1};
    p.layers                     = 8;
    p.mtxfile                    = "/opt/neural/data/very/long/path/to/matrix.mtx";
    p.infile                     = "/opt/neural/data/very/long/path/to/training_data.csv";
    p.outfile                    = "/opt/neural/data/very/long/path/to/output.csv";
    p.stsfile                    = "/opt/neural/data/very/long/path/to/stats.csv";
    p.failedfactsfile            = "/opt/neural/data/very/long/path/to/failed.csv";
    p.learningRate               = 0.001f;
    p.momentum                   = 0.99f;
    p.outputTolerances = {0.001};
    p.trainingSuccessPercentage  = 99.9f;
    p.nudgeAmount                = 0.001f;
    p.src                        = "192.168.100.200";
    p.dest                       = "192.168.100.100";
    p.status                     = "training in progress";

    std::string json = p.toJSON();
    EXPECT_LT(json.size(), MAX_PACKET_LENGTH);
}

// ---------------------------------------------------------------------------
// packetTypeName()
// ---------------------------------------------------------------------------

TEST(PacketTypeName, AllKnownTypes) {
    auto name = [](int t) { Packet p; p.packetType = t; return p.packetTypeName(); };

    EXPECT_EQ(name(COEF_PACKET),          "COEF");
    EXPECT_EQ(name(RUN_PACKET),           "RUN");
    EXPECT_EQ(name(TRAIN_PACKET),         "TRAIN");
    EXPECT_EQ(name(CONTINUE_TRAINING_PACKET),       "CONTINUE_TRAINING");
    EXPECT_EQ(name(TEST_PACKET),          "TEST");
    EXPECT_EQ(name(STATS_PACKET),         "STATS");
    EXPECT_EQ(name(CANCEL_PACKET),        "CANCEL");
    EXPECT_EQ(name(ERROR_PACKET),         "ERROR");
    EXPECT_EQ(name(NETFINISHED_PACKET),   "NETFINISHED");
    EXPECT_EQ(name(NUDGE_PACKET),         "NUDGE");
    EXPECT_EQ(name(SHUTDOWN_PACKET),      "SHUTDOWN");
    EXPECT_EQ(name(REMOVENETWORK_PACKET), "REMOVENETWORK");
}

TEST(PacketTypeName, UnknownTypeIncludesCode) {
    Packet p;
    p.packetType = 999;
    EXPECT_EQ(p.packetTypeName(), "UNKNOWN(999)");
}

TEST(PacketJSON, ModernTrainingStatisticsRoundTrip) {
    Packet original;
    original.packetType = NETFINISHED_PACKET;
    original.maxEpochs = 123;
    original.confidenceThreshold = 0.87f;
    original.meanObjectiveLoss = 0.123456789012345;
    original.percentFactsCorrect = 92.0f;
    original.percentFactsConfident = 90.0f;
    original.percentFactsCorrectAndConfident = 88.0f;
    original.percentFactsIncorrectAndConfident = 2.0f;
    const Packet copy = Packet::fromJSON(original.toJSON());
    EXPECT_EQ(copy.maxEpochs, original.maxEpochs);
    EXPECT_EQ(copy.confidenceThreshold, original.confidenceThreshold);
    EXPECT_EQ(copy.meanObjectiveLoss, original.meanObjectiveLoss);
    EXPECT_EQ(copy.percentFactsCorrect, original.percentFactsCorrect);
    EXPECT_EQ(copy.percentFactsConfident, original.percentFactsConfident);
    EXPECT_EQ(copy.percentFactsCorrectAndConfident, original.percentFactsCorrectAndConfident);
    EXPECT_EQ(copy.percentFactsIncorrectAndConfident, original.percentFactsIncorrectAndConfident);
}

TEST(PacketDefaults, ModernTrainingParameters) {
    const Packet packet;
    EXPECT_EQ(packet.maxEpochs, 0);
    EXPECT_EQ(packet.confidenceThreshold, 0.95f);
    EXPECT_EQ(packet.meanObjectiveLoss, 0.0);
}

TEST(PacketJSON, OutputToleranceFieldOmittedWhenAbsent) {
    Packet p;
    const auto json = nlohmann::json::parse(p.toJSON());
    EXPECT_FALSE(json.contains("outputTolerances"));
    EXPECT_FALSE(json.contains("trainingTolerance"));
    EXPECT_FALSE(json.contains("testingTolerance"));
    p.outputTolerances = {0.0, 0.125};
    EXPECT_EQ(nlohmann::json::parse(p.toJSON()).at("outputTolerances"),
              nlohmann::json::array({0.0, 0.125}));
}
