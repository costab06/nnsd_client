#pragma once

#include "Packet.h"
#include <functional>
#include <string>
#include <thread>
#include <atomic>

// Callback type for async packets (STATS, NETFINISHED, ERROR)
using AsyncCallback = std::function<void(const Packet&)>;

class NnsdClient {
public:
    // localInterface: name of the network interface to use for the local IP
    // (e.g. "ens33", "enp0s3"). Leave empty to auto-detect.
    explicit NnsdClient(const std::string& serverHost,
                        int serverPort = NNSD_PORT,
                        const std::string& localInterface = "");
    ~NnsdClient();

    // --- Synchronous commands (send + receive response) ---

    // Get server load, memory, and swap stats
    Packet coef();

    // Train a network (resumes from mtxfile if it exists)
    Packet train(int netID,
                 const std::vector<int>& neurons,
                 const std::string& infile,
                 const std::string& mtxfile,
                 const std::string& outfile,
                 const std::string& stsfile,
                 float learningRate,
                 float momentum,
                 float trainingTolerance,
                 float trainingSuccessPercentage,
                 float nudgeAmount,
                 bool inputFileHasHeader = false,
                 bool groundTruthFirst = false,
                 bool categoricalOutput = false,
                 int  activationFunction = ACTIVATION_SIGMOID,
                 float weightDecay = 0.0f,
                 float dropoutRate = 0.0f,
                 bool useAdam = false,
                 float adamBeta1 = 0.9f,
                 float adamBeta2 = 0.999f,
                 float adamEpsilon = 1e-8f,
                 long  trainingTimeout = 0);

    // Retrain a network from scratch (deletes existing mtxfile)
    Packet retrain(int netID,
                   const std::vector<int>& neurons,
                   const std::string& infile,
                   const std::string& mtxfile,
                   const std::string& outfile,
                   const std::string& stsfile,
                   float learningRate,
                   float momentum,
                   float trainingTolerance,
                   float trainingSuccessPercentage,
                   float nudgeAmount,
                   bool inputFileHasHeader = false,
                   bool groundTruthFirst = false,
                   bool categoricalOutput = false,
                   int  activationFunction = ACTIVATION_SIGMOID,
                   float weightDecay = 0.0f,
                   float dropoutRate = 0.0f,
                   bool useAdam = false,
                   float adamBeta1 = 0.9f,
                   float adamBeta2 = 0.999f,
                   float adamEpsilon = 1e-8f,
                   long  trainingTimeout = 0);

    // Run inference using an existing matrix file
    Packet run(int netID,
               const std::string& infile,
               const std::string& mtxfile,
               const std::string& outfile,
               bool inputFileHasHeader = false,
               bool categoricalOutput = false,
               bool outputLabelFirst = true);

    // Test a trained network
    Packet test(int netID,
                const std::string& infile,
                const std::string& mtxfile,
                const std::string& outfile,
                const std::string& failedfactsfile,
                float testingTolerance,
                bool inputFileHasHeader = false,
                bool groundTruthFirst = false,
                bool categoricalOutput = false,
                bool outputLabelFirst = true);

    // Cancel an active network operation
    Packet cancel(int netID);

    // Nudge weights to escape a local minimum
    Packet nudge(int netID, float nudgeAmount);

    // Shutdown the server
    Packet shutdown();

    // --- Async listener ---

    // Start listening for STATS/NETFINISHED/ERROR packets.
    // listenPort=0 (default) lets the OS pick a free port; the chosen port is
    // stored in m_listenPort and sent to the server via callbackPort.
    void startAsyncListener(const AsyncCallback& callback, int listenPort = 0);

    // Stop the async listener
    void stopAsyncListener();

    // Set/get the callback port without starting a listener.
    // Used by the HTTP server so all per-host clients share the same port.
    void setCallbackPort(int port) { m_listenPort = port; }
    int  callbackPort()      const { return m_listenPort;  }

private:
    std::string     m_serverHost;
    int             m_serverPort;
    std::string     m_localInterface;
    int             m_listenPort{0};   // actual port after bind (OS-assigned when 0 requested)
    std::thread     m_listenerThread;
    std::atomic<bool> m_listenerRunning{false};
    int             m_listenerFd{-1};

    Packet sendPacket(const Packet& packet);
    std::string getLocalIP();
};
