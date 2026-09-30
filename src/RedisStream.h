#pragma once

#include "Packet.h"

#include <atomic>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

struct redisContext;
struct redisReply;

// ── RedisStreamPublisher ──────────────────────────────────────────────────────
// Called from the TCP listener callback thread. XADDs every received Packet
// to the configured Redis Stream as a single "packet" field containing the
// Packet's JSON representation.
//
// Thread-safe: reconnects transparently if the Redis connection drops.

class RedisStreamPublisher {
public:
    RedisStreamPublisher(const std::string& host, int port,
                         const std::string& stream);
    ~RedisStreamPublisher();

    // Returns true on success.  On failure, logs and returns false (non-fatal;
    // the packet is simply not persisted — same behaviour as the old TCP path).
    bool publish(const Packet& p);

private:
    std::string    m_host;
    int            m_port;
    std::string    m_stream;
    redisContext*  m_ctx = nullptr;
    std::mutex     m_mu;

    bool ensureConnected();   // called under m_mu
};

// ── RedisStreamConsumer ───────────────────────────────────────────────────────
// Runs a background thread that reads from a Redis Stream consumer group.
//
// On first start, creates the group starting at "$" (only new messages).
// On restart, drains any unacknowledged messages from the PEL first (messages
// that were published but not ACK'd before the previous shutdown), then
// continues with ">".
//
// Each message is parsed back into a Packet and the callback is invoked.
// Messages are ACK'd after the callback returns.

class RedisStreamConsumer {
public:
    RedisStreamConsumer(const std::string& host, int port,
                        const std::string& stream,
                        const std::string& group,
                        std::function<void(const Packet&)> cb);
    ~RedisStreamConsumer();

    void start();
    void stop();

private:
    std::string   m_host;
    int           m_port;
    std::string   m_stream;
    std::string   m_group;
    std::string   m_consumer;   // hostname-pid, unique per process instance
    std::function<void(const Packet&)> m_cb;

    std::thread        m_thread;
    std::atomic<bool>  m_running{false};

    void run();

    // Create the consumer group if it doesn't already exist.
    void ensureGroup(redisContext* ctx);

    // Replay unacknowledged messages from the PEL (pending entries list).
    void drainPending(redisContext* ctx);

    // Parse an XREADGROUP reply and invoke the callback for each entry.
    // ACKs each entry after the callback returns.
    void processReply(redisContext* ctx, redisReply* reply);
};
