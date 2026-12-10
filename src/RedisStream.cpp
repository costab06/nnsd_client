#include "RedisStream.h"

#include <hiredis.h>

#include <chrono>
#include <iostream>
#include <sstream>
#include <thread>
#include <unistd.h>   // gethostname

// ── helpers ───────────────────────────────────────────────────────────────────

static std::string makeConsumerName() {
    char host[256] = "unknown";
    gethostname(host, sizeof(host));
    return std::string(host) + "-" + std::to_string(getpid());
}

// Set a read/write timeout on a hiredis context (milliseconds).
static void setSocketTimeout(redisContext* ctx, int ms) {
    struct timeval tv;
    tv.tv_sec  =  ms / 1000;
    tv.tv_usec = (ms % 1000) * 1000;
    redisSetTimeout(ctx, tv);
}

// ── RedisStreamPublisher ──────────────────────────────────────────────────────

RedisStreamPublisher::RedisStreamPublisher(const std::string& host, int port,
                                            const std::string& stream)
    : m_host(host), m_port(port), m_stream(stream) {}

RedisStreamPublisher::~RedisStreamPublisher() {
    std::lock_guard lk(m_mu);
    if (m_ctx) { redisFree(m_ctx); m_ctx = nullptr; }
}

bool RedisStreamPublisher::ensureConnected() {
    if (m_ctx && !m_ctx->err) return true;
    if (m_ctx) { redisFree(m_ctx); m_ctx = nullptr; }
    m_ctx = redisConnect(m_host.c_str(), m_port);
    if (!m_ctx || m_ctx->err) {
        std::cerr << "[redis-pub] connect failed: "
                  << (m_ctx ? m_ctx->errstr : "OOM") << "\n";
        if (m_ctx) { redisFree(m_ctx); m_ctx = nullptr; }
        return false;
    }
    setSocketTimeout(m_ctx, 2000);
    return true;
}

bool RedisStreamPublisher::publish(const Packet& p) {
    std::lock_guard lk(m_mu);
    if (!ensureConnected()) return false;

    const std::string json = p.toJSON();
    auto* reply = static_cast<redisReply*>(
        redisCommand(m_ctx, "XADD %s * packet %b",
                     m_stream.c_str(), json.data(), json.size()));

    if (!reply) {
        std::cerr << "[redis-pub] XADD failed, connection lost\n";
        redisFree(m_ctx);
        m_ctx = nullptr;
        return false;
    }
    freeReplyObject(reply);
    return true;
}

// ── RedisStreamConsumer ───────────────────────────────────────────────────────

RedisStreamConsumer::RedisStreamConsumer(const std::string& host, int port,
                                          const std::string& stream,
                                          const std::string& group,
                                          std::function<void(const Packet&)> cb)
    : m_host(host), m_port(port)
    , m_stream(stream), m_group(group)
    , m_consumer(makeConsumerName())
    , m_cb(std::move(cb)) {}

RedisStreamConsumer::~RedisStreamConsumer() {
    stop();
}

void RedisStreamConsumer::start() {
    m_running = true;
    m_thread = std::thread(&RedisStreamConsumer::run, this);
}

void RedisStreamConsumer::stop() {
    m_running = false;
    if (m_thread.joinable()) m_thread.join();
}

void RedisStreamConsumer::ensureGroup(redisContext* ctx) {
    // Create group starting at "$" (only messages from now on).
    // Ignore BUSYGROUP error — group already exists from a previous run.
    auto* reply = static_cast<redisReply*>(
        redisCommand(ctx, "XGROUP CREATE %s %s $ MKSTREAM",
                     m_stream.c_str(), m_group.c_str()));
    if (reply) {
        if (reply->type == REDIS_REPLY_ERROR &&
            std::string(reply->str).find("BUSYGROUP") == std::string::npos) {
            std::cerr << "[redis-con] XGROUP CREATE: " << reply->str << "\n";
        }
        freeReplyObject(reply);
    }
}

void RedisStreamConsumer::drainPending(redisContext* ctx) {
    // Read messages that were delivered to this consumer but never ACK'd
    // (e.g. because the process crashed between delivery and processing).
    // We keep reading batches until the PEL is empty.
    while (m_running) {
        auto* reply = static_cast<redisReply*>(
            redisCommand(ctx,
                "XREADGROUP GROUP %s %s COUNT 100 STREAMS %s 0",
                m_group.c_str(), m_consumer.c_str(), m_stream.c_str()));
        if (!reply) return;

        // Check if there are any entries.
        bool anyEntries = false;
        if (reply->type == REDIS_REPLY_ARRAY && reply->elements > 0) {
            auto* streamEl = reply->element[0];
            if (streamEl->type == REDIS_REPLY_ARRAY && streamEl->elements >= 2) {
                auto* entries = streamEl->element[1];
                if (entries->type == REDIS_REPLY_ARRAY && entries->elements > 0)
                    anyEntries = true;
            }
        }
        processReply(ctx, reply);
        freeReplyObject(reply);
        if (!anyEntries) break;
    }
    std::cerr << "[redis-con] PEL drained\n";
}

void RedisStreamConsumer::processReply(redisContext* ctx, redisReply* reply) {
    // XREADGROUP reply: array of [stream_name, [entries...]]
    // Each entry: [message_id, [field, value, ...]]
    if (!reply || reply->type != REDIS_REPLY_ARRAY || reply->elements == 0)
        return;

    for (size_t s = 0; s < reply->elements; ++s) {
        auto* streamEl = reply->element[s];
        if (!streamEl || streamEl->type != REDIS_REPLY_ARRAY ||
            streamEl->elements < 2) continue;

        auto* entries = streamEl->element[1];
        if (!entries || entries->type != REDIS_REPLY_ARRAY) continue;

        for (size_t e = 0; e < entries->elements; ++e) {
            auto* entry = entries->element[e];
            if (!entry || entry->type != REDIS_REPLY_ARRAY ||
                entry->elements < 2) continue;

            auto* idEl     = entry->element[0];
            auto* fieldsEl = entry->element[1];
            if (!idEl || idEl->type != REDIS_REPLY_STRING) continue;
            if (!fieldsEl || fieldsEl->type != REDIS_REPLY_ARRAY) continue;

            std::string msgId(idEl->str, idEl->len);
            std::string json;

            // Scan field-value pairs for "packet"
            for (size_t f = 0; f + 1 < fieldsEl->elements; f += 2) {
                auto* fk = fieldsEl->element[f];
                auto* fv = fieldsEl->element[f + 1];
                if (fk && fk->type == REDIS_REPLY_STRING &&
                    std::string(fk->str, fk->len) == "packet" &&
                    fv && fv->type == REDIS_REPLY_STRING) {
                    json = std::string(fv->str, fv->len);
                }
            }

            if (!json.empty()) {
                try {
                    Packet p = Packet::fromJSON(json);
                    m_cb(p);
                } catch (const std::exception& ex) {
                    std::cerr << "[redis-con] parse error for msg "
                              << msgId << ": " << ex.what() << "\n";
                }
            }

            // ACK regardless of parse success to avoid infinite replay loop.
            auto* ack = static_cast<redisReply*>(
                redisCommand(ctx, "XACK %s %s %s",
                             m_stream.c_str(), m_group.c_str(), msgId.c_str()));
            if (ack) freeReplyObject(ack);
        }
    }
}

void RedisStreamConsumer::run() {
    std::cerr << "[redis-con] consumer " << m_consumer
              << " starting on stream " << m_stream << "\n";

    while (m_running) {
        redisContext* ctx = redisConnect(m_host.c_str(), m_port);
        if (!ctx || ctx->err) {
            std::cerr << "[redis-con] connect failed: "
                      << (ctx ? ctx->errstr : "OOM") << ", retrying in 3s\n";
            if (ctx) redisFree(ctx);
            std::this_thread::sleep_for(std::chrono::seconds(3));
            continue;
        }
        // Socket timeout must exceed BLOCK duration so hiredis doesn't
        // treat a blocking idle as an error.
        setSocketTimeout(ctx, 3000);

        ensureGroup(ctx);
        drainPending(ctx);

        std::cerr << "[redis-con] connected, waiting for events\n";

        while (m_running) {
            // BLOCK 2000ms: returns nil array on timeout, entries otherwise.
            auto* reply = static_cast<redisReply*>(
                redisCommand(ctx,
                    "XREADGROUP GROUP %s %s BLOCK 2000 COUNT 100 STREAMS %s >",
                    m_group.c_str(), m_consumer.c_str(), m_stream.c_str()));

            if (!reply) {
                std::cerr << "[redis-con] connection lost, reconnecting\n";
                break;  // outer loop reconnects
            }

            processReply(ctx, reply);
            freeReplyObject(reply);
        }

        redisFree(ctx);
    }
    std::cerr << "[redis-con] consumer stopped\n";
}
