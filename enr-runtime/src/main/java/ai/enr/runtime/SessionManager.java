package ai.enr.runtime;

import ai.enr.compute.DeviceKvBackend;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.inference.session.InferenceSession;

import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Session manager: creates and tracks independent inference sessions,
 * enforces global concurrency limits and idle timeout eviction.
 */
public final class SessionManager {

    private final RuntimeConfig config;
    private final ConcurrentHashMap<String, InferenceSession> sessions = new ConcurrentHashMap<>();
    private final AtomicInteger liveSessions = new AtomicInteger();

    public SessionManager(RuntimeConfig config) {
        this.config = config;
    }

    public InferenceSession create(String modelId, ModelInstance model) {
        while (true) {
            int current = liveSessions.get();
            if (current >= config.maxConcurrentSessions()) {
                throw new IllegalStateException("Concurrent session limit reached: "
                        + config.maxConcurrentSessions());
            }
            if (liveSessions.compareAndSet(current, current + 1)) {
                break;
            }
        }
        try {
            DeviceKvBackend kvBackend = model.backend() instanceof DeviceKvBackend d ? d : null;
            InferenceSession session = new InferenceSession(modelId, model.transformer().config(),
                    kvBackend, model.kvPlacement(), model.kvGpuLayers());
            sessions.put(session.id(), session);
            model.beginSession();
            return session;
        } catch (RuntimeException | Error e) {
            liveSessions.decrementAndGet();
            throw e;
        }
    }

    public Optional<InferenceSession> find(String sessionId) {
        return Optional.ofNullable(sessions.get(sessionId));
    }

    public InferenceSession require(String sessionId) {
        return find(sessionId)
                .orElseThrow(() -> new IllegalArgumentException("Session not found: " + sessionId));
    }

    public void remove(String sessionId, ModelManager models) {
        InferenceSession removed = sessions.remove(sessionId);
        if (removed != null) {
            liveSessions.decrementAndGet();
            ModelInstance model = models.get(removed.modelId());
            if (model != null) {
                model.transformer().releaseSession(removed.kvCache());
                model.endSession();
            }
        }
    }

    public List<InferenceSession> list() {
        return sessions.values().stream()
                .sorted(Comparator.comparingLong(InferenceSession::createdAt))
                .toList();
    }

    public List<InferenceSession> listForModel(String modelId) {
        return sessions.values().stream()
                .filter(s -> s.modelId().equals(modelId))
                .toList();
    }

    public int liveCount() {
        return liveSessions.get();
    }

    public int totalCount() {
        return sessions.size();
    }

    /**
     * Evicts sessions idle longer than the configured timeout. Returns evicted ids.
     */
    public List<String> evictIdle(ModelManager models) {
        long now = System.currentTimeMillis();
        long timeoutMs = config.sessionIdleTimeoutSeconds() * 1000L;
        List<String> evicted = sessions.values().stream()
                .filter(s -> now - s.lastActiveAt() > timeoutMs)
                .map(InferenceSession::id)
                .toList();
        for (String id : evicted) {
            remove(id, models);
        }
        return evicted;
    }

    public Map<String, InferenceSession> all() {
        return new ConcurrentHashMap<>(sessions);
    }

    /**
     * Actual KV-cache placement and memory usage across live sessions, grouped
     * per session and aggregated. Values come from each session's live
     * {@link ai.enr.inference.KVCache#metrics()}.
     */
    public JsonObject kvMetrics() {
        return kvMetrics(null);
    }

    public JsonObject kvMetricsForModel(String modelId) {
        return kvMetrics(modelId);
    }

    private JsonObject kvMetrics(String modelId) {
        JsonArray entries = new JsonArray();
        long gpuBytes = 0;
        long hostBytes = 0;
        long allocatedBytes = 0;
        long gpuLayers = 0;
        long hostLayers = 0;
        long sessionsWithDevice = 0;
        for (InferenceSession session : list()) {
            if (modelId != null && !modelId.equals(session.modelId())) {
                continue;
            }
            JsonObject kv = session.kvCache().metrics();
            JsonObject entry = new JsonObject();
            entry.put("session_id", session.id());
            entry.put("model", session.modelId());
            entry.put("kv", kv);
            entries.add(entry);
            long gb = kv.getLong("gpu_bytes", 0L);
            long hb = kv.getLong("host_bytes", 0L);
            gpuBytes += gb;
            hostBytes += hb;
            allocatedBytes += kv.getLong("allocated_bytes", 0L);
            gpuLayers += kv.getLong("gpu_layers", 0L);
            hostLayers += kv.getLong("host_layers", 0L);
            if (gb > 0) {
                sessionsWithDevice++;
            }
        }
        JsonObject out = new JsonObject();
        out.put("sessions", entries);
        out.put("session_count", entries.size());
        out.put("gpu_bytes", gpuBytes);
        out.put("host_bytes", hostBytes);
        out.put("allocated_bytes", allocatedBytes);
        out.put("gpu_layers", gpuLayers);
        out.put("host_layers", hostLayers);
        out.put("sessions_with_device_kv", sessionsWithDevice);
        return out;
    }
}
