package ai.enr.manager.provider;

import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.manager.clean.TimestampParser;

import java.util.ArrayList;
import java.util.List;

/**
 * One configured provider. The API key is a secret: it is stored in the
 * state file (0600) but never returned by {@link #toJson()} and never logged.
 */
public record Provider(
        String id,
        ProviderType type,
        String name,
        String baseUrl,
        String apiKey,
        boolean enabled,
        List<String> models,
        long modelsRefreshedAt,
        long lastTestAt,
        boolean lastTestOk,
        String lastTestMessage,
        long createdAt,
        long updatedAt) {

    /** Backward-compatible constructor: updatedAt defaults to createdAt. */
    public Provider(String id, ProviderType type, String name, String baseUrl, String apiKey,
                    boolean enabled, List<String> models, long modelsRefreshedAt,
                    long lastTestAt, boolean lastTestOk, String lastTestMessage, long createdAt) {
        this(id, type, name, baseUrl, apiKey, enabled, models, modelsRefreshedAt, lastTestAt,
                lastTestOk, lastTestMessage, createdAt, createdAt);
    }

    public Provider(String id, ProviderType type, String name, String baseUrl, String apiKey,
                    boolean enabled) {
        this(id, type, name, baseUrl, apiKey, enabled, List.of(), 0, 0, false, "",
                System.currentTimeMillis(), System.currentTimeMillis());
    }

    public Provider withModels(List<String> models) {
        long now = System.currentTimeMillis();
        return new Provider(id, type, name, baseUrl, apiKey, enabled,
                models == null ? List.of() : models,
                now, lastTestAt, lastTestOk, lastTestMessage, createdAt, now);
    }

    public Provider withTestResult(boolean ok, String message) {
        long now = System.currentTimeMillis();
        return new Provider(id, type, name, baseUrl, apiKey, enabled, models, modelsRefreshedAt,
                now, ok, message, createdAt, now);
    }

    public Provider withConfig(String newName, String newBaseUrl, String newApiKey, boolean newEnabled) {
        long now = System.currentTimeMillis();
        return new Provider(id, type,
                newName == null ? name : newName,
                newBaseUrl == null ? baseUrl : newBaseUrl,
                newApiKey == null ? apiKey : newApiKey,
                newEnabled, models, modelsRefreshedAt, lastTestAt, lastTestOk, lastTestMessage,
                createdAt, now);
    }

    /** JSON for API responses and persistence. API keys are redacted. */
    public JsonObject toJson() {
        JsonObject obj = new JsonObject();
        obj.put("id", id);
        obj.put("type", type.id());
        obj.put("name", name);
        obj.put("base_url", baseUrl);
        obj.put("api_key_configured", apiKey != null && !apiKey.isBlank());
        obj.put("enabled", enabled);
        obj.put("local", type.local());
        JsonArray modelArr = new JsonArray();
        for (String model : models) {
            modelArr.add(model);
        }
        obj.put("models", modelArr);
        obj.put("models_refreshed_at", modelsRefreshedAt);
        obj.put("last_test_at", lastTestAt);
        obj.put("last_test_ok", lastTestOk);
        obj.put("last_test_message", lastTestMessage == null ? "" : lastTestMessage);
        obj.put("created_at", createdAt);
        obj.put("updated_at", updatedAt);
        obj.put("connected", lastTestOk && System.currentTimeMillis() - lastTestAt < 300_000);
        return obj;
    }

    public JsonObject toJsonWithSecret() {
        JsonObject obj = toJson();
        obj.put("api_key", apiKey == null ? "" : apiKey);
        return obj;
    }

    public static Provider fromJson(JsonObject obj) {
        String typeId = obj.getString("type", "");
        if (typeId.isBlank()) {
            throw new IllegalArgumentException("Provider entry missing 'type': " + obj);
        }
        String id = obj.getString("id", typeId);
        List<String> models = new ArrayList<>();
        JsonArray arr = obj.getArray("models");
        if (arr != null) {
            for (int i = 0; i < arr.size(); i++) {
                String model = arr.getString(i);
                if (model != null) {
                    models.add(model);
                }
            }
        }
        long created = TimestampParser.firstValid(obj, "created_at", "createdAt");
        long createdOrZero = created == TimestampParser.INVALID ? 0L : created;
        long updated = TimestampParser.firstValid(obj, "updated_at", "updatedAt");
        long updatedAt = updated != TimestampParser.INVALID ? updated : createdOrZero;
        return new Provider(id, ProviderType.fromId(typeId),
                obj.getString("name", id),
                obj.getString("base_url", ""),
                obj.getString("api_key", ""),
                obj.getBoolean("enabled", true),
                List.copyOf(models),
                obj.getLong("models_refreshed_at", 0L),
                obj.getLong("last_test_at", 0L),
                obj.getBoolean("last_test_ok", false),
                obj.getString("last_test_message", ""),
                createdOrZero,
                updatedAt);
    }
}
