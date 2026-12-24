package ai.enr.manager.store;

import ai.enr.core.json.Json;
import ai.enr.core.json.JsonObject;
import ai.enr.manager.clean.TimestampParser;

import java.nio.file.Path;

/**
 * Persistent metadata for one installed local model.
 *
 * <p>{@code owner} identifies ENR-owned registrations ({@code "ENR"}).
 * Synthetic/external/local-scan/Ollama manifests and legacy manifests without
 * an explicit owner are unowned and must never be treated as ENR-owned.
 * {@code updatedAt} is epoch milliseconds; when absent or invalid it falls back
 * to {@code installedAt} (then 0).</p>
 */
public record ModelManifest(
        String id,
        String fileName,
        String format,
        String digest,
        long sizeBytes,
        String source,
        long installedAt,
        boolean verified,
        Path directory,
        JsonObject metadata,
        String owner,
        long updatedAt) {

    /** Backward-compatible constructor: unowned registration, updatedAt = installedAt. */
    public ModelManifest(String id, String fileName, String format, String digest,
                         long sizeBytes, String source, long installedAt, boolean verified,
                         Path directory, JsonObject metadata) {
        this(id, fileName, format, digest, sizeBytes, source, installedAt, verified, directory,
                metadata, "", installedAt);
    }

    public static ModelManifest of(String id, String fileName, String format, String digest,
                                   long sizeBytes, String source, long installedAt, Path directory) {
        return of(id, fileName, format, digest, sizeBytes, source, installedAt, directory, null);
    }

    public static ModelManifest of(String id, String fileName, String format, String digest,
                                   long sizeBytes, String source, long installedAt, Path directory,
                                   JsonObject metadata) {
        return new ModelManifest(id, fileName, format, digest, sizeBytes, source, installedAt,
                digest != null && !digest.isBlank(), directory, metadata, "", installedAt);
    }

    /** Creates an explicitly owned registration (used by ENR import/register/download paths). */
    public static ModelManifest owned(String id, String fileName, String format, String digest,
                                      long sizeBytes, String source, long installedAt, Path directory,
                                      JsonObject metadata, String owner, long updatedAt) {
        return new ModelManifest(id, fileName, format, digest, sizeBytes, source, installedAt,
                digest != null && !digest.isBlank(), directory, metadata,
                owner == null ? "" : owner, updatedAt);
    }

    public Path modelFile() {
        return directory.resolve(fileName);
    }

    public JsonObject toJson() {
        JsonObject obj = new JsonObject();
        obj.put("id", id);
        obj.put("file_name", fileName);
        obj.put("format", format);
        obj.put("digest", digest == null ? "" : digest);
        obj.put("size_bytes", sizeBytes);
        obj.put("source", source == null ? "" : source);
        obj.put("installed_at", installedAt);
        obj.put("verified", verified);
        obj.put("metadata", metadata);
        obj.put("owner", owner == null ? "" : owner);
        obj.put("updated_at", updatedAt);
        return obj;
    }

    public static ModelManifest fromJson(JsonObject obj, Path directory) {
        long installedAt = obj.getLong("installed_at", 0);
        long updated = TimestampParser.firstValid(obj, "updated_at", "updatedAt");
        long updatedAt = updated != TimestampParser.INVALID ? updated
                : (installedAt >= 0 ? installedAt : 0L);
        return new ModelManifest(
                obj.getString("id", ""),
                obj.getString("file_name", "model.gguf"),
                obj.getString("format", "gguf"),
                obj.getString("digest", ""),
                obj.getLong("size_bytes", 0),
                obj.getString("source", ""),
                installedAt,
                obj.getBoolean("verified", false),
                directory,
                obj.getObject("metadata"),
                obj.getString("owner", ""),
                updatedAt);
    }

    public static ModelManifest read(Path directory) {
        Path manifestPath = directory.resolve("manifest.json");
        try {
            JsonObject obj = Json.parseObject(java.nio.file.Files.readString(manifestPath));
            return fromJson(obj, directory);
        } catch (Exception e) {
            return null;
        }
    }

    public void write() {
        Path manifestPath = directory.resolve("manifest.json");
        try {
            java.nio.file.Files.createDirectories(directory);
            java.nio.file.Files.writeString(manifestPath, Json.write(toJson(), true));
        } catch (Exception e) {
            throw new IllegalStateException("Failed to write model manifest " + manifestPath, e);
        }
    }
}
