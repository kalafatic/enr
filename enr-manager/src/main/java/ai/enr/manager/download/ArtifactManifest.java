package ai.enr.manager.download;

import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Complete resolved plan for acquiring one logical model artifact. A manifest
 * may contain one file or multiple ordered shards; every required file carries
 * its source location, expected size, optional digest and ordering information.
 * It is produced by {@link ModelArtifactResolver} before any transfer starts
 * and is persisted on download jobs and (summarized) in the final ENR model
 * manifest.
 */
public record ArtifactManifest(
        String modelId,
        String source,
        String sourceId,
        String revision,
        String architecture,
        String format,
        String quantization,
        long totalBytes,
        List<ArtifactFile> files,
        String destinationId,
        String expectedAdapter,
        List<String> dependencies,
        List<String> warnings,
        Map<String, String> metadata) {

    /** One required artifact file (a GGUF shard, single GGUF or EVO file). */
    public record ArtifactFile(
            String fileName,
            String sourcePath,
            String url,
            String digest,
            long sizeBytes,
            int index,
            int shardIndex,
            int shardCount) {

        public ArtifactFile {
            fileName = fileName == null ? "" : fileName;
            sourcePath = sourcePath == null ? "" : sourcePath;
            url = url == null ? "" : url;
            digest = normalizeDigest(digest);
            index = Math.max(1, index);
            shardIndex = Math.max(0, shardIndex);
            shardCount = Math.max(0, shardCount);
        }

        public boolean local() {
            return !sourcePath.isBlank();
        }

        public boolean sharded() {
            return shardCount > 1;
        }

        JsonObject toJson() {
            JsonObject o = new JsonObject();
            o.put("file_name", fileName);
            o.put("source_path", sourcePath);
            o.put("url", url);
            o.put("digest", digest);
            o.put("size_bytes", sizeBytes);
            o.put("index", index);
            o.put("shard_index", shardIndex);
            o.put("shard_count", shardCount);
            return o;
        }

        static ArtifactFile fromJson(JsonObject o) {
            return new ArtifactFile(
                    o.getString("file_name", ""),
                    o.getString("source_path", ""),
                    o.getString("url", ""),
                    o.getString("digest", ""),
                    o.getLong("size_bytes", 0),
                    o.getInt("index", 1),
                    o.getInt("shard_index", 0),
                    o.getInt("shard_count", 0));
        }
    }

    public ArtifactManifest {
        modelId = modelId == null ? "" : modelId;
        source = source == null ? "" : source;
        sourceId = sourceId == null ? "" : sourceId;
        revision = revision == null || revision.isBlank() ? "main" : revision;
        architecture = architecture == null ? "" : architecture;
        format = format == null || format.isBlank() ? "gguf" : format.toLowerCase(Locale.ROOT);
        quantization = quantization == null ? "" : quantization;
        totalBytes = Math.max(0L, totalBytes);
        files = files == null ? List.of() : List.copyOf(files);
        destinationId = destinationId == null ? "" : destinationId;
        expectedAdapter = expectedAdapter == null ? "" : expectedAdapter;
        dependencies = dependencies == null ? List.of() : List.copyOf(dependencies);
        warnings = warnings == null ? List.of() : List.copyOf(warnings);
        metadata = metadata == null ? Map.of() : Map.copyOf(metadata);
    }

    public boolean singleFile() {
        return files.size() == 1;
    }

    public boolean sharded() {
        return files.size() > 1 || files.stream().anyMatch(ArtifactFile::sharded);
    }

    public boolean hasDigests() {
        return files.stream().anyMatch(f -> !f.digest().isBlank());
    }

    public JsonObject verificationJson() {
        JsonObject v = new JsonObject();
        v.put("sha256", hasDigests());
        v.put("gguf", "gguf".equalsIgnoreCase(format));
        v.put("shards", sharded());
        v.put("file_count", files.size());
        return v;
    }

    public JsonObject toJson() {
        JsonObject o = new JsonObject();
        o.put("model_id", modelId);
        o.put("source", source);
        o.put("source_id", sourceId);
        o.put("revision", revision);
        o.put("architecture", architecture);
        o.put("format", format);
        o.put("quantization", quantization);
        o.put("total_bytes", totalBytes);
        o.put("file_count", files.size());
        o.put("destination_id", destinationId);
        o.put("expected_adapter", expectedAdapter);
        o.put("verification", verificationJson());
        JsonArray deps = new JsonArray();
        for (String dep : dependencies) {
            deps.add(dep);
        }
        o.put("dependencies", deps);
        JsonArray warn = new JsonArray();
        for (String w : warnings) {
            warn.add(w);
        }
        o.put("warnings", warn);
        JsonArray arr = new JsonArray();
        for (ArtifactFile file : files) {
            arr.add(file.toJson());
        }
        o.put("files", arr);
        JsonObject meta = new JsonObject();
        for (Map.Entry<String, String> e : new LinkedHashMap<>(metadata).entrySet()) {
            meta.put(e.getKey(), e.getValue());
        }
        o.put("metadata", meta);
        return o;
    }

    public static ArtifactManifest fromJson(JsonObject o) {
        if (o == null) {
            return null;
        }
        List<ArtifactFile> files = new ArrayList<>();
        JsonArray arr = o.getArray("files");
        if (arr != null) {
            for (int i = 0; i < arr.size(); i++) {
                JsonObject f = arr.getObject(i);
                if (f != null) {
                    files.add(ArtifactFile.fromJson(f));
                }
            }
        }
        List<String> deps = new ArrayList<>();
        JsonArray depArr = o.getArray("dependencies");
        if (depArr != null) {
            for (int i = 0; i < depArr.size(); i++) {
                deps.add(depArr.getString(i));
            }
        }
        List<String> warnings = new ArrayList<>();
        JsonArray warnArr = o.getArray("warnings");
        if (warnArr != null) {
            for (int i = 0; i < warnArr.size(); i++) {
                warnings.add(warnArr.getString(i));
            }
        }
        Map<String, String> meta = new LinkedHashMap<>();
        JsonObject metaObj = o.getObject("metadata");
        if (metaObj != null) {
            for (var e : metaObj.entries()) {
                meta.put(e.getKey(), e.getValue() == null ? "" : e.getValue().toString());
            }
        }
        return new ArtifactManifest(
                o.getString("model_id", o.getString("model", "")),
                o.getString("source", ""),
                o.getString("source_id", o.getString("repo", "")),
                o.getString("revision", "main"),
                o.getString("architecture", ""),
                o.getString("format", "gguf"),
                o.getString("quantization", o.getString("quant", "")),
                o.getLong("total_bytes", 0L),
                files,
                o.getString("destination_id", o.getString("requested_id", "")),
                o.getString("expected_adapter", ""),
                deps,
                warnings,
                meta);
    }

    public static String normalizeDigest(String digest) {
        if (digest == null) {
            return "";
        }
        String d = digest.strip();
        if (d.regionMatches(true, 0, "sha256:", 0, 7)) {
            d = d.substring(7);
        }
        return d.toLowerCase(Locale.ROOT);
    }

    public static String manifestJson(ArtifactManifest manifest) {
        return Json.write(manifest.toJson(), false);
    }
}
