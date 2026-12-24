package ai.enr.manager.download;

import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonNumber;
import ai.enr.core.json.JsonObject;
import ai.enr.core.json.JsonValue;
import ai.enr.manager.store.ModelStore;

import java.util.Locale;

/**
 * Logical, source-independent model acquisition request. Users provide a model
 * URI/name plus optional quantization/size/format/revision preferences; ENR
 * resolves the concrete files and destination. Destination directories are
 * always relative to the configured ENR workspace models root.
 */
public record ModelAcquisitionRequest(
        String source,
        String uri,
        String name,
        String format,
        String quantization,
        Long preferredSizeBytes,
        Long maxSizeBytes,
        String revision,
        String targetProvider,
        String targetDirectory,
        String architecture,
        boolean confirmed,
        String targetWorkspace,
        String overwritePolicy,
        String resumePolicy) {

    public static final String SOURCE_AUTO = "auto";
    public static final String SOURCE_HUGGINGFACE = "huggingface";
    public static final String SOURCE_DIRECT = "direct";
    public static final String SOURCE_LOCAL = "local";
    public static final String SOURCE_OLLAMA = "ollama";
    public static final String OVERWRITE_FAIL = "fail";
    public static final String OVERWRITE_REPLACE = "replace";
    public static final String RESUME_RESUME = "resume";
    public static final String RESUME_RESTART = "restart";

    /** Backward-compatible constructor using default fail/resume policies and no explicit workspace. */
    public ModelAcquisitionRequest(String source, String uri, String name, String format,
                                   String quantization, Long preferredSizeBytes, Long maxSizeBytes,
                                   String revision, String targetProvider, String targetDirectory,
                                   String architecture, boolean confirmed) {
        this(source, uri, name, format, quantization, preferredSizeBytes, maxSizeBytes, revision,
                targetProvider, targetDirectory, architecture, confirmed, "", OVERWRITE_FAIL,
                RESUME_RESUME);
    }

    public ModelAcquisitionRequest {
        source = normalizeSource(source, uri);
        uri = uri == null ? "" : uri.strip();
        name = name == null ? "" : name.strip();
        format = format == null || format.isBlank() ? "gguf" : format.strip().toLowerCase(Locale.ROOT);
        quantization = quantization == null ? "" : quantization.strip();
        revision = revision == null || revision.isBlank() ? "main" : revision.strip();
        targetProvider = normalizeProvider(targetProvider, source);
        targetDirectory = targetDirectory == null ? "" : targetDirectory.strip();
        architecture = architecture == null ? "" : architecture.strip();
        targetWorkspace = targetWorkspace == null ? "" : targetWorkspace.strip();
        overwritePolicy = normalizeOverwritePolicy(overwritePolicy);
        resumePolicy = normalizeResumePolicy(resumePolicy);
    }

    private static String normalizeOverwritePolicy(String policy) {
        String p = policy == null ? "" : policy.strip().toLowerCase(Locale.ROOT);
        if (p.isBlank() || p.equals("fail") || p.equals("refuse") || p.equals("error")) {
            return OVERWRITE_FAIL;
        }
        if (p.equals("replace") || p.equals("overwrite") || p.equals("force")) {
            return OVERWRITE_REPLACE;
        }
        throw new IllegalArgumentException("Unsupported overwritePolicy '" + policy
                + "' (expected fail or replace)");
    }

    private static String normalizeResumePolicy(String policy) {
        String p = policy == null ? "" : policy.strip().toLowerCase(Locale.ROOT);
        if (p.isBlank() || p.equals("resume") || p.equals("continue")) {
            return RESUME_RESUME;
        }
        if (p.equals("restart") || p.equals("fresh") || p.equals("restart-from-scratch")) {
            return RESUME_RESTART;
        }
        throw new IllegalArgumentException("Unsupported resumePolicy '" + policy
                + "' (expected resume or restart)");
    }

    public static String normalizeSource(String source, String uri) {
        String s = source == null ? "" : source.strip().toLowerCase(Locale.ROOT);
        if (s.equals("hf") || s.equals("huggingface") || s.equals("huggingface_hub")
                || s.equals("hf.co")) {
            return SOURCE_HUGGINGFACE;
        }
        if (s.equals("direct") || s.equals("url") || s.equals("http") || s.equals("https")) {
            return SOURCE_DIRECT;
        }
        if (s.equals("local") || s.equals("file") || s.equals("path")) {
            return SOURCE_LOCAL;
        }
        if (s.equals("ollama") || s.equals("ollama_registry")) {
            return SOURCE_OLLAMA;
        }
        if (!s.isBlank() && !s.equals(SOURCE_AUTO)) {
            throw new IllegalArgumentException("Unsupported model source '" + source
                    + "' (expected huggingface, direct, local or ollama)");
        }
        String u = uri == null ? "" : uri.strip();
        String lower = u.toLowerCase(Locale.ROOT);
        if (lower.startsWith("ollama:") || lower.matches("^[a-z0-9._-]+:[a-z0-9._-]+$")
                && !lower.contains("/") && !lower.startsWith("http")) {
            return SOURCE_OLLAMA;
        }
        if (lower.startsWith("http://") || lower.startsWith("https://")) {
            if (lower.contains("huggingface.co/") || lower.contains("hf.co/")) {
                return SOURCE_HUGGINGFACE;
            }
            return SOURCE_DIRECT;
        }
        if (lower.startsWith("hf:") || lower.startsWith("hf.co/")
                || lower.startsWith("huggingface.co/")) {
            return SOURCE_HUGGINGFACE;
        }
        if (u.matches("^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(:[^/]+)?$")) {
            return SOURCE_HUGGINGFACE;
        }
        if (u.startsWith("/") || u.startsWith("./") || u.startsWith("~/")
                || u.startsWith("file:")) {
            return SOURCE_LOCAL;
        }
        return SOURCE_AUTO;
    }

    private static String normalizeProvider(String provider, String source) {
        String p = provider == null ? "" : provider.strip().toLowerCase(Locale.ROOT);
        if (p.isBlank() || p.equals("auto")) {
            return SOURCE_OLLAMA.equals(source) ? "ollama" : "enr";
        }
        if (p.equals("enr") || p.equals("enr-native") || p.equals("enr_native")
                || p.equals("native")) {
            return "enr";
        }
        if (p.equals("ollama")) {
            return "ollama";
        }
        throw new IllegalArgumentException("Unsupported targetProvider '" + provider
                + "' (expected enr or ollama)");
    }

    public boolean targetEnr() {
        return "enr".equals(targetProvider);
    }

    public boolean targetOllama() {
        return "ollama".equals(targetProvider);
    }

    /** Logical destination id under config.modelsDir(); never an absolute path. */
    public String destinationId() {
        if (!name.isBlank()) {
            return validateLogicalName(name, "name");
        }
        if (!targetDirectory.isBlank()) {
            String td = targetDirectory.replace('\\', '/');
            if (td.startsWith("/") || td.matches("^[A-Za-z]:.*") || td.contains("..")) {
                throw new IllegalArgumentException(
                        "Invalid targetDirectory '" + targetDirectory
                                + "': destination must be a relative name under the ENR workspace models root");
            }
            while (td.startsWith("./")) {
                td = td.substring(2);
            }
            if (td.startsWith("models/")) {
                td = td.substring("models/".length());
            }
            if (td.isBlank() || td.contains("/")) {
                throw new IllegalArgumentException("Invalid targetDirectory '" + targetDirectory
                        + "': expected 'models/<model-name>' or '<model-name>'");
            }
            return validateLogicalName(td, "targetDirectory");
        }
        return "";
    }

    private static String validateLogicalName(String value, String field) {
        String v = value == null ? "" : value.strip();
        if (v.isBlank() || v.equals(".") || v.equals("..") || v.contains("/") || v.contains("\\")
                || v.contains("..")) {
            throw new IllegalArgumentException("Invalid model " + field + " '" + value + "'");
        }
        String sanitized = ModelStore.sanitizeId(v);
        if (sanitized.isBlank() || sanitized.equals(".") || sanitized.equals("..")) {
            throw new IllegalArgumentException("Invalid model " + field + " '" + value + "'");
        }
        return sanitized;
    }

    public JsonObject toJson() {
        JsonObject o = new JsonObject();
        o.put("source", source);
        o.put("uri", uri);
        o.put("name", name);
        o.put("format", format);
        o.put("quantization", quantization);
        if (preferredSizeBytes != null) {
            o.put("preferredSizeBytes", preferredSizeBytes);
        }
        if (maxSizeBytes != null) {
            o.put("maxSizeBytes", maxSizeBytes);
        }
        o.put("revision", revision);
        o.put("targetProvider", targetProvider);
        o.put("targetDirectory", targetDirectory);
        o.put("architecture", architecture);
        o.put("confirmed", confirmed);
        o.put("targetWorkspace", targetWorkspace);
        o.put("overwritePolicy", overwritePolicy);
        o.put("resumePolicy", resumePolicy);
        return o;
    }

    public static ModelAcquisitionRequest fromJson(JsonObject o) {
        if (o == null) {
            throw new IllegalArgumentException("Acquisition request body is required");
        }
        String uri = firstString(o, "uri", "sourceUri", "source_uri", "sourceURI",
                "model", "repository", "repo", "ref", "name");
        String source = firstString(o, "source", "sourceType", "source_type");
        String name = firstString(o, "name", "modelName", "model_name", "targetName",
                "target_name");
        String format = firstString(o, "format", "requestedFormat", "requested_format");
        String quant = firstString(o, "quantization", "quant", "quantisation",
                "requestedQuantization", "requested_quantization");
        if (quant.isBlank()) {
            quant = firstString(o, "requestedVariant", "requested_variant", "variant");
        }
        Long preferred = parseSizeBytes(o, "preferredSizeBytes", "preferred_size_bytes",
                "preferredSize", "preferred_size", "requestedSize", "requested_size");
        Long max = parseSizeBytes(o, "maxSizeBytes", "max_size_bytes", "maxSize", "max_size");
        String revision = firstString(o, "revision", "rev", "version");
        String targetProvider = firstString(o, "targetProvider", "target_provider", "provider");
        String targetDirectory = firstString(o, "targetDirectory", "target_directory");
        String targetWorkspace = firstString(o, "targetWorkspace", "target_workspace",
                "workspace");
        String overwritePolicy = firstString(o, "overwritePolicy", "overwrite_policy");
        String resumePolicy = firstString(o, "resumePolicy", "resume_policy");
        String architecture = firstString(o, "architecture", "family");
        boolean confirmed = o.getBoolean("confirmed", false);
        return new ModelAcquisitionRequest(source, uri == null ? "" : uri, name == null ? "" : name,
                format, quant, preferred, max, revision, targetProvider, targetDirectory,
                architecture, confirmed, targetWorkspace, overwritePolicy, resumePolicy);
    }

    private static String firstString(JsonObject o, String... keys) {
        for (String key : keys) {
            String v = o.getString(key, "");
            if (v != null && !v.isBlank()) {
                return v.strip();
            }
        }
        return "";
    }

    private static Long parseSizeBytes(JsonObject o, String... keys) {
        for (String key : keys) {
            JsonValue v = o.get(key);
            if (v == null) {
                continue;
            }
            if (v instanceof JsonNumber n) {
                long bytes = n.asLong();
                if (bytes < 0) {
                    throw new IllegalArgumentException("Size must not be negative: " + key);
                }
                return bytes;
            }
            String s = v instanceof ai.enr.core.json.JsonString str ? str.value() : v.toString();
            if (s == null || s.isBlank()) {
                continue;
            }
            return parseSize(s);
        }
        return null;
    }

    /** Parses "35GB", "35 GiB", "512MB", "1024" (bytes). Binary (1024) units. */
    public static long parseSize(String value) {
        String s = value == null ? "" : value.strip().replace("_", "");
        if (s.isBlank()) {
            throw new IllegalArgumentException("Size value must not be blank");
        }
        java.util.regex.Matcher m = java.util.regex.Pattern
                .compile("(?i)^([0-9]+(?:\\.[0-9]+)?)\\s*(B|KB|KIB|MB|MIB|GB|GIB|TB|TIB)?$")
                .matcher(s);
        if (!m.matches()) {
            throw new IllegalArgumentException("Invalid size value '" + value
                    + "' (examples: 35GB, 512MB, 1073741824)");
        }
        double n = Double.parseDouble(m.group(1));
        String unit = m.group(2) == null ? "B" : m.group(2).toUpperCase(Locale.ROOT);
        long factor = switch (unit) {
            case "B" -> 1L;
            case "KB", "KIB" -> 1024L;
            case "MB", "MIB" -> 1024L * 1024L;
            case "GB", "GIB" -> 1024L * 1024L * 1024L;
            case "TB", "TIB" -> 1024L * 1024L * 1024L * 1024L;
            default -> 1L;
        };
        double result = n * factor;
        if (result < 0 || result > Long.MAX_VALUE) {
            throw new IllegalArgumentException("Size out of range: " + value);
        }
        return (long) result;
    }
}
