package ai.enr.manager.download;

import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.inference.arch.ArchitectureRegistry;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.catalog.Catalogs;
import ai.enr.manager.logs.LogBuffer;
import ai.enr.manager.store.GgufInspector;
import ai.enr.manager.store.ModelStore;

import java.io.IOException;
import java.net.URI;
import java.net.URLDecoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Source-independent model artifact resolution. Parses a logical
 * {@link ModelAcquisitionRequest}, discovers Hugging Face / direct / local
 * artifacts, selects a complete variant (single file or every shard of a
 * sharded quantization), validates shard numbering and produces a complete
 * {@link ArtifactManifest} without downloading model bytes.
 */
public final class ModelArtifactResolver {

    private static final Pattern SHARD_SUFFIX =
            Pattern.compile("-([0-9]{5})-of-([0-9]{5})\\.gguf$", Pattern.CASE_INSENSITIVE);
    private static final Set<String> SUPPORTED_FORMATS = Set.of("gguf", "evo");

    /** Result of discovery: either a resolved manifest or a required selection. */
    public record DiscoveryResult(ArtifactManifest resolved, List<ArtifactManifest> variants,
                                  boolean requiresSelection, String reason, List<String> warnings) {
        public JsonObject toJson() {
            JsonObject o = new JsonObject();
            o.put("requires_selection", requiresSelection);
            if (reason != null && !reason.isBlank()) {
                o.put("reason", reason);
            }
            if (resolved != null) {
                o.put("resolved", previewJson(resolved));
            }
            JsonArray arr = new JsonArray();
            for (ArtifactManifest m : variants) {
                arr.add(previewJson(m));
            }
            o.put("variants", arr);
            JsonArray warn = new JsonArray();
            for (String w : warnings) {
                warn.add(w);
            }
            o.put("warnings", warn);
            return o;
        }
    }

    /** Selection is required because more than one valid variant exists. */
    public static final class VariantSelectionException extends IOException {
        private final List<ArtifactManifest> variants;

        public VariantSelectionException(String message, List<ArtifactManifest> variants) {
            super(message);
            this.variants = variants == null ? List.of() : List.copyOf(variants);
        }

        public List<ArtifactManifest> variants() {
            return variants;
        }
    }

    /** A requested format is recognized but not implemented in ENR native acquisition. */
    public static final class UnsupportedFormatException extends IOException {
        public UnsupportedFormatException(String message) {
            super(message);
        }
    }

    private final EnrConfig config;
    private final Catalogs catalogs;
    private final LogBuffer log;
    private final HttpClient http;

    public ModelArtifactResolver(EnrConfig config, Catalogs catalogs, LogBuffer log) {
        this.config = config;
        this.catalogs = catalogs;
        this.log = log;
        this.http = HttpClient.newBuilder()
                .connectTimeout(Duration.ofSeconds(15))
                .followRedirects(HttpClient.Redirect.ALWAYS)
                .build();
    }

    public DiscoveryResult discover(ModelAcquisitionRequest request) throws IOException {
        if (request == null) {
            throw new IllegalArgumentException("Acquisition request is required");
        }
        if (request.uri().isBlank()) {
            throw new IllegalArgumentException("Missing model 'uri'");
        }
        validateFormat(request.format());
        validateTargetWorkspace(request);
        return switch (request.source()) {
            case ModelAcquisitionRequest.SOURCE_HUGGINGFACE -> discoverHuggingFace(request);
            case ModelAcquisitionRequest.SOURCE_DIRECT -> discoverDirect(request);
            case ModelAcquisitionRequest.SOURCE_LOCAL -> discoverLocal(request);
            case ModelAcquisitionRequest.SOURCE_OLLAMA -> throw new IOException(
                    "Ollama models are resolved by the Ollama provider, not the ENR native resolver");
            default -> throw new IllegalArgumentException("Unsupported model source: "
                    + request.source());
        };
    }

    private void validateTargetWorkspace(ModelAcquisitionRequest request) {
        String value = request.targetWorkspace();
        if (value == null || value.isBlank()) {
            return;
        }
        Path configuredRoot = config.modelsDir().toAbsolutePath().normalize();
        Path workspaceRoot = configuredRoot.getParent() == null ? configuredRoot : configuredRoot.getParent();
        String normalized = value.replace('\\', '/');
        if (normalized.startsWith("~/")) {
            normalized = Path.of(System.getProperty("user.home"))
                    .resolve(normalized.substring(2)).toAbsolutePath().normalize().toString();
        }
        if (!normalized.startsWith("/") && !normalized.matches("^[A-Za-z]:.*")) {
            if (normalized.contains("..")) {
                throw new IllegalArgumentException("Invalid targetWorkspace '" + value + "'");
            }
            while (normalized.startsWith("./")) {
                normalized = normalized.substring(2);
            }
            String configuredName = configuredRoot.getFileName() == null ? ""
                    : configuredRoot.getFileName().toString();
            if (normalized.isBlank() || normalized.equals(".") || normalized.equals("models")
                    || normalized.equals(configuredName)
                    || normalized.equals(workspaceRoot.getFileName() == null ? ""
                            : workspaceRoot.getFileName().toString())) {
                return;
            }
            throw new IllegalArgumentException("targetWorkspace '" + value
                    + "' is not the configured ENR workspace models root (" + configuredRoot + ")");
        }
        Path supplied;
        try {
            supplied = Path.of(normalized).toAbsolutePath().normalize();
        } catch (RuntimeException e) {
            throw new IllegalArgumentException("Invalid targetWorkspace '" + value + "': "
                    + e.getMessage(), e);
        }
        if (supplied.equals(configuredRoot) || supplied.equals(workspaceRoot)
                || supplied.equals(config.dataDir().toAbsolutePath().normalize())) {
            return;
        }
        throw new IllegalArgumentException("targetWorkspace '" + value
                + "' is outside the configured ENR workspace (" + configuredRoot + ")");
    }

    private static Map<String, String> requestMetadata(ModelAcquisitionRequest request,
                                                       Map<String, String> base) {
        Map<String, String> meta = base == null ? new LinkedHashMap<>() : new LinkedHashMap<>(base);
        meta.put("overwrite_policy", request.overwritePolicy());
        meta.put("resume_policy", request.resumePolicy());
        if (request.targetWorkspace() != null && !request.targetWorkspace().isBlank()) {
            meta.put("target_workspace", request.targetWorkspace());
        }
        return meta;
    }

    public ArtifactManifest resolve(ModelAcquisitionRequest request) throws IOException {
        DiscoveryResult result = discover(request);
        if (result.requiresSelection() || result.resolved() == null) {
            String reason = result.reason() == null || result.reason().isBlank()
                    ? "Multiple model variants are available; specify quantization, preferredSize or maxSize"
                    : result.reason();
            throw new VariantSelectionException(reason, result.variants());
        }
        return result.resolved();
    }

    /** Preview object shown before download (complete size, file count, destination, adapter). */
    public static JsonObject previewJson(ArtifactManifest m) {
        JsonObject o = new JsonObject();
        o.put("model_id", m.modelId());
        o.put("destination_id", m.destinationId());
        o.put("source", m.source());
        o.put("source_id", m.sourceId());
        o.put("revision", m.revision());
        o.put("architecture", m.architecture());
        o.put("format", m.format());
        o.put("quantization", m.quantization());
        o.put("file_count", m.files().size());
        o.put("total_bytes", m.totalBytes());
        o.put("total_size", humanBytes(m.totalBytes()));
        o.put("sharded", m.sharded());
        o.put("expected_adapter", m.expectedAdapter());
        o.put("verification", m.verificationJson());
        JsonArray files = new JsonArray();
        for (ArtifactManifest.ArtifactFile f : m.files()) {
            JsonObject fo = new JsonObject();
            fo.put("file_name", f.fileName());
            fo.put("source_path", f.sourcePath());
            fo.put("url", f.url());
            fo.put("digest", f.digest());
            fo.put("size_bytes", f.sizeBytes());
            fo.put("index", f.index());
            fo.put("shard_index", f.shardIndex());
            fo.put("shard_count", f.shardCount());
            files.add(fo);
        }
        o.put("files", files);
        JsonArray warn = new JsonArray();
        for (String w : m.warnings()) {
            warn.add(w);
        }
        o.put("warnings", warn);
        return o;
    }

    // ------------------------------------------------------------ Hugging Face

    private DiscoveryResult discoverHuggingFace(ModelAcquisitionRequest request) throws IOException {
        String repo;
        String uri = request.uri().strip();
        String quant = request.quantization();
        String explicitPath = "";
        if (uri.regionMatches(true, 0, "hf:", 0, 3)) {
            uri = uri.substring(3).strip();
        } else if (uri.regionMatches(true, 0, "hf.co/", 0, 6)) {
            uri = uri.substring(6);
        } else if (uri.regionMatches(true, 0, "huggingface.co/", 0, 15)) {
            uri = uri.substring(15);
        } else if (uri.startsWith("http://") || uri.startsWith("https://")) {
            URI u = URI.create(uri);
            String p = u.getPath() == null ? "" : u.getPath();
            if (p.startsWith("/")) {
                p = p.substring(1);
            }
            // Accept huggingface.co/OWNER/REPO and /OWNER/REPO/resolve/... not
            // confused with direct model hosts.
            uri = p;
        }
        int colon = uri.lastIndexOf(':');
        if (colon > 0 && uri.indexOf('/', colon) < 0) {
            if (quant.isBlank()) {
                quant = uri.substring(colon + 1).strip();
            }
            uri = uri.substring(0, colon);
        }
        String[] parts = uri.split("/");
        if (parts.length < 2) {
            throw new IllegalArgumentException("Invalid Hugging Face repository URI '" + request.uri()
                    + "'; expected OWNER/REPO");
        }
        repo = parts[0] + "/" + parts[1];
        if (parts.length > 2) {
            explicitPath = String.join("/", java.util.Arrays.copyOfRange(parts, 2, parts.length));
        }
        String revision = request.revision();
        ModelAcquisitionRequest effective = request;
        if (!quant.isBlank() && !quant.equals(request.quantization())) {
            // Quantization embedded in the logical URI (repo:quant) participates
            // in variant selection exactly like the explicit quantization field.
            effective = new ModelAcquisitionRequest(request.source(), request.uri(),
                    request.name(), request.format(), quant, request.preferredSizeBytes(),
                    request.maxSizeBytes(), request.revision(), request.targetProvider(),
                    request.targetDirectory(), request.architecture(), request.confirmed(),
                    request.targetWorkspace(), request.overwritePolicy(), request.resumePolicy());
        }
        List<Catalogs.GgufShardSet> sets = catalogs.discoverHuggingFaceShards(repo, revision);
        if (sets.isEmpty()) {
            throw new UnsupportedFormatException("Hugging Face repository '" + repo
                    + "' contains no GGUF files; ENR native acquisition currently supports "
                    + "GGUF (single/shards) and EVO; Safetensors download/loading is not implemented");
        }
        final String requestedPath = explicitPath;
        List<ArtifactManifest> manifests = new ArrayList<>();
        for (Catalogs.GgufShardSet set : sets) {
            if (!requestedPath.isBlank()) {
                boolean contains = false;
                for (Catalogs.GgufVariant shard : set.shards()) {
                    if (requestedPath.equals(shard.path())
                            || requestedPath.equals(fileNameOf(shard.path()))) {
                        contains = true;
                        break;
                    }
                }
                if (!contains) {
                    continue;
                }
            }
            manifests.add(manifestFromShardSet(effective, repo, revision, quant, set));
        }
        if (manifests.isEmpty()) {
            throw new IOException("File '" + explicitPath + "' was not found as a GGUF artifact in "
                    + "Hugging Face repository '" + repo + "'");
        }
        return select(effective, manifests, "Hugging Face repository '" + repo + "'");
    }

    private ArtifactManifest manifestFromShardSet(ModelAcquisitionRequest request, String repo,
                                                  String revision, String requestedQuant,
                                                  Catalogs.GgufShardSet set) throws IOException {
        String quant = set.quant();
        if (quant == null || quant.isBlank()) {
            quant = requestedQuant == null ? "" : requestedQuant;
        }
        List<ArtifactManifest.ArtifactFile> files = new ArrayList<>(set.shardCount());
        Set<String> names = new LinkedHashSet<>();
        long total = 0;
        for (int i = 0; i < set.shards().size(); i++) {
            Catalogs.GgufVariant v = set.shards().get(i);
            String fileName = safeFileName(fileNameOf(v.path()));
            if (!names.add(fileName)) {
                throw new IOException("Duplicate shard file name '" + fileName
                        + "' in Hugging Face artifact '" + repo + "'");
            }
            int shardIndex = 1;
            int shardCount = 1;
            Matcher m = SHARD_SUFFIX.matcher(v.path());
            if (m.find()) {
                shardIndex = Integer.parseInt(m.group(1));
                shardCount = Integer.parseInt(m.group(2));
            }
            if (shardCount > 1 && shardCount != set.shardCount()) {
                throw new IOException("Inconsistent shard count for '" + repo + "': shard says "
                        + shardCount + ", discovered " + set.shardCount());
            }
            String digest = ArtifactManifest.normalizeDigest(v.digest());
            String url = catalogs.downloadUrl(repo, revision, v.path());
            files.add(new ArtifactManifest.ArtifactFile(fileName, "", url, digest,
                    v.sizeBytes(), i + 1, shardIndex, shardCount));
            total += Math.max(0L, v.sizeBytes());
        }
        List<String> warnings = new ArrayList<>();
        if (!request.architecture().isBlank()) {
            warnings.add("Architecture constraint '" + request.architecture()
                    + "' will be validated after download");
        }
        if (!request.targetProvider().equals("enr")) {
            warnings.add("Resolved artifact is for ENR native target");
        }
        if (files.stream().anyMatch(f -> f.digest().isBlank())) {
            warnings.add("Some files have no source digest; computed SHA-256 will be recorded after download");
        }
        if (total <= 0) {
            warnings.add("Source reported zero total size; size will be checked against HTTP responses");
        }
        String destination = request.destinationId();
        if (destination.isBlank()) {
            destination = derivedDestinationId(repo, quant);
        }
        String expectedAdapter = expectedAdapter(request.architecture());
        Map<String, String> meta = new LinkedHashMap<>();
        meta.put("repo", repo);
        meta.put("revision", revision);
        meta.put("selected_quantization", quant);
        meta.put("file_count", String.valueOf(files.size()));
        meta.put("sharded", String.valueOf(files.size() > 1));
        meta.put("source_identity", "hf:" + repo + (quant.isBlank() ? "" : ":" + quant));
        return new ArtifactManifest(
                destination,
                ModelAcquisitionRequest.SOURCE_HUGGINGFACE,
                repo,
                revision,
                request.architecture(),
                "gguf",
                quant,
                total,
                files,
                destination,
                expectedAdapter,
                List.of("huggingface:" + repo + "@" + revision),
                warnings,
                requestMetadata(request, meta));
    }

    // ------------------------------------------------------------ direct URL

    private DiscoveryResult discoverDirect(ModelAcquisitionRequest request) throws IOException {
        URI uri;
        try {
            uri = URI.create(request.uri());
        } catch (RuntimeException e) {
            throw new IllegalArgumentException("Invalid direct model URL: " + request.uri(), e);
        }
        String scheme = uri.getScheme() == null ? "" : uri.getScheme().toLowerCase(Locale.ROOT);
        if (!scheme.equals("http") && !scheme.equals("https")) {
            throw new IllegalArgumentException("Direct model source requires http/https URL: "
                    + request.uri());
        }
        if (uri.getHost() == null || uri.getHost().isBlank()) {
            throw new IllegalArgumentException("Invalid direct model URL (missing host): "
                    + request.uri());
        }
        String rawPath = uri.getPath() == null ? "" : uri.getPath();
        String fileName = safeFileName(fileNameOf(rawPath));
        if (fileName.isBlank() || fileName.equals(".") || fileName.equals("..")) {
            throw new IllegalArgumentException("Cannot derive a safe file name from URL: "
                    + request.uri());
        }
        String format = request.format().isBlank() ? formatOfName(fileName) : request.format();
        validateFormat(format);
        long size = probeContentLength(uri.toString());
        List<String> warnings = new ArrayList<>();
        if (size <= 0) {
            warnings.add("Direct URL did not report Content-Length during discovery");
        }
        warnings.add("No source digest supplied; verification will record computed SHA-256 after download");
        if (request.preferredSizeBytes() != null || request.maxSizeBytes() != null) {
            warnings.add("Direct URL size selection is not applicable; preferred/max size will be "
                    + "validated against the final artifact size");
        }
        if (!request.architecture().isBlank()) {
            warnings.add("Architecture constraint '" + request.architecture()
                    + "' will be validated after download");
        }
        String destination = request.destinationId();
        if (destination.isBlank()) {
            destination = ModelStore.sanitizeId(idFromFileName(fileName));
        }
        ArtifactManifest.ArtifactFile file = new ArtifactManifest.ArtifactFile(
                fileName, "", uri.toString(),
                "", size, 1, 1, 1);
        Map<String, String> meta = new LinkedHashMap<>();
        meta.put("url", uri.toString());
        meta.put("file_count", "1");
        meta.put("sharded", "false");
        ArtifactManifest manifest = new ArtifactManifest(
                destination,
                ModelAcquisitionRequest.SOURCE_DIRECT,
                uri.toString(),
                request.revision(),
                request.architecture(),
                format,
                request.quantization(),
                Math.max(0L, size),
                List.of(file),
                destination,
                expectedAdapter(request.architecture()),
                List.of("url:" + uri),
                warnings,
                requestMetadata(request, meta));
        return new DiscoveryResult(manifest, List.of(manifest), false, "", warnings);
    }

    // ------------------------------------------------------------ local path/directory

    private DiscoveryResult discoverLocal(ModelAcquisitionRequest request) throws IOException {
        String raw = request.uri().strip();
        Path path;
        try {
            if (raw.startsWith("file:")) {
                path = Path.of(URI.create(raw));
            } else if (raw.startsWith("~/")) {
                path = Path.of(System.getProperty("user.home")).resolve(raw.substring(2));
            } else {
                path = Path.of(raw);
            }
        } catch (RuntimeException e) {
            throw new IllegalArgumentException("Invalid local model path: " + raw, e);
        }
        path = path.toAbsolutePath().normalize();
        if (!Files.exists(path)) {
            throw new IOException("Local model source does not exist: " + path);
        }
        List<Path> all = new ArrayList<>();
        if (Files.isRegularFile(path)) {
            all.add(path);
        } else if (Files.isDirectory(path)) {
            try (var stream = Files.list(path)) {
                stream.filter(Files::isRegularFile)
                        .filter(p -> {
                            String n = p.getFileName().toString().toLowerCase(Locale.ROOT);
                            return n.endsWith(".gguf") || n.endsWith(".evo");
                        })
                        .sorted()
                        .forEach(all::add);
            }
            if (all.isEmpty()) {
                throw new UnsupportedFormatException("Local directory '" + path
                        + "' contains no GGUF/EVO files; other formats are not implemented");
            }
        } else {
            throw new IOException("Local model source is not a regular file or directory: " + path);
        }
        String format = request.format().isBlank()
                ? formatOfName(all.get(0).getFileName().toString()) : request.format();
        validateFormat(format);
        if (!"gguf".equals(format)) {
            if (all.size() != 1) {
                throw new IOException("Local format '" + format + "' supports a single file only");
            }
            return singleLocalManifest(request, all.get(0), format);
        }
        List<ArtifactManifest> manifests = groupLocalGguf(request, all, format);
        return select(request, manifests, "Local source '" + path + "'");
    }

    private DiscoveryResult singleLocalManifest(ModelAcquisitionRequest request, Path file,
                                                String format) throws IOException {
        String fileName = safeFileName(file.getFileName().toString());
        long size = Files.size(file);
        String destination = request.destinationId().isBlank()
                ? ModelStore.sanitizeId(idFromFileName(fileName)) : request.destinationId();
        List<String> warnings = List.of("Local source files are copied into the ENR workspace models root");
        ArtifactManifest manifest = new ArtifactManifest(
                destination,
                ModelAcquisitionRequest.SOURCE_LOCAL,
                file.toString(),
                request.revision(),
                request.architecture(),
                format,
                request.quantization(),
                size,
                List.of(new ArtifactManifest.ArtifactFile(fileName, file.toString(), "",
                        "", size, 1, 1, 1)),
                destination,
                expectedAdapter(request.architecture()),
                List.of("local:" + file),
                warnings,
                requestMetadata(request, Map.of("local_path", file.toString(),
                        "file_count", "1", "sharded", "false")));
        return new DiscoveryResult(manifest, List.of(manifest), false, "", warnings);
    }

    private List<ArtifactManifest> groupLocalGguf(ModelAcquisitionRequest request, List<Path> paths,
                                                   String format) throws IOException {
        Map<String, Map<Integer, Path>> sharded = new LinkedHashMap<>();
        Map<String, Integer> totals = new LinkedHashMap<>();
        Map<String, Path> singles = new LinkedHashMap<>();
        for (Path p : paths) {
            String name = p.getFileName().toString();
            Matcher m = SHARD_SUFFIX.matcher(name);
            if (m.find()) {
                String prefix = name.substring(0, m.start());
                int no = Integer.parseInt(m.group(1));
                int total = Integer.parseInt(m.group(2));
                if (total < 1 || no < 1 || no > total) {
                    throw new IOException("Invalid shard index in local file: " + name);
                }
                Integer prev = totals.putIfAbsent(prefix, total);
                if (prev != null && prev != total) {
                    throw new IOException("Inconsistent local shard count for '" + prefix + "'");
                }
                Map<Integer, Path> map = sharded.computeIfAbsent(prefix, k -> new LinkedHashMap<>());
                if (map.putIfAbsent(no, p) != null) {
                    throw new IOException("Duplicate local shard number " + no + " for '" + prefix + "'");
                }
            } else {
                singles.put(name, p);
            }
        }
        List<ArtifactManifest> manifests = new ArrayList<>();
        for (Map.Entry<String, Map<Integer, Path>> e : sharded.entrySet()) {
            int total = totals.getOrDefault(e.getKey(), 0);
            List<Path> ordered = new ArrayList<>();
            for (int i = 1; i <= total; i++) {
                Path p = e.getValue().get(i);
                if (p == null) {
                    throw new IOException("Missing local shard " + i + " of " + total
                            + " for '" + e.getKey() + "'");
                }
                ordered.add(p);
            }
            manifests.add(localManifest(request, ordered, format));
        }
        for (Path p : singles.values()) {
            manifests.add(localManifest(request, List.of(p), format));
        }
        return manifests;
    }

    private ArtifactManifest localManifest(ModelAcquisitionRequest request, List<Path> paths,
                                           String format) throws IOException {
        List<ArtifactManifest.ArtifactFile> files = new ArrayList<>();
        long total = 0;
        Set<String> names = new LinkedHashSet<>();
        for (int i = 0; i < paths.size(); i++) {
            Path p = paths.get(i);
            String name = safeFileName(p.getFileName().toString());
            if (!names.add(name)) {
                throw new IOException("Duplicate local artifact file name: " + name);
            }
            int shardIndex = 1;
            int shardCount = 1;
            Matcher m = SHARD_SUFFIX.matcher(name);
            if (m.find()) {
                shardIndex = Integer.parseInt(m.group(1));
                shardCount = Integer.parseInt(m.group(2));
            }
            long size = Files.size(p);
            total += size;
            files.add(new ArtifactManifest.ArtifactFile(name, p.toString(), "", "", size,
                    i + 1, shardIndex, shardCount));
        }
        String architecture = request.architecture();
        String expectedAdapter = expectedAdapter(architecture);
        List<String> warnings = new ArrayList<>();
        warnings.add("Local source files are copied into the ENR workspace models root");
        if (architecture.isBlank()) {
            try {
                JsonObject meta = GgufInspector.inspect(paths.get(0));
                if (meta != null) {
                    architecture = meta.getString("architecture", "");
                    expectedAdapter = expectedAdapter(architecture);
                }
            } catch (IOException e) {
                warnings.add("Local GGUF header inspection deferred: " + e.getMessage());
            }
        }
        String quant = request.quantization();
        if (quant.isBlank()) {
            quant = Catalogs.extractQuant(paths.get(0).getFileName().toString());
            if (quant.equals(idFromFileName(paths.get(0).getFileName().toString()))) {
                quant = "";
            }
        }
        String destination = request.destinationId();
        if (destination.isBlank()) {
            Path first = paths.get(0);
            String base = Files.isDirectory(first.getParent()) && paths.size() == 1
                    ? first.getFileName().toString() : first.getParent().getFileName().toString();
            String derived = ModelStore.sanitizeId(idFromFileName(base));
            destination = quant.isBlank() ? derived : ModelStore.sanitizeId(derived + "-" + quant);
        }
        Map<String, String> meta = new LinkedHashMap<>();
        meta.put("local_path", paths.get(0).getParent() == null ? "" : paths.get(0).getParent().toString());
        meta.put("file_count", String.valueOf(files.size()));
        meta.put("sharded", String.valueOf(files.size() > 1));
        return new ArtifactManifest(
                destination,
                ModelAcquisitionRequest.SOURCE_LOCAL,
                paths.get(0).getParent() == null ? paths.get(0).toString()
                        : paths.get(0).getParent().toString(),
                request.revision(),
                architecture,
                format,
                quant,
                total,
                files,
                destination,
                expectedAdapter,
                List.of("local:" + paths.get(0).getParent()),
                warnings,
                requestMetadata(request, meta));
    }

    // ------------------------------------------------------------ selection

    private DiscoveryResult select(ModelAcquisitionRequest request, List<ArtifactManifest> all,
                                   String context) throws IOException {
        String quant = request.quantization() == null ? "" : request.quantization().strip();
        List<ArtifactManifest> quantMatches = new ArrayList<>();
        if (!quant.isBlank()) {
            // Prefer exact quantization tag matches (e.g. Q4_K_M vs UD-Q4_K_M).
            for (ArtifactManifest m : all) {
                if (m.quantization().equalsIgnoreCase(quant)) {
                    quantMatches.add(m);
                }
            }
            if (quantMatches.isEmpty()) {
                for (ArtifactManifest m : all) {
                    boolean match = Catalogs.matchesQuant(m.quantization(), quant);
                    if (!match) {
                        for (ArtifactManifest.ArtifactFile f : m.files()) {
                            if (Catalogs.matchesQuant(f.fileName(), quant)) {
                                match = true;
                                break;
                            }
                        }
                    }
                    if (match) {
                        quantMatches.add(m);
                    }
                }
            }
            if (quantMatches.isEmpty()) {
                throw new IOException("Quantization '" + quant + "' not found in " + context
                        + ". Available: " + describeVariants(all));
            }
            if (quantMatches.size() > 1) {
                throw new IOException("Quantization '" + quant + "' is ambiguous in " + context
                        + ": " + describeVariants(quantMatches));
            }
        }
        List<ArtifactManifest> candidates = quant.isBlank() ? new ArrayList<>(all) : quantMatches;
        List<String> warnings = new ArrayList<>();
        if (!quant.isBlank()) {
            ArtifactManifest chosen = candidates.get(0);
            if (request.maxSizeBytes() != null && chosen.totalBytes() > request.maxSizeBytes()) {
                List<ArtifactManifest> fitting = all.stream()
                        .filter(m -> m.totalBytes() > 0 && m.totalBytes() <= request.maxSizeBytes())
                        .sorted(Comparator.comparingLong(ArtifactManifest::totalBytes))
                        .toList();
                throw new IOException("Requested quantization '" + quant + "' requires "
                        + humanBytes(chosen.totalBytes()) + " (" + chosen.totalBytes()
                        + " bytes), which exceeds maxSize " + humanBytes(request.maxSizeBytes())
                        + ". Alternatives within budget: "
                        + (fitting.isEmpty() ? "none" : describeVariants(fitting)));
            }
            if (request.preferredSizeBytes() != null
                    && chosen.totalBytes() > 0
                    && Math.abs(chosen.totalBytes() - request.preferredSizeBytes())
                    > Math.max(1L << 30, request.preferredSizeBytes() / 5)) {
                warnings.add("Explicitly requested quantization size (" + humanBytes(chosen.totalBytes())
                        + ") differs from preferredSize " + humanBytes(request.preferredSizeBytes())
                        + "; explicit quantization was respected");
            }
            return new DiscoveryResult(chosen, all, false, "", mergeWarnings(chosen.warnings(), warnings));
        }
        Long max = request.maxSizeBytes();
        if (max != null) {
            candidates = candidates.stream()
                    .filter(m -> m.totalBytes() > 0 && m.totalBytes() <= max)
                    .sorted(Comparator.comparingLong(ArtifactManifest::totalBytes))
                    .toList();
            if (candidates.isEmpty()) {
                throw new IOException("No model variant in " + context + " fits maxSize "
                        + humanBytes(max) + ". Available: " + describeVariants(all));
            }
        }
        Long preferred = request.preferredSizeBytes();
        if (preferred != null) {
            List<ArtifactManifest> known = candidates.stream()
                    .filter(m -> m.totalBytes() > 0)
                    .toList();
            if (known.isEmpty()) {
                throw new IOException("Cannot apply preferredSize: artifact sizes are unknown for "
                        + context);
            }
            ArtifactManifest best = known.stream()
                    .min(Comparator.comparingLong(m -> Math.abs(m.totalBytes() - preferred)))
                    .orElseThrow();
            warnings.add("Selected variant '" + best.quantization() + "' (" + humanBytes(best.totalBytes())
                    + ") closest to preferredSize " + humanBytes(preferred));
            return new DiscoveryResult(best, all, false, "", mergeWarnings(best.warnings(), warnings));
        }
        if (max != null) {
            ArtifactManifest best = candidates.get(candidates.size() - 1);
            warnings.add("Selected largest variant within maxSize: '" + best.quantization() + "' ("
                    + humanBytes(best.totalBytes()) + ")");
            return new DiscoveryResult(best, all, false, "", mergeWarnings(best.warnings(), warnings));
        }
        if (all.size() == 1) {
            return new DiscoveryResult(all.get(0), all, false, "", all.get(0).warnings());
        }
        return new DiscoveryResult(null, all, true,
                context + " contains " + all.size() + " model variants ("
                        + describeVariants(all) + "); specify quantization, preferredSize or maxSize",
                List.of());
    }

    private static List<String> mergeWarnings(List<String> base, List<String> extra) {
        List<String> out = new ArrayList<>(base == null ? List.of() : base);
        if (extra != null) {
            for (String w : extra) {
                if (!out.contains(w)) {
                    out.add(w);
                }
            }
        }
        return out;
    }

    private static String describeVariants(List<ArtifactManifest> variants) {
        List<String> parts = new ArrayList<>();
        for (ArtifactManifest m : variants) {
            parts.add((m.quantization().isBlank() ? "unknown" : m.quantization())
                    + " (" + humanBytes(m.totalBytes()) + " / " + m.totalBytes() + " bytes, "
                    + m.files().size() + " file" + (m.files().size() == 1 ? "" : "s") + ")");
        }
        return String.join(", ", parts);
    }

    private String derivedDestinationId(String repo, String quant) {
        String base = repo.substring(repo.lastIndexOf('/') + 1);
        base = base.replaceAll("(?i)-gguf$", "");
        String id = quant == null || quant.isBlank() ? base : base + "-" + quant;
        return ModelStore.sanitizeId(id);
    }

    private static String expectedAdapter(String architecture) {
        if (architecture == null || architecture.isBlank()) {
            return "";
        }
        return ArchitectureRegistry.withBuiltins().find(architecture)
                .map(a -> a.id()).orElse("");
    }

    private static void validateFormat(String format) throws UnsupportedFormatException {
        String f = format == null ? "gguf" : format.strip().toLowerCase(Locale.ROOT);
        if (!SUPPORTED_FORMATS.contains(f)) {
            throw new UnsupportedFormatException("Model format '" + format
                    + "' is not implemented in ENR native acquisition; supported formats: GGUF "
                    + "(single and sharded) and EVO single-file");
        }
    }

    private static String formatOfName(String fileName) {
        String n = fileName == null ? "" : fileName.toLowerCase(Locale.ROOT);
        if (n.endsWith(".gguf")) {
            return "gguf";
        }
        if (n.endsWith(".evo")) {
            return "evo";
        }
        return "";
    }

    private static String fileNameOf(String path) throws IOException {
        if (path == null || path.isBlank()) {
            return "";
        }
        String clean = path;
        int query = clean.indexOf('?');
        if (query >= 0) {
            clean = clean.substring(0, query);
        }
        int slash = clean.lastIndexOf('/');
        String name = slash >= 0 ? clean.substring(slash + 1) : clean;
        try {
            name = URLDecoder.decode(name, StandardCharsets.UTF_8);
        } catch (IllegalArgumentException ignored) {
            // keep raw name
        }
        return name;
    }

    private static String safeFileName(String name) throws IOException {
        if (name == null || name.isBlank() || name.equals(".") || name.equals("..")
                || name.contains("/") || name.contains("\\") || name.contains("..")
                || !name.matches("[A-Za-z0-9._+: -]+")) {
            throw new IOException("Unsafe or invalid artifact file name: " + name);
        }
        return name;
    }

    private static String idFromFileName(String fileName) {
        int dot = fileName.lastIndexOf('.');
        return dot > 0 ? fileName.substring(0, dot) : fileName;
    }

    private long probeContentLength(String url) {
        try {
            HttpRequest.Builder b = HttpRequest.newBuilder()
                    .uri(URI.create(url))
                    .method("HEAD", HttpRequest.BodyPublishers.noBody())
                    .timeout(Duration.ofSeconds(20))
                    .header("User-Agent", "enr/2.6");
            if (!config.huggingFaceToken().isBlank()
                    && url.startsWith(config.huggingFaceApiUrl())) {
                b.header("Authorization", "Bearer " + config.huggingFaceToken());
            }
            HttpResponse<Void> r = http.send(b.build(), HttpResponse.BodyHandlers.discarding());
            if (r.statusCode() >= 200 && r.statusCode() < 300) {
                return r.headers().firstValueAsLong("Content-Length").orElse(0L);
            }
        } catch (Exception e) {
            if (log != null) {
                log.warn("downloads", "HEAD size probe failed for " + url + ": " + e.getMessage());
            }
        }
        return 0L;
    }

    static String humanBytes(long bytes) {
        if (bytes <= 0) {
            return "unknown size";
        }
        if (bytes < 1024) {
            return bytes + " B";
        }
        String[] units = {"KB", "MB", "GB", "TB"};
        double value = bytes;
        int unit = -1;
        while (value >= 1024 && unit < units.length - 1) {
            value /= 1024;
            unit++;
        }
        return String.format(Locale.ROOT, "%.1f %s", value, units[unit]);
    }
}
