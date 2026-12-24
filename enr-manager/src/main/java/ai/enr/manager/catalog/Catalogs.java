package ai.enr.manager.catalog;

import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.core.json.JsonValue;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.logs.LogBuffer;

import java.io.IOException;
import java.net.URI;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Model catalogs: search and download resolution for the Ollama Library
 * (registry.ollama.ai) and Hugging Face. Both base URLs are configurable so
 * tests and air-gapped deployments can point at private registries.
 */
public final class Catalogs implements AutoCloseable {

    public record CatalogModel(String id, String source, String description, long sizeBytes) {
    }

    /** A resolved, downloadable artifact with a verifiable digest. */
    public record ResolvedDownload(String name, String url, String digest, long sizeBytes) {
    }

    /** One GGUF file variant discovered inside a Hugging Face repository. */
    public record GgufVariant(String quant, String path, long sizeBytes, String digest) {
        public GgufVariant(String quant, String path, long sizeBytes) {
            this(quant, path, sizeBytes, "");
        }

        public GgufVariant {
            digest = digest == null ? "" : digest;
        }
    }

    /**
     * A complete sharded GGUF model: one quantization split across 1..N shards
     * (llama.cpp {@code -00001-of-000NN.gguf} convention). Single-file GGUFs are
     * represented as a one-shard set. Shards are ordered by shard index.
     */
    public record GgufShardSet(String quant, List<GgufVariant> shards, long totalBytes) {
        public int shardCount() {
            return shards.size();
        }

        public List<String> shardPaths() {
            List<String> paths = new ArrayList<>(shards.size());
            for (GgufVariant v : shards) {
                paths.add(v.path());
            }
            return paths;
        }
    }

    /** A resolved sharded download: one URL + digest + size per shard. */
    public record ResolvedShardedDownload(String repo, String quant,
                                          List<ResolvedDownload> shards, long totalBytes) {
        public int shardCount() {
            return shards.size();
        }
    }

    /**
     * Thrown when a repository reference resolves to more than one GGUF file and
     * the caller must choose one. Carries the available variants so the API/UI can
     * present an unambiguous selection instead of guessing a quantization.
     */
    public static final class SelectionRequiredException extends IOException {
        private final String repo;
        private final List<GgufVariant> variants;

        public SelectionRequiredException(String repo, List<GgufVariant> variants) {
            super(describe(repo, variants));
            this.repo = repo;
            this.variants = List.copyOf(variants);
        }

        private static String describe(String repo, List<GgufVariant> variants) {
            List<String> quants = new ArrayList<>();
            for (GgufVariant v : variants) {
                quants.add(v.quant());
            }
            return "Hugging Face repository '" + repo + "' contains " + variants.size()
                    + " GGUF files (" + String.join(", ", quants)
                    + "); select one with OWNER/REPO:QUANT or OWNER/REPO/FILE.gguf";
        }

        public String repo() {
            return repo;
        }

        public List<GgufVariant> variants() {
            return variants;
        }
    }

    public record SearchResult(List<CatalogModel> models, List<String> errors) {
    }

    private final EnrConfig config;
    private final LogBuffer log;
    private final HttpClient http;

    public Catalogs(EnrConfig config, LogBuffer log) {
        this(config, log, HttpClient.newBuilder()
                .connectTimeout(Duration.ofSeconds(15))
                .followRedirects(HttpClient.Redirect.ALWAYS)
                .build());
    }

    public Catalogs(EnrConfig config, LogBuffer log, HttpClient http) {
        this.config = config;
        this.log = log;
        this.http = http;
    }

    public SearchResult search(String query, int limit) {
        List<CatalogModel> models = new ArrayList<>();
        List<String> errors = new ArrayList<>();
        try {
            models.addAll(searchOllama(query, limit));
        } catch (Exception e) {
            errors.add("Ollama Library: " + shortMessage(e));
        }
        try {
            models.addAll(searchHuggingFace(query, limit));
        } catch (Exception e) {
            errors.add("Hugging Face: " + shortMessage(e));
        }
        if (models.isEmpty() && errors.isEmpty()) {
            errors.add("No models found for query: " + query);
        }
        return new SearchResult(models, errors);
    }

    /**
     * Resolves a pull reference to a concrete artifact URL + digest.
     * Forms: {@code ollama:NAME[:TAG]} or plain {@code NAME[:TAG]} for the
     * Ollama Library; {@code hf:OWNER/REPO:QUANT} (quantization discovery) and
     * {@code hf:OWNER/REPO/FILE.gguf} (explicit file) for Hugging Face. The
     * {@code hf.co/} and {@code huggingface.co/} prefixes are also accepted.
     */
    public ResolvedDownload resolveDownload(String ref) throws IOException {
        if (ref == null || ref.isBlank()) {
            throw new IllegalArgumentException("Empty model reference");
        }
        if (ref.startsWith("hf:")) {
            return resolveHuggingFace(ref.substring(3).strip());
        }
        if (ref.startsWith("hf.co/") || ref.startsWith("huggingface.co/")) {
            return resolveHuggingFace(ref.substring(ref.indexOf('/') + 1).strip());
        }
        String name = ref;
        if (name.startsWith("ollama:")) {
            name = name.substring("ollama:".length()).strip();
        }
        if (name.contains("/") && !name.startsWith("library/")) {
            throw new IllegalArgumentException("Invalid Ollama model reference '" + ref
                    + "'; use NAME[:TAG] (e.g. 'llama3.2:1b') or hf:OWNER/REPO:QUANT for Hugging Face");
        }
        return resolveOllama(name);
    }

    // ---------------------------------------------------------------- Ollama

    private List<CatalogModel> searchOllama(String query, int limit) throws Exception {
        String searchUrl = stripTrailingSlash(config.ollamaSearchUrl())
                + "/library?q=" + URLEncoder.encode(query == null ? "" : query, StandardCharsets.UTF_8);
        List<CatalogModel> models = new ArrayList<>();
        String html = fetchString(searchUrl);
        // The library page is server-rendered HTML; model links are /library/<name>.
        // A JSON response (mock registries, tests) is also accepted.
        String trimmed = html.strip();
        if (trimmed.startsWith("{") || trimmed.startsWith("[")) {
            JsonValue parsed = Json.parse(trimmed);
            JsonArray arr;
            if (parsed instanceof JsonArray direct) {
                arr = direct;
            } else if (parsed instanceof JsonObject obj && obj.getArray("models") != null) {
                arr = obj.getArray("models");
            } else {
                return models;
            }
            for (int i = 0; i < arr.size() && models.size() < limit; i++) {
                JsonObject entry = arr.getObject(i);
                if (entry != null && entry.getString("name") != null) {
                    models.add(new CatalogModel(entry.getString("name"), "ollama",
                            entry.getString("description", ""), 0));
                }
            }
            return models;
        }
        java.util.LinkedHashSet<String> seen = new java.util.LinkedHashSet<>();
        for (String href : html.split("href=\"/library/")) {
            if (href.length() < 2) {
                continue;
            }
            String name = href.substring(0, Math.min(href.length(), href.indexOf('"') > 0
                    ? href.indexOf('"') : href.length()));
            name = name.strip().replaceAll("[\"'<>]", "");
            if (name.matches("[a-zA-Z0-9][a-zA-Z0-9._-]*") && seen.add(name) && models.size() < limit) {
                models.add(new CatalogModel(name, "ollama", "", 0));
            }
        }
        return models;
    }

    private ResolvedDownload resolveOllama(String ref) throws IOException {
        String name = ref;
        String tag = "latest";
        int colon = ref.lastIndexOf(':');
        if (colon > 0) {
            name = ref.substring(0, colon);
            tag = ref.substring(colon + 1);
        }
        String registry = stripTrailingSlash(config.ollamaRegistryUrl());
        String manifestUrl = registry + "/v2/library/" + URLEncoder.encode(name, StandardCharsets.UTF_8)
                + "/manifests/" + URLEncoder.encode(tag, StandardCharsets.UTF_8);
        JsonObject manifest;
        try {
            manifest = Json.parseObject(fetchString(manifestUrl));
        } catch (IOException e) {
            throw new IOException("Failed to fetch manifest for '" + ref + "' from " + registry
                    + ": " + shortMessage(e), e);
        }
        JsonArray layers = manifest.getArray("layers");
        if (layers == null) {
            throw new IOException("Manifest for '" + ref + "' has no layers");
        }
        for (int i = 0; i < layers.size(); i++) {
            JsonObject layer = layers.getObject(i);
            if (layer == null) {
                continue;
            }
            String mediaType = layer.getString("mediaType", "");
            if (mediaType.contains("model")) {
                String digest = layer.getString("digest", "");
                long size = layer.getLong("size", 0);
                String blobUrl = registry + "/v2/library/" + URLEncoder.encode(name, StandardCharsets.UTF_8)
                        + "/blobs/" + digest;
                return new ResolvedDownload(ref, blobUrl, digestSha(digest), size);
            }
        }
        throw new IOException("Manifest for '" + ref + "' contains no model layer");
    }

    private static String digestSha(String digest) {
        return digest.startsWith("sha256:") ? digest.substring("sha256:".length()) : "";
    }

    // ---------------------------------------------------------------- Hugging Face

    private List<CatalogModel> searchHuggingFace(String query, int limit) throws Exception {
        String url = config.huggingFaceApiUrl() + "/api/models?search="
                + URLEncoder.encode(query == null ? "" : query, StandardCharsets.UTF_8)
                + "&limit=" + limit + "&filter=gguf";
        JsonValue parsed = fetchJson(url);
        List<CatalogModel> models = new ArrayList<>();
        JsonArray arr = parsed instanceof JsonArray direct
                ? direct
                : parsed instanceof JsonObject obj && obj.getArray("models") != null
                ? obj.getArray("models") : null;
        if (arr == null) {
            return models;
        }
        for (int i = 0; i < arr.size() && models.size() < limit; i++) {
            JsonObject entry = arr.getObject(i);
            if (entry == null) {
                continue;
            }
            String id = entry.getString("id");
            if (id == null) {
                continue;
            }
            models.add(new CatalogModel(id, "huggingface",
                    entry.getString("pipeline_tag", ""), 0));
        }
        return models;
    }

    private ResolvedDownload resolveHuggingFace(String ref) throws IOException {
        // Accepted forms after the hf: prefix is stripped:
        //   OWNER/REPO                  -> enumerate GGUFs; auto-select the only one
        //                                  or present a selection (never guess)
        //   OWNER/REPO:QUANT            -> discover the GGUF for QUANT
        //   OWNER/REPO/FILE.gguf        -> explicit file (subdirs allowed)
        int colon = ref.lastIndexOf(':');
        if (colon > 0 && ref.indexOf('/', colon) < 0) {
            return resolveHuggingFaceQuant(ref.substring(0, colon), ref.substring(colon + 1));
        }
        String[] parts = ref.split("/");
        if (parts.length < 2) {
            throw new IllegalArgumentException("Invalid Hugging Face reference '" + ref
                    + "'; use OWNER/REPO, OWNER/REPO:QUANT or OWNER/REPO/FILE.gguf");
        }
        String repo = parts[0] + "/" + parts[1];
        if (parts.length == 2) {
            return resolveHuggingFaceRepo(repo);
        }
        String filePath = String.join("/", java.util.Arrays.copyOfRange(parts, 2, parts.length));
        return resolveHuggingFaceFile(repo, filePath);
    }

    /**
     * Resolves a plain {@code OWNER/REPO} by enumerating its GGUF files. A single
     * GGUF is selected automatically; several files raise
     * {@link SelectionRequiredException} carrying the variants so the caller can
     * present a selection; an empty repository is rejected with an explanation.
     */
    private ResolvedDownload resolveHuggingFaceRepo(String repo) throws IOException {
        List<JsonObject> ggufs = listGgufFiles(repo, "main");
        if (ggufs.isEmpty()) {
            throw new IOException("Hugging Face repository '" + repo
                    + "' contains no GGUF files; it cannot be pulled through the GGUF loader"
                    + " (only GGUF-quantized models are supported).");
        }
        if (ggufs.size() == 1) {
            JsonObject file = ggufs.get(0);
            String path = file.getString("path", "");
            return toDownload(repo + "/" + path, repo, file);
        }
        List<GgufVariant> variants = new ArrayList<>();
        for (JsonObject f : ggufs) {
            String path = f.getString("path", "");
            variants.add(new GgufVariant(extractQuant(path), path, sizeOf(f)));
        }
        throw new SelectionRequiredException(repo, variants);
    }

    /**
     * Discovers the GGUF file for a quantization tag within a repository. A
     * requested quantization must resolve to exactly one file; ambiguity or
     * absence produces a clear error listing the available options.
     */
    private ResolvedDownload resolveHuggingFaceQuant(String repo, String quant) throws IOException {
        if (quant == null || quant.isBlank()) {
            throw new IllegalArgumentException("Missing quantization tag for Hugging Face repo '" + repo
                    + "' (use OWNER/REPO:QUANT)");
        }
        List<JsonObject> ggufs = listGgufFiles(repo, "main");
        if (ggufs.isEmpty()) {
            throw new IOException("No GGUF files found in Hugging Face repo '" + repo + "'");
        }
        List<JsonObject> matches = new ArrayList<>();
        for (JsonObject f : ggufs) {
            if (matchesQuant(f.getString("path", ""), quant)) {
                matches.add(f);
            }
        }
        if (matches.isEmpty()) {
            List<String> available = new ArrayList<>();
            for (JsonObject f : ggufs) {
                available.add(extractQuant(f.getString("path", "")));
            }
            throw new IOException("Quantization '" + quant + "' not found in repo '" + repo
                    + "'. Available: " + String.join(", ", available));
        }
        if (matches.size() > 1) {
            List<String> files = new ArrayList<>();
            for (JsonObject f : matches) {
                files.add(f.getString("path", ""));
            }
            throw new IOException("Quantization '" + quant + "' is ambiguous in repo '" + repo
                    + "'; matches: " + String.join(", ", files));
        }
        return toDownload(repo + ":" + quant, repo, matches.get(0));
    }

    private static final Pattern SHARD_SUFFIX = Pattern.compile("-([0-9]{5})-of-([0-9]{5})\\.gguf$");

    /**
     * Discovers every GGUF model (grouped into shard sets) in a Hugging Face
     * repository at the default revision. Use {@link #discoverHuggingFaceShards(String, String)}
     * for an explicit revision. Sharded quantizations are recognised by the
     * {@code -NNNNN-of-NNNNN.gguf} suffix and grouped/ordered by shard index;
     * single-file GGUFs become one-shard sets. Validation rejects missing,
     * duplicate, out-of-range or inconsistent shard numbering. Uses the
     * recursive tree API and the LFS metadata (size + oid digest).
     */
    public List<GgufShardSet> discoverHuggingFaceShards(String repo) throws IOException {
        return discoverHuggingFaceShards(repo, "main");
    }

    public List<GgufShardSet> discoverHuggingFaceShards(String repo, String revision) throws IOException {
        String rev = normalizeRevision(revision);
        validateRepo(repo);
        List<JsonObject> ggufs = listGgufFiles(repo, rev);
        java.util.Set<String> seenPaths = new java.util.HashSet<>();
        for (JsonObject f : ggufs) {
            String path = f.getString("path", "");
            if (!seenPaths.add(path)) {
                throw new IOException("Duplicate file entry in Hugging Face repository listing: " + path);
            }
        }
        Map<String, Map<Integer, JsonObject>> sharded = new LinkedHashMap<>();
        Map<String, Integer> shardTotals = new LinkedHashMap<>();
        Map<String, JsonObject> singles = new LinkedHashMap<>();
        for (JsonObject f : ggufs) {
            String path = f.getString("path", "");
            if (path.contains("..") || path.startsWith("/") || path.contains("\\")) {
                throw new IOException("Unsafe file path in Hugging Face repository: " + path);
            }
            Matcher m = SHARD_SUFFIX.matcher(path);
            if (m.find()) {
                String prefix = path.substring(0, m.start());
                int no = Integer.parseInt(m.group(1));
                int total = Integer.parseInt(m.group(2));
                if (total < 1 || no < 1 || no > total) {
                    throw new IOException("Invalid shard index in Hugging Face file: " + path);
                }
                Integer previousTotal = shardTotals.putIfAbsent(prefix, total);
                if (previousTotal != null && previousTotal != total) {
                    throw new IOException("Inconsistent shard count for '" + prefix + "': "
                            + previousTotal + " vs " + total + " (" + path + ")");
                }
                Map<Integer, JsonObject> byIndex = sharded.computeIfAbsent(prefix,
                        k -> new LinkedHashMap<>());
                if (byIndex.putIfAbsent(no, f) != null) {
                    throw new IOException("Duplicate shard number " + no + " for '" + prefix
                            + "' (" + path + ")");
                }
            } else {
                singles.put(path, f);
            }
        }
        List<GgufShardSet> sets = new ArrayList<>();
        for (Map.Entry<String, Map<Integer, JsonObject>> e : sharded.entrySet()) {
            int expected = shardTotals.getOrDefault(e.getKey(), 0);
            List<JsonObject> ordered = new ArrayList<>(expected);
            for (int i = 1; i <= expected; i++) {
                JsonObject file = e.getValue().get(i);
                if (file == null) {
                    throw new IOException("Missing shard " + i + " of " + expected + " for '"
                            + e.getKey() + "'");
                }
                ordered.add(file);
            }
            sets.add(shardSetFor(ordered));
        }
        for (JsonObject f : singles.values()) {
            sets.add(shardSetFor(List.of(f)));
        }
        sets.sort(Comparator.comparing(GgufShardSet::quant));
        return sets;
    }

    private static GgufShardSet shardSetFor(List<JsonObject> ordered) {
        List<GgufVariant> variants = new ArrayList<>(ordered.size());
        long total = 0;
        for (JsonObject f : ordered) {
            String path = f.getString("path", "");
            long size = sizeOf(f);
            total += size;
            variants.add(new GgufVariant(extractQuant(path), path, size, digestOf(f)));
        }
        GgufShardSet set = new GgufShardSet(variants.get(0).quant(), variants, total);
        return set;
    }

    private static int shardIndexOf(JsonObject file) {
        Matcher m = SHARD_SUFFIX.matcher(file.getString("path", ""));
        return m.find() ? Integer.parseInt(m.group(1)) : 1;
    }

    /**
     * Resolves a quantization to a sharded download, returning all shards in
     * order with per-shard URL/digest/size. Empty when the quantization is not
     * present. Single-shard sets are returned too (one shard).
     */
    public Optional<ResolvedShardedDownload> resolveHuggingFaceSharded(String repo, String quant)
            throws IOException {
        return resolveHuggingFaceSharded(repo, quant, "main");
    }

    public Optional<ResolvedShardedDownload> resolveHuggingFaceSharded(String repo, String quant,
                                                                         String revision)
            throws IOException {
        if (quant == null || quant.isBlank()) {
            return Optional.empty();
        }
        String rev = normalizeRevision(revision);
        List<GgufShardSet> matches = new ArrayList<>();
        for (GgufShardSet set : discoverHuggingFaceShards(repo, rev)) {
            if (matchesQuant(set.quant(), quant)
                    || set.shards().stream().anyMatch(s -> matchesQuant(s.path(), quant))) {
                matches.add(set);
            }
        }
        if (matches.isEmpty()) {
            return Optional.empty();
        }
        if (matches.size() > 1) {
            List<String> paths = new ArrayList<>();
            for (GgufShardSet m : matches) {
                paths.add(m.shards().get(0).path());
            }
            throw new IOException("Quantization '" + quant + "' is ambiguous in repo '" + repo
                    + "'; matching artifacts: " + String.join(", ", paths));
        }
        GgufShardSet set = matches.get(0);
        List<ResolvedDownload> downloads = new ArrayList<>(set.shardCount());
        for (GgufVariant v : set.shards()) {
            String digest = v.digest();
            if (digest == null || digest.isBlank()) {
                JsonObject entry = fileEntryFor(repo, v.path(), v, rev);
                digest = digestOf(entry);
            }
            downloads.add(new ResolvedDownload(repo + "/" + v.path(),
                    downloadUrl(repo, rev, v.path()), digest, v.sizeBytes()));
        }
        return Optional.of(new ResolvedShardedDownload(repo, set.quant(), downloads,
                set.totalBytes()));
    }

    /** Reconstructs a synthetic file entry carrying the known size (digest resolved separately). */
    private JsonObject fileEntryFor(String repo, String path, GgufVariant v, String revision)
            throws IOException {
        JsonObject entry = null;
        try {
            entry = findFileEntry(repo, path, revision);
        } catch (IOException e) {
            entry = null;
        }
        if (entry != null) {
            return entry;
        }
        JsonObject synthetic = new JsonObject();
        synthetic.put("path", path);
        synthetic.put("size", v.sizeBytes());
        return synthetic;
    }

    /** Builds a download for a discovered GGUF tree entry at the default revision. */
    private ResolvedDownload toDownload(String name, String repo, JsonObject file) {
        return toDownload(name, repo, file, "main");
    }

    private ResolvedDownload toDownload(String name, String repo, JsonObject file, String revision) {
        String path = file.getString("path", "");
        return new ResolvedDownload(name, downloadUrl(repo, revision, path), digestOf(file),
                sizeOf(file));
    }

    /** Public Hugging Face resolve URL builder for a repository file at a revision. */
    public String downloadUrl(String repo, String revision, String path) {
        String base = stripTrailingSlash(config.huggingFaceApiUrl());
        return base + "/" + validateRepo(repo) + "/resolve/" + encodeRevision(normalizeRevision(revision))
                + "/" + encodePath(path);
    }

    private static String encodeRevision(String revision) {
        return URLEncoder.encode(revision, StandardCharsets.UTF_8).replace("+", "%20")
                .replace("%2F", "/");
    }

    private static String encodePath(String path) {
        StringBuilder out = new StringBuilder();
        for (String segment : path.split("/")) {
            if (out.length() > 0) {
                out.append('/');
            }
            out.append(URLEncoder.encode(segment, StandardCharsets.UTF_8).replace("+", "%20"));
        }
        return out.toString();
    }

    private static String normalizeRevision(String revision) {
        String r = revision == null || revision.isBlank() ? "main" : revision.strip();
        if (r.contains("..") || r.startsWith("/") || r.contains("\\") || r.contains(" ")
                || r.contains("?") || r.contains("#")) {
            throw new IllegalArgumentException("Invalid revision identifier: " + revision);
        }
        if (!r.matches("[A-Za-z0-9._/-]+")) {
            throw new IllegalArgumentException("Invalid revision identifier: " + revision);
        }
        return r;
    }

    private static String validateRepo(String repo) {
        if (repo == null) {
            throw new IllegalArgumentException("Missing Hugging Face repository identifier");
        }
        String r = repo.strip();
        if (!r.matches("[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+") || r.contains("..")) {
            throw new IllegalArgumentException("Invalid Hugging Face repository identifier '" + repo
                    + "'; expected OWNER/REPO");
        }
        return r;
    }

    private static String digestOf(JsonObject file) {
        JsonObject lfs = file.getObject("lfs");
        return lfs == null ? "" : lfs.getString("oid", "");
    }

    private static long sizeOf(JsonObject file) {
        JsonObject lfs = file.getObject("lfs");
        return lfs == null ? file.getLong("size", 0) : lfs.getLong("size", file.getLong("size", 0));
    }

    private ResolvedDownload resolveHuggingFaceFile(String repo, String filePath) throws IOException {
        // Prefer the file metadata from the (working) repository listing so the
        // digest/size are available even though the single-file tree endpoint is
        // not reliable on every repository.
        JsonObject entry = null;
        try {
            entry = findFileEntry(repo, filePath);
        } catch (IOException e) {
            log.warn("catalogs", "Could not read Hugging Face file metadata for " + repo + "/" + filePath
                    + ": " + shortMessage(e) + " — downloading without digest verification");
        }
        if (entry != null) {
            return toDownload(repo + "/" + filePath, repo, entry);
        }
        return new ResolvedDownload(repo + "/" + filePath, downloadUrl(repo, "main", filePath),
                "", 0);
    }

    /**
     * Lists the GGUF files of a repository via the HF tree API. The recursive
     * listing is preferred so repositories that group quantizations in
     * subdirectories (the common multi-quant layout) are fully discovered;
     * root listing is a fallback when the recursive endpoint is unavailable.
     */
    private List<JsonObject> listGgufFiles(String repo, String revision) throws IOException {
        List<JsonObject> recursive = new ArrayList<>();
        try {
            for (JsonObject e : fetchTreeEntries(repo, revision, true)) {
                if (isGguf(e)) {
                    recursive.add(e);
                }
            }
            if (!recursive.isEmpty()) {
                return recursive;
            }
        } catch (IOException recursiveError) {
            // Fall through to root listing for servers that only support it.
        }
        List<JsonObject> root = new ArrayList<>();
        for (JsonObject e : fetchTreeEntries(repo, revision, false)) {
            if (isGguf(e)) {
                root.add(e);
            }
        }
        return root;
    }

    /** Finds a file entry (any extension) by its in-repo path at a revision. */
    private JsonObject findFileEntry(String repo, String filePath, String revision) throws IOException {
        for (JsonObject e : fetchTreeEntries(repo, revision, true)) {
            if (filePath.equals(e.getString("path"))) {
                return e;
            }
        }
        for (JsonObject e : fetchTreeEntries(repo, revision, false)) {
            if (filePath.equals(e.getString("path"))) {
                return e;
            }
        }
        return null;
    }

    private JsonObject findFileEntry(String repo, String filePath) throws IOException {
        return findFileEntry(repo, filePath, "main");
    }

    private List<JsonObject> fetchTreeEntries(String repo, String revision, boolean recursive)
            throws IOException {
        String base = stripTrailingSlash(config.huggingFaceApiUrl());
        String treeUrl = base + "/api/models/" + validateRepo(repo) + "/tree/"
                + encodeRevision(normalizeRevision(revision))
                + (recursive ? "?recursive=true" : "");
        JsonValue parsed = fetchJson(treeUrl);
        List<JsonObject> files = new ArrayList<>();
        if (parsed instanceof JsonArray arr) {
            for (int i = 0; i < arr.size(); i++) {
                JsonObject entry = arr.getObject(i);
                if (entry != null && "file".equals(entry.getString("type", ""))) {
                    files.add(entry);
                }
            }
        }
        return files;
    }

    private static boolean isGguf(JsonObject entry) {
        String path = entry.getString("path", "");
        return path != null && path.toLowerCase().endsWith(".gguf")
                && !path.toLowerCase().contains("mmproj");
    }

    /** Whether a GGUF file path carries the requested quantization tag. */
    public static boolean matchesQuant(String path, String quant) {
        if (path == null || quant == null) {
            return false;
        }
        String base = path.toLowerCase();
        if (base.endsWith(".gguf")) {
            base = base.substring(0, base.length() - ".gguf".length());
        }
        String t = quant.toLowerCase().strip();
        if (t.isEmpty()) {
            return false;
        }
        return base.equals(t) || base.endsWith("-" + t) || base.endsWith("_" + t)
                || base.contains("-" + t + "-") || base.contains("-" + t + ".");
    }

    private static final java.util.regex.Pattern QUANT_TOKEN = java.util.regex.Pattern.compile(
            "(?i)((?:UD-)?(?:BF16|F32|F16|IQ\\d+_[A-Z0-9]+|Q\\d+_K(?:_[A-Z])?|Q\\d+_\\d))");

    /** Extracts the quantization token (e.g. {@code Q4_K_M}) from a GGUF path. */
    public static String extractQuant(String path) {
        String base = path == null ? "" : path;
        int slash = base.lastIndexOf('/');
        if (slash >= 0) {
            base = base.substring(slash + 1);
        }
        if (base.toLowerCase().endsWith(".gguf")) {
            base = base.substring(0, base.length() - 5);
        }
        java.util.regex.Matcher m = QUANT_TOKEN.matcher(base);
        String last = null;
        while (m.find()) {
            last = m.group(1);
        }
        return last != null ? last : base;
    }

    // ---------------------------------------------------------------- shared

    private JsonValue fetchJson(String url) throws IOException {
        return Json.parse(fetchString(url));
    }

    private String fetchString(String url) throws IOException {
        try {
            HttpRequest.Builder builder = HttpRequest.newBuilder()
                    .uri(URI.create(url))
                    .header("User-Agent", "enr/2.6")
                    .header("Accept", "application/json")
                    .GET();
            String token = config.huggingFaceToken();
            if (!token.isBlank() && url.startsWith(stripTrailingSlash(config.huggingFaceApiUrl()))) {
                builder.header("Authorization", "Bearer " + token);
            }
            HttpResponse<String> response = http.send(builder.build(), HttpResponse.BodyHandlers.ofString());
            if (response.statusCode() != 200) {
                throw new IOException("HTTP " + response.statusCode() + " for " + url);
            }
            return response.body();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IOException("Interrupted while fetching " + url, e);
        }
    }

    private static String stripTrailingSlash(String url) {
        String stripped = url == null ? "" : url;
        while (stripped.endsWith("/")) {
            stripped = stripped.substring(0, stripped.length() - 1);
        }
        return stripped;
    }

    private static String shortMessage(Exception e) {
        String message = e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage();
        return message.length() > 200 ? message.substring(0, 200) : message;
    }

    @Override
    public void close() {
    }
}
