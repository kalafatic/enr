package ai.enr.manager.migration;

import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.store.GgufInspector;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Read-only resolver for Ollama model artifacts. Ollama stores each model as a
 * manifest (under {@code manifests/}) that references content-addressed blobs
 * (under {@code blobs/sha256-<digest>}); the model name is not a GGUF filename.
 *
 * <p>This resolver parses the actual manifest, categorizes every layer (model
 * weight, adapter, projector, template, params, system, license, metadata,
 * other), resolves the weight blob and inspects its GGUF header. It never
 * modifies any manifest or blob and never assumes a model can be imported if it
 * has extra weight components that ENR cannot consume.</p>
 */
public final class OllamaArtifactResolver {

    public static final String LAYOUT_SUPPORTED = "SUPPORTED";
    public static final String LAYOUT_UNSUPPORTED = "UNSUPPORTED_MODEL_LAYOUT";
    public static final String ARTIFACT_NOT_FOUND = "ARTIFACT_NOT_FOUND";
    public static final String INVALID_MANIFEST = "INVALID_MANIFEST";
    public static final String SIZE_MISMATCH = "SIZE_MISMATCH";
    public static final String INVALID_GGUF = "INVALID_GGUF";

    public enum LayerCategory {
        MODEL,
        ADAPTER,
        PROJECTOR,
        TEMPLATE,
        PARAMETERS,
        SYSTEM,
        LICENSE,
        METADATA,
        OTHER
    }

    public record Layer(
            String mediaType,
            String digest,
            String digestHex,
            long sizeBytes,
            String from,
            LayerCategory category,
            Path blobPath,
            boolean blobPresent,
            Long actualSizeBytes) {

        public JsonObject toJson() {
            JsonObject obj = new JsonObject();
            obj.put("media_type", mediaType);
            obj.put("digest", digest);
            obj.put("digest_hex", digestHex);
            obj.put("size_bytes", sizeBytes);
            obj.put("from", from == null ? "" : from);
            obj.put("category", category.name());
            obj.put("blob_path", blobPath == null ? "" : blobPath.toString());
            obj.put("blob_present", blobPresent);
            if (actualSizeBytes != null) {
                obj.put("actual_size_bytes", actualSizeBytes);
            }
            return obj;
        }
    }

    public record Resolution(
            String status,
            String reason,
            String modelName,
            Path manifestPath,
            Path manifestRoot,
            Path blobsDirectory,
            List<Layer> layers,
            List<Layer> modelLayers,
            List<Layer> adapterLayers,
            List<Layer> projectorLayers,
            List<Layer> otherLayers,
            Layer weightLayer,
            Path weightBlob,
            String weightDigest,
            long weightSizeBytes,
            JsonObject ggufMetadata,
            JsonObject manifestJson) {

        public boolean supportedLayout() {
            return LAYOUT_SUPPORTED.equals(status);
        }

        public JsonObject toJson() {
            JsonObject out = new JsonObject();
            out.put("status", status);
            out.put("reason", reason == null ? "" : reason);
            out.put("model", modelName == null ? "" : modelName);
            out.put("manifest_path", manifestPath == null ? "" : manifestPath.toString());
            out.put("ollama_models_root", manifestRoot == null ? "" : manifestRoot.toString());
            out.put("blobs_directory", blobsDirectory == null ? "" : blobsDirectory.toString());
            out.put("weight_blob", weightBlob == null ? "" : weightBlob.toString());
            out.put("weight_digest", weightDigest == null ? "" : weightDigest);
            out.put("weight_size_bytes", weightSizeBytes);
            JsonArray layerArr = new JsonArray();
            for (Layer layer : layers) {
                layerArr.add(layer.toJson());
            }
            out.put("layers", layerArr);
            JsonArray models = new JsonArray();
            for (Layer layer : modelLayers) {
                models.add(layer.toJson());
            }
            out.put("model_layers", models);
            JsonArray adapters = new JsonArray();
            for (Layer layer : adapterLayers) {
                adapters.add(layer.toJson());
            }
            out.put("adapter_layers", adapters);
            JsonArray projectors = new JsonArray();
            for (Layer layer : projectorLayers) {
                projectors.add(layer.toJson());
            }
            out.put("projector_layers", projectors);
            JsonArray other = new JsonArray();
            for (Layer layer : otherLayers) {
                other.add(layer.toJson());
            }
            out.put("other_layers", other);
            JsonObject categorized = new JsonObject();
            for (LayerCategory category : LayerCategory.values()) {
                JsonArray arr = new JsonArray();
                for (Layer layer : layers) {
                    if (layer.category() == category) {
                        arr.add(layer.toJson());
                    }
                }
                if (arr.size() > 0) {
                    categorized.put(category.name().toLowerCase(Locale.ROOT), arr);
                }
            }
            out.put("components", categorized);
            out.put("gguf_metadata", ggufMetadata == null ? new JsonObject() : ggufMetadata);
            return out;
        }
    }

    private final List<Path> candidateRoots;

    public OllamaArtifactResolver(EnrConfig config) {
        this(config == null ? null : config.ollamaModelsDir(),
                config == null || config.ollamaModelsDir() == null
                        || config.ollamaModelsDir().equals(defaultUserOllamaDir()));
    }

    public OllamaArtifactResolver(Path configuredOllamaModelsDir, boolean includeSystemLocation) {
        List<Path> roots = new ArrayList<>();
        if (configuredOllamaModelsDir != null) {
            roots.add(configuredOllamaModelsDir.toAbsolutePath().normalize());
        }
        String envModels = System.getenv("OLLAMA_MODELS");
        if (includeSystemLocation && envModels != null && !envModels.isBlank()) {
            Path env = Path.of(envModels).toAbsolutePath().normalize();
            if (!roots.contains(env)) {
                roots.add(env);
            }
        }
        if (includeSystemLocation) {
            Path system = Path.of("/usr/share/ollama/.ollama/models");
            if (Files.isDirectory(system) && !roots.contains(system)) {
                roots.add(system);
            }
        }
        this.candidateRoots = List.copyOf(roots);
    }

    public List<Path> candidateRoots() {
        return candidateRoots;
    }

    /** Resolves the manifest/blob/GGUF for an Ollama model tag (read-only). */
    public Resolution resolve(String modelName) {
        if (modelName == null || modelName.isBlank()) {
            return failure(INVALID_MANIFEST, "Model name is required", modelName, null, null, null,
                    List.of(), null, null, 0, null, null);
        }
        String relativeManifest = manifestRelativePath(modelName);
        Path manifestPath = null;
        Path root = null;
        for (Path candidateRoot : candidateRoots) {
            Path candidate = candidateRoot.resolve("manifests").resolve(relativeManifest);
            if (Files.isRegularFile(candidate)) {
                manifestPath = candidate;
                root = candidateRoot;
                break;
            }
        }
        if (manifestPath == null) {
            return failure(ARTIFACT_NOT_FOUND, "Ollama manifest not found for '" + modelName
                            + "' under " + candidateRoots, modelName, null, null, null,
                    List.of(), null, null, 0, null, null);
        }
        JsonObject manifestJson;
        try {
            manifestJson = Json.parseObject(Files.readString(manifestPath, StandardCharsets.UTF_8));
        } catch (Exception e) {
            return failure(INVALID_MANIFEST, "Cannot parse Ollama manifest " + manifestPath
                            + ": " + e.getMessage(), modelName, manifestPath, root,
                    root.resolve("blobs"), List.of(), null, null, 0, null, null);
        }
        Path blobsDir = root.resolve("blobs");
        List<Layer> layers = new ArrayList<>();
        JsonArray layerArray = manifestJson.getArray("layers");
        if (layerArray != null) {
            for (int i = 0; i < layerArray.size(); i++) {
                JsonObject layerObj = layerArray.getObject(i);
                if (layerObj == null) {
                    continue;
                }
                String mediaType = layerObj.getString("mediaType", "");
                String digest = layerObj.getString("digest", "");
                String digestHex = stripSha256(digest);
                long size = layerObj.getLong("size", -1);
                Path blobPath = digestHex.isBlank() ? null
                        : blobsDir.resolve("sha256-" + digestHex);
                boolean present = blobPath != null && Files.isRegularFile(blobPath);
                Long actualSize = null;
                if (present) {
                    try {
                        actualSize = Files.size(blobPath);
                    } catch (IOException ignored) {
                        actualSize = null;
                    }
                }
                layers.add(new Layer(mediaType, digest, digestHex, size,
                        layerObj.getString("from", ""), categorize(mediaType),
                        blobPath, present, actualSize));
            }
        }
        List<Layer> modelLayers = new ArrayList<>();
        List<Layer> adapters = new ArrayList<>();
        List<Layer> projectors = new ArrayList<>();
        List<Layer> others = new ArrayList<>();
        for (Layer layer : layers) {
            switch (layer.category()) {
                case MODEL -> modelLayers.add(layer);
                case ADAPTER -> adapters.add(layer);
                case PROJECTOR -> projectors.add(layer);
                case OTHER -> others.add(layer);
                default -> {
                }
            }
        }
        if (modelLayers.size() != 1 || !adapters.isEmpty() || !projectors.isEmpty() || !others.isEmpty()) {
            List<String> problems = new ArrayList<>();
            if (modelLayers.isEmpty()) {
                problems.add("no model weight layer");
            } else if (modelLayers.size() > 1) {
                problems.add(modelLayers.size() + " model weight layers (multi-part GGUF is not supported)");
            }
            if (!adapters.isEmpty()) {
                problems.add(adapters.size() + " adapter layer(s)");
            }
            if (!projectors.isEmpty()) {
                problems.add(projectors.size() + " projector layer(s)");
            }
            if (!others.isEmpty()) {
                problems.add(others.size() + " unrecognized layer(s): "
                        + String.join(", ", others.stream().map(Layer::mediaType).toList()));
            }
            Layer firstModel = modelLayers.isEmpty() ? null : modelLayers.get(0);
            JsonObject partialGguf = null;
            if (firstModel != null && firstModel.blobPresent() && firstModel.blobPath() != null) {
                try {
                    partialGguf = GgufInspector.inspect(firstModel.blobPath());
                } catch (Exception ignored) {
                    // keep metadata empty; layout is already reported unsupported
                }
            }
            return new Resolution(LAYOUT_UNSUPPORTED,
                    "Ollama model layout is not a standalone GGUF: " + String.join("; ", problems),
                    modelName, manifestPath, root, blobsDir, layers, modelLayers, adapters,
                    projectors, others, firstModel,
                    null, firstModel == null ? "" : firstModel.digestHex(),
                    firstModel == null ? 0 : firstModel.sizeBytes(),
                    partialGguf, manifestJson);
        }
        Layer weight = modelLayers.get(0);
        if (weight.digestHex().isBlank() || weight.blobPath() == null || !weight.blobPresent()) {
            return new Resolution(ARTIFACT_NOT_FOUND,
                    "Model weight blob is missing for '" + modelName + "'"
                            + (weight.blobPath() == null ? "" : ": " + weight.blobPath()),
                    modelName, manifestPath, root, blobsDir, layers, modelLayers, adapters,
                    projectors, others, weight, weight.blobPath(), weight.digestHex(),
                    weight.sizeBytes(), null, manifestJson);
        }
        if (weight.sizeBytes() >= 0 && weight.actualSizeBytes() != null
                && weight.sizeBytes() != weight.actualSizeBytes()) {
            return new Resolution(SIZE_MISMATCH,
                    "Model weight blob size mismatch: manifest=" + weight.sizeBytes()
                            + ", actual=" + weight.actualSizeBytes(),
                    modelName, manifestPath, root, blobsDir, layers, modelLayers, adapters,
                    projectors, others, weight, weight.blobPath(), weight.digestHex(),
                    weight.actualSizeBytes(), null, manifestJson);
        }
        JsonObject ggufMetadata;
        try {
            ggufMetadata = GgufInspector.inspect(weight.blobPath());
        } catch (Exception e) {
            return new Resolution(INVALID_GGUF,
                    "Model weight blob is not a valid GGUF: " + e.getMessage(),
                    modelName, manifestPath, root, blobsDir, layers, modelLayers, adapters,
                    projectors, others, weight, weight.blobPath(), weight.digestHex(),
                    weight.actualSizeBytes() == null ? weight.sizeBytes() : weight.actualSizeBytes(),
                    null, manifestJson);
        }
        return new Resolution(LAYOUT_SUPPORTED, "Standalone GGUF artifact",
                modelName, manifestPath, root, blobsDir, layers, modelLayers, adapters,
                projectors, others, weight, weight.blobPath(), weight.digestHex(),
                weight.actualSizeBytes() == null ? weight.sizeBytes() : weight.actualSizeBytes(),
                ggufMetadata, manifestJson);
    }

    private static Resolution failure(String status, String reason, String modelName,
                                      Path manifestPath, Path root, Path blobsDir,
                                      List<Layer> layers, Layer weight, String digest, long size,
                                      JsonObject gguf, JsonObject manifestJson) {
        return new Resolution(status, reason, modelName, manifestPath, root, blobsDir, layers,
                List.of(), List.of(), List.of(), List.of(), weight, null,
                digest == null ? "" : digest, size, gguf, manifestJson);
    }

    /**
     * Ollama manifest path for a model reference:
     * {@code model[:tag]} → registry.ollama.ai/library/model/tag;
     * {@code namespace/model:tag} → registry.ollama.ai/namespace/model/tag;
     * {@code host/namespace/model:tag} → host/namespace/model/tag.
     */
    public static String manifestRelativePath(String modelRef) {
        String ref = modelRef.strip();
        int slash = ref.lastIndexOf('/');
        String tail = slash >= 0 ? ref.substring(slash + 1) : ref;
        int colon = tail.lastIndexOf(':');
        String tag = colon >= 0 ? tail.substring(colon + 1) : "latest";
        String withoutTag = colon >= 0
                ? ref.substring(0, ref.length() - (tail.length() - colon)) : ref;
        String[] parts = withoutTag.split("/");
        String registry;
        String namespace;
        String model;
        if (parts.length >= 3) {
            registry = parts[0];
            namespace = parts[1];
            model = String.join("/", java.util.Arrays.copyOfRange(parts, 2, parts.length));
        } else if (parts.length == 2) {
            if (parts[0].contains(".") || parts[0].contains(":")) {
                registry = parts[0];
                namespace = "library";
                model = parts[1];
            } else {
                registry = "registry.ollama.ai";
                namespace = parts[0];
                model = parts[1];
            }
        } else {
            registry = "registry.ollama.ai";
            namespace = "library";
            model = parts[0];
        }
        return registry + "/" + namespace + "/" + model + "/" + tag;
    }

    private static LayerCategory categorize(String mediaType) {
        String mt = mediaType == null ? "" : mediaType.toLowerCase(Locale.ROOT);
        if (mt.contains("adapter")) {
            return LayerCategory.ADAPTER;
        }
        if (mt.contains("projector")) {
            return LayerCategory.PROJECTOR;
        }
        if (mt.endsWith(".image.model") || mt.endsWith(".image.weights")
                || mt.equals("application/vnd.ollama.image.model")) {
            return LayerCategory.MODEL;
        }
        if (mt.contains("template")) {
            return LayerCategory.TEMPLATE;
        }
        if (mt.contains("params")) {
            return LayerCategory.PARAMETERS;
        }
        if (mt.contains("system")) {
            return LayerCategory.SYSTEM;
        }
        if (mt.contains("license")) {
            return LayerCategory.LICENSE;
        }
        if (mt.contains("manifest.list") || mt.contains("distribution.manifest")
                || mt.contains("container.image") || mt.contains("config")) {
            return LayerCategory.METADATA;
        }
        if (mt.isBlank()) {
            return LayerCategory.OTHER;
        }
        return LayerCategory.OTHER;
    }

    private static String stripSha256(String digest) {
        if (digest == null) {
            return "";
        }
        String d = digest.strip();
        return d.startsWith("sha256:") ? d.substring("sha256:".length()) : d;
    }

    private static Path defaultUserOllamaDir() {
        return Path.of(System.getProperty("user.home"), ".ollama", "models");
    }
}
