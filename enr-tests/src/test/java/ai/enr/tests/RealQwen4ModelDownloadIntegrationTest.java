package ai.enr.tests;

import ai.enr.core.json.JsonObject;
import ai.enr.inference.arch.ArchitectureAdapter;
import ai.enr.inference.arch.ArchitectureRegistry;
import ai.enr.loader.gguf.GgufReader;
import ai.enr.manager.EnrConfig;
import ai.enr.manager.catalog.Catalogs;
import ai.enr.manager.download.ArtifactManifest;
import ai.enr.manager.download.ModelAcquisitionRequest;
import ai.enr.manager.download.ModelArtifactResolver;
import ai.enr.manager.logs.LogBuffer;
import ai.enr.manager.store.ModelStore;
import ai.enr.manager.store.NativeReadiness;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Live Hugging Face discovery and real local Qwen4 artifact evidence. The live
 * repository assertions run only when {@code ENR_LIVE_HF=1} is set; the local
 * artifact assertions run when the existing Qwen4 GGUF is present. Neither test
 * downloads the full 35 GB variant or loads it into the runtime.
 */
class RealQwen4ModelDownloadIntegrationTest {

    @TempDir
    Path tempDir;

    @Test
    void discoversRealQwen4UdQ4KmShardedRepository() throws Exception {
        Assumptions.assumeTrue("1".equals(System.getenv("ENR_LIVE_HF")),
                "set ENR_LIVE_HF=1 to run live Hugging Face discovery");
        EnrConfig config = EnrConfig.builder()
                .dataDir(tempDir.resolve("data"))
                .modelsDir(tempDir.resolve("models"))
                .logDir(tempDir.resolve("logs"))
                .huggingFaceApiUrl("https://huggingface.co")
                .huggingFaceToken("")
                .build();
        LogBuffer log = new LogBuffer(64);
        ModelArtifactResolver resolver = new ModelArtifactResolver(config,
                new Catalogs(config, log), log);
        ModelAcquisitionRequest request = new ModelAcquisitionRequest(
                "huggingface", "unsloth/Qwen4-35B-A3B-GGUF", "", "gguf", "UD-Q4_K_M",
                null, null, "main", "enr", "", "", false);
        ArtifactManifest manifest = resolver.resolve(request);
        assertEquals("huggingface", manifest.source());
        assertEquals("unsloth/Qwen4-35B-A3B-GGUF", manifest.sourceId());
        assertEquals("UD-Q4_K_M", manifest.quantization());
        assertEquals("main", manifest.revision());
        assertEquals(2, manifest.files().size(), "real UD-Q4_K_M variant has two shards");
        assertEquals(35_184_587_040L, manifest.totalBytes(),
                "complete logical artifact size must sum both shards");
        assertTrue(manifest.sharded());
        ArtifactManifest.ArtifactFile first = manifest.files().get(0);
        ArtifactManifest.ArtifactFile second = manifest.files().get(1);
        assertEquals("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", first.fileName());
        assertEquals("Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf", second.fileName());
        assertEquals(1, first.shardIndex());
        assertEquals(2, first.shardCount());
        assertEquals(2, second.shardIndex());
        assertEquals(23_664_328_800L, first.sizeBytes());
        assertEquals(11_520_258_240L, second.sizeBytes());
        assertEquals(64, first.digest().length());
        assertFalse(first.url().isBlank());
        assertTrue(first.url().contains("/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_M/"),
                first.url());
        JsonObject preview = ModelArtifactResolver.previewJson(manifest);
        assertEquals(2, preview.getInt("file_count", 0));
        assertEquals(35_184_587_040L, preview.getLong("total_bytes", 0));
        System.out.println("LIVE_QWEN4_PREVIEW=" + preview);

        // Verify both resolved shard URLs actually serve byte-range content without
        // downloading the complete multi-gigabyte artifact.
        HttpClient http = HttpClient.newBuilder()
                .followRedirects(HttpClient.Redirect.NORMAL)
                .connectTimeout(Duration.ofSeconds(20))
                .build();
        for (ArtifactManifest.ArtifactFile file : manifest.files()) {
            HttpRequest range = HttpRequest.newBuilder(URI.create(file.url()))
                    .timeout(Duration.ofSeconds(60))
                    .header("Range", "bytes=0-3")
                    .GET()
                    .build();
            HttpResponse<byte[]> response = http.send(range,
                    HttpResponse.BodyHandlers.ofByteArray());
            assertTrue(response.statusCode() == 206 || response.statusCode() == 200,
                    "unexpected ranged status " + response.statusCode() + " for " + file.url());
            assertTrue(response.body().length >= 1);
            String magic = new String(response.body(), 0, Math.min(4, response.body().length),
                    java.nio.charset.StandardCharsets.ISO_8859_1);
            if (response.statusCode() == 206) {
                assertEquals("GGUF", magic, "GGUF magic must be reachable: " + file.url());
            }
        }
    }

    @Test
    void existingRealQwen4ArtifactResolvesAdapterAndNativeReadiness() throws Exception {
        Path qwen4 = Path.of(System.getProperty("user.home"), ".enr", "models", "qwen4",
                "qwen4.gguf");
        Assumptions.assumeTrue(Files.isRegularFile(qwen4),
                "existing local Qwen4 artifact not present: " + qwen4);
        GgufReader.GgufMetadata metadata = new GgufReader().inspect(qwen4);
        Object architecture = metadata.kv().get("general.architecture");
        assertNotNull(architecture);
        assertEquals("qwen4exp", String.valueOf(architecture),
                "existing real Qwen4 artifact must report qwen4exp");
        Optional<ArchitectureAdapter> adapter = ArchitectureRegistry.withBuiltins()
                .find(String.valueOf(architecture));
        assertTrue(adapter.isPresent(), "qwen4exp adapter must be registered");
        assertFalse(adapter.get().id().isBlank());
        NativeReadiness readiness = NativeReadiness.evaluate(qwen4, "gguf");
        assertEquals("qwen4exp", readiness.architecture());
        assertTrue(readiness.executable(),
                "real Qwen4 artifact must be natively inference-ready: " + readiness.reason());

        // Verify the existing workspace artifact is discoverable through the real
        // ENR ModelStore registry without copying, modifying or loading it.
        Path modelsDir = Path.of(System.getProperty("user.home"), ".enr", "models");
        EnrConfig config = EnrConfig.builder()
                .dataDir(tempDir.resolve("data"))
                .modelsDir(modelsDir)
                .logDir(tempDir.resolve("logs"))
                .build();
        ModelStore store = new ModelStore(config, new LogBuffer(32));
        ModelStore.StoredModel stored = store.findManaged("qwen4");
        assertNotNull(stored, "existing Qwen4 model must be visible through ENR ModelStore");
        assertTrue(stored.artifactPresent(), "existing Qwen4 artifact must be present");
        assertEquals("qwen4exp",
                stored.manifest().metadata().getString("architecture", ""));
        assertEquals(qwen4.toAbsolutePath().normalize(),
                stored.manifest().modelFile().toAbsolutePath().normalize());
        System.out.println("LIVE_QWEN4_LOCAL_ADAPTER=" + adapter.get().id()
                + " READY=" + readiness.executable() + " REASON=" + readiness.reason()
                + " STORE_ID=" + stored.id() + " FILE=" + stored.manifest().modelFile());
    }
}
