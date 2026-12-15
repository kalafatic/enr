package ai.enr.tests;

import ai.enr.core.io.Hashing;
import org.junit.jupiter.api.Test;

import java.net.URI;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** DELETE /api/v1/catalog/models/{id}?force=true removes externally discovered models. */
class ForceRemoveHttpTest extends ManagerTestBase {

    @Test
    void forceQueryRemovesOllamaDiscoveredModel() throws Exception {
        Path ollama = tempDir.resolve("ollama-models");
        Path manifests = ollama.resolve("manifests/registry.ollama.ai/library/forced-model");
        Path blobs = ollama.resolve("blobs");
        Files.createDirectories(manifests);
        Files.createDirectories(blobs);
        byte[] bytes = Files.readAllBytes(FIXTURES.resolve("tiny-evo.gguf"));
        String digest = Hashing.sha256Hex(bytes);
        Path blob = blobs.resolve("sha256-" + digest);
        Files.write(blob, bytes);
        Files.writeString(manifests.resolve("latest"),
                "{\"schemaVersion\":2,\"layers\":[{\"mediaType\":"
                        + "\"application/vnd.ollama.image.model\",\"digest\":\"sha256:"
                        + digest + "\",\"size\":" + bytes.length + "}]}");

        String id = "forced-model:latest";
        assertNotNull(manager.store().find(id), "Ollama model must be discovered");

        HttpClient http = HttpClient.newHttpClient();
        String encoded = URLEncoder.encode(id, StandardCharsets.UTF_8);
        HttpResponse<String> refused = http.send(HttpRequest.newBuilder(
                        URI.create(base + "/api/v1/catalog/models/" + encoded))
                .DELETE().build(), HttpResponse.BodyHandlers.ofString());
        assertEquals(409, refused.statusCode(), refused.body());
        assertTrue(Files.exists(blob), "refusal must not delete the artifact");

        HttpResponse<String> forced = http.send(HttpRequest.newBuilder(
                        URI.create(base + "/api/v1/catalog/models/" + encoded + "?force=true"))
                .DELETE().build(), HttpResponse.BodyHandlers.ofString());
        assertEquals(200, forced.statusCode(), forced.body());
        assertFalse(Files.exists(blob), "force removal must delete the external artifact");
        assertNull(manager.store().find(id), "model must disappear from the catalog");
    }
}
