package ai.enr.tests;

import ai.enr.core.io.Hashing;
import ai.enr.core.json.Json;
import ai.enr.core.json.JsonObject;
import org.junit.jupiter.api.Test;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** POST /api/v1/models/bulk executes a single backend bulk operation with per-model results. */
class BulkModelsHttpTest extends ManagerTestBase {

    private HttpResponse<String> bulk(String operation, String... ids) throws Exception {
        StringBuilder body = new StringBuilder("{\"operation\":\"").append(operation).append("\",\"models\":[");
        for (int i = 0; i < ids.length; i++) {
            if (i > 0) {
                body.append(',');
            }
            body.append('"').append(ids[i].replace("\"", "\\\"")).append('"');
        }
        body.append("]}");
        HttpClient http = HttpClient.newHttpClient();
        return http.send(HttpRequest.newBuilder(URI.create(base + "/api/v1/models/bulk"))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(body.toString()))
                .build(), HttpResponse.BodyHandlers.ofString());
    }

    @Test
    void unregisterPreservesFiles() throws Exception {
        importTinyEvo("bulk-a");
        importTinyEvo("bulk-b");
        Path fileA = manager.store().modelFile("bulk-a");
        Path fileB = manager.store().modelFile("bulk-b");
        assertNotNull(fileA);
        assertNotNull(fileB);

        HttpResponse<String> resp = bulk("unregister", "bulk-a", "bulk-b");
        assertEquals(200, resp.statusCode(), resp.body());
        assertTrue(resp.body().contains("\"successful\":2"), resp.body());
        assertNull(manager.store().find("bulk-a"), "registry entry must be removed");
        assertNull(manager.store().find("bulk-b"), "registry entry must be removed");
        assertTrue(Files.exists(fileA), "model file must be preserved");
        assertTrue(Files.exists(fileB), "model file must be preserved");
    }

    @Test
    void deleteRemovesManagedFiles() throws Exception {
        importTinyEvo("bulk-c");
        Path file = manager.store().modelFile("bulk-c");
        assertNotNull(file);
        assertTrue(Files.exists(file));

        HttpResponse<String> resp = bulk("delete", "bulk-c");
        assertEquals(200, resp.statusCode(), resp.body());
        assertTrue(resp.body().contains("\"successful\":1"), resp.body());
        assertNull(manager.store().find("bulk-c"));
        assertFalse(Files.exists(file), "managed model file must be deleted");
    }

    @Test
    void failureIsolationReportsPartialSuccess() throws Exception {
        importTinyEvo("bulk-d");
        HttpResponse<String> resp = bulk("unregister", "bulk-missing", "bulk-d");
        assertEquals(207, resp.statusCode(), resp.body());
        assertTrue(resp.body().contains("\"failed\":1"), resp.body());
        assertTrue(resp.body().contains("\"successful\":1"), resp.body());
        assertNull(manager.store().find("bulk-d"));
    }

    @Test
    void deleteRemovesOllamaDiscoveredModelAndLocalManifest() throws Exception {
        Path ollama = tempDir.resolve("ollama-models");
        Path manifestDir = ollama.resolve("manifests/registry.ollama.ai/library/bulk-ollama");
        Path blobs = ollama.resolve("blobs");
        Files.createDirectories(manifestDir);
        Files.createDirectories(blobs);
        byte[] bytes = Files.readAllBytes(FIXTURES.resolve("tiny-evo.gguf"));
        String digest = Hashing.sha256Hex(bytes);
        Path blob = blobs.resolve("sha256-" + digest);
        Files.write(blob, bytes);
        Path manifest = manifestDir.resolve("latest");
        Files.writeString(manifest,
                "{\"schemaVersion\":2,\"layers\":[{\"mediaType\":"
                        + "\"application/vnd.ollama.image.model\",\"digest\":\"sha256:"
                        + digest + "\",\"size\":" + bytes.length + "}]}");
        String id = "bulk-ollama:latest";
        assertNotNull(manager.store().find(id), "Ollama model must be discovered");

        HttpResponse<String> resp = bulk("delete", id);
        assertEquals(200, resp.statusCode(), resp.body());
        assertTrue(resp.body().contains("\"successful\":1"), resp.body());
        assertTrue(resp.body().contains("\"skipped\":0"), resp.body());
        assertNull(manager.store().find(id), "model must disappear from catalog");
        assertFalse(Files.exists(blob), "Ollama model blob must be deleted");
        assertFalse(Files.exists(manifest), "stale Ollama manifest must not survive removal");
    }

    @Test
    void deleteUnloadsLoadedNativeModelBeforeRemovingFiles() throws Exception {
        Path file = importTinyEvo("bulk-loaded");
        manager.startModel("bulk-loaded", "cpu");
        assertNotNull(manager.runtime().models().get("bulk-loaded"), "model must be loaded");

        HttpResponse<String> resp = bulk("delete", "bulk-loaded");
        assertEquals(200, resp.statusCode(), resp.body());
        assertTrue(resp.body().contains("\"successful\":1"), resp.body());
        assertTrue(resp.body().contains("\"unloaded\":true"), resp.body());
        assertNull(manager.runtime().models().get("bulk-loaded"),
                "removing a selected loaded model must unload it");
        assertNull(manager.store().find("bulk-loaded"));
        assertFalse(Files.exists(file), "managed model file must be deleted");
    }

    @Test
    void unknownOperationIsRejectedPerModel() throws Exception {
        importTinyEvo("bulk-e");
        HttpResponse<String> resp = bulk("explode", "bulk-e");
        assertEquals(207, resp.statusCode(), resp.body());
        assertTrue(resp.body().contains("\"FAILED\""), resp.body());
    }
}
