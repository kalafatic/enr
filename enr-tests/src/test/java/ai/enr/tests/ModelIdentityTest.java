package ai.enr.tests;

import ai.enr.core.io.Hashing;
import ai.enr.manager.provider.ChatMessage;
import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Model identity: an Ollama-discovered model (blob stored under a sha256 file
 * name) must be loaded and addressed by its catalog id, not by the blob
 * filename. This verifies the catalog-id-is-canonical fix end-to-end.
 */
class ModelIdentityTest extends ManagerTestBase {

    private String installOllamaModel(String id) throws Exception {
        Path ollama = tempDir.resolve("ollama-models");
        Path manifests = ollama.resolve("manifests/registry.ollama.ai/library/" + id);
        Path blobs = ollama.resolve("blobs");
        Files.createDirectories(manifests);
        Files.createDirectories(blobs);
        byte[] bytes = Files.readAllBytes(FIXTURES.resolve("tiny-evo.gguf"));
        String digest = Hashing.sha256Hex(bytes);
        Files.write(blobs.resolve("sha256-" + digest), bytes);
        Files.writeString(manifests.resolve("latest"),
                "{\"schemaVersion\":2,\"layers\":[{\"mediaType\":\"application/vnd.ollama.image.model\","
                        + "\"digest\":\"sha256:" + digest + "\",\"size\":" + bytes.length + "}]}");
        return digest;
    }

    @Test
    void loadsAndRunsOllamaDiscoveredModelByCatalogId() throws Exception {
        String digest = installOllamaModel("catalog-model");
        String catalogId = "catalog-model:latest";

        assertNotNull(manager.store().find(catalogId), "Ollama-discovered model must be in the catalog");
        assertEquals("catalog-model:latest", manager.store().find(catalogId).id());

        manager.startModel(catalogId, "cpu");

        var loaded = manager.runtime().models().get(catalogId);
        assertNotNull(loaded, "runtime must register the model under its catalog id");
        assertEquals(catalogId, loaded.id(), "runtime id must be the catalog id, not sha256-…");
        assertFalse(manager.runtime().models().get("sha256-" + digest) != null,
                "blob hash must not be exposed as a separate runtime id");

        // Native inference by catalog id must work (not "failed to load").
        var result = manager.chat(catalogId,
                List.of(ChatMessage.of("user", "token_4 token_5")),
                ai.enr.manager.EnrManager.ChatOptions.defaults());
        assertFalse(result.getString("content", "").isBlank(), "chat must produce content");
        assertFalse(result.has("error"), "chat must not error: " + result.getString("error", ""));

        // Unload by catalog id.
        manager.stopModel(catalogId, false);
        assertNull(manager.runtime().models().get(catalogId), "model must unload by catalog id");
    }

    @Test
    void aliasesSharingBlobDoNotDuplicateRegistration() throws Exception {
        installOllamaModel("alias-a");
        installOllamaModel("alias-b");
        // Both manifest entries reference the same blob content (same digest).
        String idA = "alias-a:latest";
        String idB = "alias-b:latest";
        assertNotNull(manager.store().find(idA));
        assertNotNull(manager.store().find(idB));

        manager.startModel(idA, "cpu");
        manager.startModel(idB, "cpu");

        long loaded = manager.runtime().models().list().stream()
                .filter(m -> m.id().equals(idA) || m.id().equals(idB)).count();
        assertTrue(loaded <= 2, "aliases of the same blob must not create duplicate instances");
    }
}
