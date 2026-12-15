package ai.enr.tests;

import ai.enr.manager.EnrConfig;
import ai.enr.manager.logs.LogBuffer;
import ai.enr.manager.store.ModelManifest;
import ai.enr.manager.store.ModelStore;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Force removal of externally discovered models without deleting the source directory. */
class ModelStoreForceRemoveTest {

    private static final Path FIXTURES =
            Path.of("../enr-model-loader/src/test/resources/models").toAbsolutePath();

    @TempDir
    Path tempDir;

    private EnrConfig config(List<Path> modelDirectories) {
        return EnrConfig.builder()
                .dataDir(tempDir.resolve("data"))
                .modelsDir(tempDir.resolve("models"))
                .logDir(tempDir.resolve("logs"))
                .ollamaModelsDir(tempDir.resolve("ollama-models"))
                .modelDirectories(modelDirectories)
                .build();
    }

    @Test
    void externalModelRequiresForceAndDeletesOnlyTheArtifact() throws Exception {
        Path external = Files.createDirectory(tempDir.resolve("external"));
        Path model = external.resolve("test-model.gguf");
        Files.writeString(model, "GGUF-TEST");
        Path unrelated = external.resolve("unrelated.gguf");
        Files.writeString(unrelated, "OTHER");
        ModelStore store = new ModelStore(config(List.of(external)), new LogBuffer(100));

        assertNotNull(store.find("test-model"));
        assertThrows(IllegalStateException.class, () -> store.remove("test-model"));
        assertTrue(Files.exists(model), "refusal must not delete anything");

        store.remove("test-model", true);
        assertFalse(Files.exists(model), "external artifact must be deleted with force");
        assertTrue(Files.exists(unrelated), "unrelated files in the source directory must remain");
        assertNull(store.find("test-model"));
    }

    @Test
    void managedModelRemovalStillDeletesItsDirectory() throws Exception {
        ModelStore store = new ModelStore(config(List.of()), new LogBuffer(100));
        ModelManifest manifest = store.importModel(FIXTURES.resolve("tiny-evo.gguf"), "managed");
        Path dir = manifest.directory();
        assertTrue(Files.isDirectory(dir));
        store.remove("managed");
        assertFalse(Files.exists(dir));
        assertNull(store.find("managed"));
    }
}
