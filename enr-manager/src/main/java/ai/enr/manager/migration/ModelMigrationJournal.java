package ai.enr.manager.migration;

import ai.enr.core.json.Json;
import ai.enr.core.json.JsonObject;
import ai.enr.manager.logs.LogBuffer;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/**
 * Append-only durable migration journal stored as one JSON file per migration
 * under {@code <dataDir>/model-migrations/}. Every state transition is written
 * atomically (temporary file + atomic move) before the next step executes.
 */
public final class ModelMigrationJournal {

    public static final String DIRECTORY_NAME = "model-migrations";

    private final Path directory;
    private final LogBuffer log;
    private final Map<String, ModelMigrationJournalEntry> entries = new LinkedHashMap<>();

    public ModelMigrationJournal(Path dataDir, LogBuffer log) {
        this.log = log;
        this.directory = (dataDir == null
                ? Path.of(System.getProperty("user.home"), ".enr")
                : dataDir).resolve(DIRECTORY_NAME).toAbsolutePath();
        try {
            Files.createDirectories(directory);
        } catch (IOException e) {
            throw new IllegalStateException("Cannot create migration journal directory " + directory
                    + ": " + e.getMessage(), e);
        }
        loadExisting();
    }

    public Path directory() {
        return directory;
    }

    private void loadExisting() {
        try (var stream = Files.list(directory)) {
            for (Path file : stream.filter(Files::isRegularFile)
                    .filter(p -> p.getFileName().toString().endsWith(".json"))
                    .sorted().toList()) {
                try {
                    JsonObject json = Json.parseObject(Files.readString(file, StandardCharsets.UTF_8));
                    ModelMigrationJournalEntry entry = ModelMigrationJournalEntry.fromJson(json);
                    if (entry.id != null && !entry.id.isBlank()) {
                        entries.put(entry.id, entry);
                    }
                } catch (Exception e) {
                    if (log != null) {
                        log.warn("migrations", "Ignoring unreadable migration journal " + file
                                + ": " + e.getMessage());
                    }
                }
            }
        } catch (IOException e) {
            if (log != null) {
                log.warn("migrations", "Failed to scan migration journal directory " + directory
                        + ": " + e.getMessage());
            }
        }
    }

    public synchronized void save(ModelMigrationJournalEntry entry) {
        if (entry == null || entry.id == null || entry.id.isBlank()) {
            throw new IllegalArgumentException("Migration journal entry requires an id");
        }
        entries.put(entry.id, entry);
        Path target = directory.resolve(entry.id + ".json");
        Path temp = directory.resolve(entry.id + ".json.tmp-" + System.nanoTime());
        try {
            Files.writeString(temp, Json.write(entry.toJson(), true) + "\n", StandardCharsets.UTF_8);
            try {
                Files.move(temp, target, StandardCopyOption.REPLACE_EXISTING,
                        StandardCopyOption.ATOMIC_MOVE);
            } catch (java.nio.file.AtomicMoveNotSupportedException e) {
                Files.move(temp, target, StandardCopyOption.REPLACE_EXISTING);
            }
        } catch (IOException e) {
            try {
                Files.deleteIfExists(temp);
            } catch (IOException ignored) {
                // best effort
            }
            throw new IllegalStateException("Failed to persist migration journal for "
                    + entry.id + ": " + e.getMessage(), e);
        }
    }

    /**
     * Deletes one journal entry file by id with path-traversal validation.
     * Returns true when the entry/file was removed, false when it was already
     * absent. The journal is the single owner of migration entries; staged
     * artifacts are never touched here.
     */
    public synchronized boolean delete(String id) {
        if (id == null || id.isBlank()) {
            throw new IllegalArgumentException("Invalid migration id");
        }
        if (id.contains("/") || id.contains("\\") || id.contains("..")) {
            throw new IllegalArgumentException("Invalid migration id: " + id);
        }
        Path root = directory.toAbsolutePath().normalize();
        Path target = root.resolve(id + ".json").normalize();
        if (!target.getParent().equals(root)
                || !target.getFileName().toString().equals(id + ".json")) {
            throw new IllegalArgumentException("Invalid migration id: " + id);
        }
        ModelMigrationJournalEntry removed = entries.remove(id);
        boolean deletedFile = false;
        try {
            deletedFile = Files.deleteIfExists(target);
        } catch (IOException e) {
            if (removed != null) {
                entries.put(id, removed);
            }
            throw new IllegalStateException("Failed to delete migration journal " + id + ": "
                    + e.getMessage(), e);
        }
        return removed != null || deletedFile;
    }

    public synchronized Optional<ModelMigrationJournalEntry> find(String id) {
        return Optional.ofNullable(entries.get(id));
    }

    public synchronized ModelMigrationJournalEntry require(String id) {
        ModelMigrationJournalEntry entry = entries.get(id);
        if (entry == null) {
            throw new IllegalArgumentException("Unknown migration: " + id);
        }
        return entry;
    }

    public synchronized List<ModelMigrationJournalEntry> list() {
        List<ModelMigrationJournalEntry> list = new ArrayList<>(entries.values());
        list.sort(Comparator.comparing((ModelMigrationJournalEntry e) ->
                e.createdAt == null ? "" : e.createdAt).reversed());
        return list;
    }

    public synchronized List<ModelMigrationJournalEntry> resumable() {
        List<ModelMigrationJournalEntry> out = new ArrayList<>();
        for (ModelMigrationJournalEntry entry : list()) {
            if (entry.state != null && entry.state.isResumable()) {
                out.add(entry);
            }
        }
        return out;
    }

    /** Idempotency lookup: a completed migration for the same Ollama tag and mode. */
    public synchronized Optional<ModelMigrationJournalEntry> completedFor(String ollamaModel, String mode) {
        for (ModelMigrationJournalEntry entry : list()) {
            if (entry.state == MigrationState.COMPLETED
                    && entry.ollamaModel != null && entry.ollamaModel.equals(ollamaModel)
                    && entry.mode != null && entry.mode.equals(mode)) {
                return Optional.of(entry);
            }
        }
        return Optional.empty();
    }

    /** An in-progress migration for the same Ollama tag (prevents concurrent duplicates). */
    public synchronized Optional<ModelMigrationJournalEntry> activeFor(String ollamaModel) {
        for (ModelMigrationJournalEntry entry : list()) {
            if (entry.ollamaModel != null && entry.ollamaModel.equals(ollamaModel)
                    && entry.state != null && entry.state.isResumable()) {
                return Optional.of(entry);
            }
        }
        return Optional.empty();
    }
}
