package ai.enr.manager.migration;

import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;

import java.time.Instant;

/**
 * Durable migration journal record. Contains every field required to audit,
 * report and recover an Ollama → ENR migration after an ENR restart.
 */
public final class ModelMigrationJournalEntry {

    public static final String MODE_MOVE = "MOVE_AFTER_VERIFICATION";
    public static final String MODE_COPY = "COPY_ONLY";

    String id;
    String ollamaModel;
    String mode;
    MigrationState state;
    String detail;
    String error;
    String createdAt;
    String updatedAt;
    int progress;

    JsonObject sourceArtifact = new JsonObject();
    String sourceSha256 = "";
    long sourceSizeBytes;
    String enrModelId = "";
    String enrTargetPath = "";
    String stagedPath = "";
    String destinationSha256 = "";
    long destinationSizeBytes;

    boolean createdEnrRegistration;
    boolean ollamaUnloaded;
    boolean ollamaDeleted;

    JsonObject compatibility = new JsonObject();
    JsonObject runtimeValidation = new JsonObject();
    JsonObject report = new JsonObject();
    JsonObject rollback = new JsonObject();
    JsonArray history = new JsonArray();

    ModelMigrationJournalEntry() {
    }

    public String id() {
        return id;
    }

    public String ollamaModel() {
        return ollamaModel;
    }

    public MigrationState state() {
        return state;
    }

    public String createdAt() {
        return createdAt;
    }

    public String updatedAt() {
        return updatedAt;
    }

    public String enrModelId() {
        return enrModelId;
    }

    public String stagedPath() {
        return stagedPath;
    }

    static ModelMigrationJournalEntry create(String id, String ollamaModel, String mode) {
        ModelMigrationJournalEntry entry = new ModelMigrationJournalEntry();
        entry.id = id;
        entry.ollamaModel = ollamaModel;
        entry.mode = mode;
        String now = Instant.now().toString();
        entry.createdAt = now;
        entry.updatedAt = now;
        entry.state = MigrationState.DISCOVERING;
        entry.history.add(historyEvent(entry.state, "Created migration journal"));
        return entry;
    }

    void transition(MigrationState next, String detail) {
        this.state = next;
        this.detail = detail == null ? "" : detail;
        String now = Instant.now().toString();
        this.updatedAt = now;
        if (next != MigrationState.COMPLETED && !next.isFailure()) {
            this.error = "";
        }
        this.history.add(historyEvent(next, this.detail));
    }

    void fail(MigrationState failure, String message, String errorDetail) {
        String msg = message == null ? "" : message;
        String detail = errorDetail == null ? "" : errorDetail;
        this.error = msg.isBlank() ? detail : detail.isBlank() ? msg : msg + " — " + detail;
        this.detail = msg;
        this.state = failure;
        String now = Instant.now().toString();
        this.updatedAt = now;
        this.history.add(historyEvent(failure, this.detail));
    }

    void progress(int percent) {
        this.progress = Math.max(0, Math.min(100, percent));
        this.updatedAt = Instant.now().toString();
    }

    void touch() {
        this.updatedAt = Instant.now().toString();
    }

    private static JsonObject historyEvent(MigrationState state, String detail) {
        JsonObject event = new JsonObject();
        event.put("state", state.name());
        event.put("timestamp", Instant.now().toString());
        event.put("detail", detail == null ? "" : detail);
        return event;
    }

    public JsonObject toJson() {
        JsonObject out = new JsonObject();
        out.put("id", id);
        out.put("migration_id", id);
        out.put("ollama_model", ollamaModel);
        out.put("mode", mode);
        out.put("state", state == null ? "" : state.name());
        out.put("detail", detail == null ? "" : detail);
        out.put("error", error == null ? "" : error);
        out.put("created_at", createdAt);
        out.put("updated_at", updatedAt);
        out.put("progress", progress);
        out.put("source_artifact", copy(sourceArtifact));
        out.put("source_sha256", sourceSha256 == null ? "" : sourceSha256);
        out.put("source_size_bytes", sourceSizeBytes);
        out.put("enr_model_id", enrModelId == null ? "" : enrModelId);
        out.put("enr_target_path", enrTargetPath == null ? "" : enrTargetPath);
        out.put("staged_path", stagedPath == null ? "" : stagedPath);
        out.put("destination_sha256", destinationSha256 == null ? "" : destinationSha256);
        out.put("destination_size_bytes", destinationSizeBytes);
        out.put("created_enr_registration", createdEnrRegistration);
        out.put("ollama_unloaded", ollamaUnloaded);
        out.put("ollama_deleted", ollamaDeleted);
        out.put("compatibility", copy(compatibility));
        out.put("runtime_validation", copy(runtimeValidation));
        out.put("report", copy(report));
        out.put("rollback", copy(rollback));
        out.put("history", copy(history));
        return out;
    }

    public static ModelMigrationJournalEntry fromJson(JsonObject in) {
        ModelMigrationJournalEntry e = new ModelMigrationJournalEntry();
        e.id = in.getString("id", in.getString("migration_id", ""));
        e.ollamaModel = in.getString("ollama_model", "");
        e.mode = in.getString("mode", MODE_MOVE);
        e.state = MigrationState.valueOf(in.getString("state", "DISCOVERING"));
        e.detail = in.getString("detail", "");
        e.error = in.getString("error", "");
        e.createdAt = in.getString("created_at", Instant.now().toString());
        e.updatedAt = in.getString("updated_at", e.createdAt);
        e.progress = in.getInt("progress", 0);
        JsonObject source = in.getObject("source_artifact");
        e.sourceArtifact = copy(source);
        e.sourceSha256 = in.getString("source_sha256", "");
        e.sourceSizeBytes = in.getLong("source_size_bytes", 0);
        e.enrModelId = in.getString("enr_model_id", "");
        e.enrTargetPath = in.getString("enr_target_path", "");
        e.stagedPath = in.getString("staged_path", "");
        e.destinationSha256 = in.getString("destination_sha256", "");
        e.destinationSizeBytes = in.getLong("destination_size_bytes", 0);
        e.createdEnrRegistration = in.getBoolean("created_enr_registration", false);
        e.ollamaUnloaded = in.getBoolean("ollama_unloaded", false);
        e.ollamaDeleted = in.getBoolean("ollama_deleted", false);
        JsonObject compat = in.getObject("compatibility");
        e.compatibility = copy(compat);
        JsonObject runtime = in.getObject("runtime_validation");
        e.runtimeValidation = copy(runtime);
        JsonObject report = in.getObject("report");
        e.report = copy(report);
        JsonObject rollback = in.getObject("rollback");
        e.rollback = copy(rollback);
        JsonArray history = in.getArray("history");
        e.history = copy(history);
        return e;
    }

    private static JsonObject copy(JsonObject value) {
        return value == null ? new JsonObject()
                : Json.parseObject(Json.write(value, false));
    }

    private static JsonArray copy(JsonArray value) {
        return value == null ? new JsonArray()
                : Json.parseArray(Json.write(value, false));
    }
}
