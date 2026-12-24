package ai.enr.manager.migration;

/**
 * Explicit transactional states for an Ollama → ENR model adoption migration.
 * Every transition is persisted in the migration journal before the next step
 * runs, so an interrupted migration can be inspected and recovered after an ENR
 * restart.
 */
public enum MigrationState {
    DISCOVERING,
    DISCOVERED,
    UNLOADING_OLLAMA,
    OLLAMA_UNLOADED,
    IMPORTING,
    IMPORTED,
    REGISTERING,
    REGISTERED,
    VALIDATING,
    VALIDATED,
    DELETING_OLLAMA,
    COMPLETED,

    FAILED_DISCOVERY,
    FAILED_UNLOAD,
    FAILED_IMPORT,
    FAILED_INTEGRITY,
    FAILED_REGISTRATION,
    FAILED_VALIDATION,
    FAILED_OLLAMA_DELETE,
    ROLLBACK_REQUIRED;

    public boolean isFailure() {
        return name().startsWith("FAILED_") || this == ROLLBACK_REQUIRED;
    }

    public boolean isTerminal() {
        return this == COMPLETED || isFailure();
    }

    /** States from which the coordinator can resume or complete the workflow. */
    public boolean isResumable() {
        return !isTerminal() || this == ROLLBACK_REQUIRED;
    }
}
