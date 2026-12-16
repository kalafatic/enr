package ai.enr.manager.router;

/**
 * Explicit native capability failure for a model that IS registered locally in
 * ENR: the architecture is not recognized or a required execution capability is
 * missing. It is never converted into an Ollama fallback.
 */
public final class NativeCapabilityException extends IllegalStateException {

    public NativeCapabilityException(String message) {
        super(message);
    }

    public NativeCapabilityException(String message, Throwable cause) {
        super(message, cause);
    }
}
