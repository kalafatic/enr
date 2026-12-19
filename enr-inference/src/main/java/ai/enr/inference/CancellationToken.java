package ai.enr.inference;

/**
 * Request-scoped cooperative cancellation flag. A token belongs to one
 * inference request so cancelling by {@code request_id} cannot corrupt or
 * cancel an unrelated request that shares a session.
 */
public final class CancellationToken {
    private volatile boolean cancelled;

    public void cancel() {
        cancelled = true;
    }

    public boolean isCancelled() {
        return cancelled;
    }
}
