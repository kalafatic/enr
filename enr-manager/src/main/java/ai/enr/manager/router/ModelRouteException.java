package ai.enr.manager.router;

/**
 * Explicit routing failure carrying the authoritative {@link RoutingDecision}
 * (backend, reason, identity and capability diagnostics). Extends
 * {@link IllegalArgumentException} so existing handler error mapping remains
 * backwards compatible.
 */
public final class ModelRouteException extends IllegalArgumentException {

    private final RoutingDecision decision;
    private final int status;

    public ModelRouteException(RoutingDecision decision, int status, String message) {
        super(message);
        this.decision = decision;
        this.status = status;
    }

    public RoutingDecision decision() {
        return decision;
    }

    /** HTTP status suggested for this routing failure (404, 422, ...). */
    public int status() {
        return status;
    }
}
