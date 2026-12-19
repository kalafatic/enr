package ai.enr.inference;

import ai.enr.inference.sample.Sampler;
import ai.enr.inference.sample.SamplingConfig;
import ai.enr.inference.session.InferenceSession;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;

/**
 * Autoregressive generation engine: prefill + decode loop with KV cache,
 * streaming token listener, cancellation and stop conditions.
 */
public final class GenerationEngine {

    public enum TerminationReason {
        EOS_REACHED,
        MAX_TOKENS_REACHED,
        MAX_SEQ_LEN_REACHED,
        STOP_TOKEN,
        CANCELLED,
        ERROR
    }

    public record GenerationResult(
            List<Integer> generatedTokenIds,
            String text,
            int promptTokens,
            TerminationReason reason,
            long elapsedMs,
            float[] lastLogits,
            String error,
            double prefillMs,
            double decodeMs,
            double firstTokenMs) {
    }

    public record GenerationRequest(
            int[] promptTokenIds,
            int maxTokens,
            SamplingConfig sampling,
            Set<Integer> stopTokenIds,
            CancellationToken cancellation) {

        /** Backwards-compatible constructor: creates a private cancellation token. */
        public GenerationRequest(int[] promptTokenIds, int maxTokens,
                                 SamplingConfig sampling, Set<Integer> stopTokenIds) {
            this(promptTokenIds, maxTokens, sampling, stopTokenIds, new CancellationToken());
        }
    }

    private static boolean isCancelled(InferenceSession session, GenerationRequest request) {
        return session.isCancelled()
                || (request.cancellation() != null && request.cancellation().isCancelled());
    }

    public interface TokenListener {
        void onToken(int tokenId, String tokenText);

        default void onComplete() {
        }
    }

    private final Transformer transformer;

    private static final java.util.logging.Logger LOG =
            java.util.logging.Logger.getLogger(GenerationEngine.class.getName());

    public GenerationEngine(Transformer transformer) {
        this.transformer = transformer;
    }

    public GenerationResult generate(InferenceSession session, GenerationRequest request,
                                     ai.enr.tokenizer.EvoBpeTokenizer tokenizer,
                                     TokenListener listener) {
        // A session owns mutable KV/context state; serialize generations on it so
        // concurrent requests sharing a session cannot corrupt each other's cache.
        synchronized (session.generationLock()) {
            session.beginGeneration();
            try {
                return generateLocked(session, request, tokenizer, listener);
            } finally {
                session.endGeneration();
            }
        }
    }

    private GenerationResult generateLocked(InferenceSession session, GenerationRequest request,
                                            ai.enr.tokenizer.EvoBpeTokenizer tokenizer,
                                            TokenListener listener) {
        long startNanos = System.nanoTime();
        long startTime = System.currentTimeMillis();
        Sampler sampler = new Sampler(request.sampling());
        List<Integer> history = new ArrayList<>(session.contextTokens());
        List<Integer> generated = new ArrayList<>();
        var incrementalDecoder = tokenizer.newDecoder();
        float[] lastLogits = null;
        int pendingGreedyToken = -1;
        boolean hasLogits = false;
        // Upstream llama.cpp backend sampling runs argmax on the device and
        // copies only the sampled token rows. ENR uses the same fast path only
        // for exact greedy semantics (temperature 0, no active penalties); all
        // other configurations use the full-logits host Sampler unchanged.
        boolean fastGreedy = transformer.supportsGreedyToken()
                && request.sampling().greedy()
                && !request.sampling().penaltiesActive();
        int promptTokens = 0;
        long prefillNanos = 0L;
        long decodeNanos = 0L;
        long firstTokenNanos = -1L;
        int eosTokenId = tokenizer.eosTokenId();

        try {
            int[] promptIds = request.promptTokenIds();
            if (promptIds.length == 0) {
                int bos = tokenizer.bosTokenId() >= 0 ? tokenizer.bosTokenId() : 1;
                promptIds = new int[]{bos};
            }
            if (session.contextLength() + promptIds.length > transformer.config().maxSeqLen()) {
                return finish(generated, incrementalDecoder, startTime, promptTokens,
                        TerminationReason.MAX_SEQ_LEN_REACHED, null, null,
                        prefillNanos, decodeNanos, firstTokenNanos, session, false);
            }
            promptTokens = promptIds.length;
            if (isCancelled(session, request)) {
                return finish(generated, incrementalDecoder, startTime, promptTokens,
                        TerminationReason.CANCELLED, null, null,
                        prefillNanos, decodeNanos, firstTokenNanos, session, false);
            }
            long p0 = System.nanoTime();
            if (fastGreedy) {
                pendingGreedyToken = transformer.greedyToken(promptIds, session.kvCache());
                hasLogits = true;
            } else {
                lastLogits = transformer.forward(promptIds, session.kvCache());
                hasLogits = true;
            }
            prefillNanos = System.nanoTime() - p0;
            for (int id : promptIds) {
                session.contextTokens().add(id);
                history.add(id);
            }

            for (int step = 0; step < request.maxTokens(); step++) {
                if (isCancelled(session, request)) {
                    return finish(generated, incrementalDecoder, startTime, promptTokens,
                            TerminationReason.CANCELLED, lastLogits, null,
                            prefillNanos, decodeNanos, firstTokenNanos, session,
                            fastGreedy && hasLogits);
                }
                if (session.contextExhausted()) {
                    return finish(generated, incrementalDecoder, startTime, promptTokens,
                            TerminationReason.MAX_SEQ_LEN_REACHED, lastLogits, null,
                            prefillNanos, decodeNanos, firstTokenNanos, session,
                            fastGreedy && hasLogits);
                }

                int nextToken = fastGreedy ? pendingGreedyToken : sampler.sample(lastLogits, history);
                // Check cancellation and emit the token under the session's
                // cancellation guard. A cancel request acquires the same guard,
                // so once cancel returns no further token event can be emitted;
                // conversely if the token is already being emitted the cancel
                // call waits briefly and then prevents the next token.
                boolean isEos = (eosTokenId >= 0 && nextToken == eosTokenId);
                boolean isStop = request.stopTokenIds() != null
                        && request.stopTokenIds().contains(nextToken);
                synchronized (session.cancellationLock()) {
                    if (isCancelled(session, request)) {
                        return finish(generated, incrementalDecoder, startTime, promptTokens,
                                TerminationReason.CANCELLED, lastLogits, null,
                                prefillNanos, decodeNanos, firstTokenNanos, session,
                                fastGreedy && hasLogits);
                    }
                    session.contextTokens().add(nextToken);
                    history.add(nextToken);
                    generated.add(nextToken);

                    // A request stop token terminates generation and is counted
                    // as a generated token, but its text is not part of the
                    // response (matching llama.cpp/Ollama stop semantics).
                    if (!isStop) {
                        String piece = incrementalDecoder.accept(nextToken);
                        if (listener != null) {
                            listener.onToken(nextToken, piece);
                        }
                    }
                    if (firstTokenNanos < 0) {
                        firstTokenNanos = System.nanoTime() - startNanos;
                    }
                }

                if (isEos) {
                    return finish(generated, incrementalDecoder, startTime, promptTokens,
                            TerminationReason.EOS_REACHED, lastLogits, null,
                            prefillNanos, decodeNanos, firstTokenNanos, session,
                            fastGreedy && hasLogits);
                }
                if (isStop) {
                    return finish(generated, incrementalDecoder, startTime, promptTokens,
                            TerminationReason.STOP_TOKEN, lastLogits, null,
                            prefillNanos, decodeNanos, firstTokenNanos, session,
                            fastGreedy && hasLogits);
                }
                if (step + 1 < request.maxTokens()) {
                    long d0 = System.nanoTime();
                    if (fastGreedy) {
                        pendingGreedyToken = transformer.greedyToken(new int[]{nextToken},
                                session.kvCache());
                        hasLogits = true;
                    } else {
                        lastLogits = transformer.forward(new int[]{nextToken}, session.kvCache());
                        hasLogits = true;
                    }
                    decodeNanos += System.nanoTime() - d0;
                }
            }
            if (isCancelled(session, request)) {
                return finish(generated, incrementalDecoder, startTime, promptTokens,
                        TerminationReason.CANCELLED, lastLogits, null,
                        prefillNanos, decodeNanos, firstTokenNanos, session,
                        fastGreedy && hasLogits);
            }
            return finish(generated, incrementalDecoder, startTime, promptTokens,
                    TerminationReason.MAX_TOKENS_REACHED, lastLogits, null,
                    prefillNanos, decodeNanos, firstTokenNanos, session,
                    fastGreedy && hasLogits);
        } catch (RuntimeException e) {
            LOG.log(java.util.logging.Level.SEVERE, "Native inference failed for model session "
                    + session.modelId() + " after " + generated.size() + " generated token(s): "
                    + e.getMessage(), e);
            return finish(generated, incrementalDecoder, startTime, promptTokens,
                    TerminationReason.ERROR, lastLogits, e.getMessage() == null
                            ? e.getClass().getSimpleName() : e.getMessage(),
                    prefillNanos, decodeNanos, firstTokenNanos, session,
                    fastGreedy && hasLogits);
        } finally {
            if (listener != null) {
                listener.onComplete();
            }
        }
    }

    private GenerationResult finish(List<Integer> generated,
                                    ai.enr.tokenizer.EvoBpeTokenizer.IncrementalDecoder decoder,
                                    long startTime, int promptTokens,
                                    TerminationReason reason, float[] lastLogits, String error,
                                    long prefillNanos, long decodeNanos, long firstTokenNanos,
                                    InferenceSession session, boolean downloadLastLogits) {
        if (downloadLastLogits && lastLogits == null) {
            try {
                // Preserve the public lastLogits result contract after the fast
                // greedy path with one download at completion, not per token.
                lastLogits = transformer.lastLogits(session.kvCache());
            } catch (RuntimeException ignored) {
                // Model/session may have been invalidated by cancellation/unload.
            }
        }
        decoder.flush();
        return new GenerationResult(generated, decoder.text(), promptTokens, reason,
                System.currentTimeMillis() - startTime, lastLogits, error,
                prefillNanos / 1_000_000.0, decodeNanos / 1_000_000.0,
                (firstTokenNanos < 0 ? 0L : firstTokenNanos) / 1_000_000.0);
    }
}
