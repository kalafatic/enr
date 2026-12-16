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
            Set<Integer> stopTokenIds) {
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
        long startNanos = System.nanoTime();
        long startTime = System.currentTimeMillis();
        Sampler sampler = new Sampler(request.sampling());
        List<Integer> history = new ArrayList<>(session.contextTokens());
        List<Integer> generated = new ArrayList<>();
        var incrementalDecoder = tokenizer.newDecoder();
        float[] lastLogits = null;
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
                        prefillNanos, decodeNanos, firstTokenNanos);
            }
            promptTokens = promptIds.length;
            long p0 = System.nanoTime();
            lastLogits = transformer.forward(promptIds, session.kvCache());
            prefillNanos = System.nanoTime() - p0;
            for (int id : promptIds) {
                session.contextTokens().add(id);
                history.add(id);
            }

            for (int step = 0; step < request.maxTokens(); step++) {
                if (session.isCancelled()) {
                    return finish(generated, incrementalDecoder, startTime, promptTokens,
                            TerminationReason.CANCELLED, lastLogits, null,
                            prefillNanos, decodeNanos, firstTokenNanos);
                }
                if (session.contextExhausted()) {
                    return finish(generated, incrementalDecoder, startTime, promptTokens,
                            TerminationReason.MAX_SEQ_LEN_REACHED, lastLogits, null,
                            prefillNanos, decodeNanos, firstTokenNanos);
                }

                int nextToken = sampler.sample(lastLogits, history);
                session.contextTokens().add(nextToken);
                history.add(nextToken);
                generated.add(nextToken);

                String piece = incrementalDecoder.accept(nextToken);
                if (listener != null) {
                    listener.onToken(nextToken, piece);
                }
                if (firstTokenNanos < 0) {
                    firstTokenNanos = System.nanoTime() - startNanos;
                }

                boolean isEos = (eosTokenId >= 0 && nextToken == eosTokenId);
                boolean isStop = request.stopTokenIds() != null && request.stopTokenIds().contains(nextToken);
                if (isEos || isStop) {
                    return finish(generated, incrementalDecoder, startTime, promptTokens,
                            TerminationReason.EOS_REACHED, lastLogits, null,
                            prefillNanos, decodeNanos, firstTokenNanos);
                }
                if (step + 1 < request.maxTokens()) {
                    long d0 = System.nanoTime();
                    lastLogits = transformer.forward(new int[]{nextToken}, session.kvCache());
                    decodeNanos += System.nanoTime() - d0;
                }
            }
            return finish(generated, incrementalDecoder, startTime, promptTokens,
                    TerminationReason.MAX_TOKENS_REACHED, lastLogits, null,
                    prefillNanos, decodeNanos, firstTokenNanos);
        } catch (RuntimeException e) {
            LOG.log(java.util.logging.Level.SEVERE, "Native inference failed for model session "
                    + session.modelId() + " after " + generated.size() + " generated token(s): "
                    + e.getMessage(), e);
            return finish(generated, incrementalDecoder, startTime, promptTokens,
                    TerminationReason.ERROR, lastLogits, e.getMessage() == null
                            ? e.getClass().getSimpleName() : e.getMessage(),
                    prefillNanos, decodeNanos, firstTokenNanos);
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
                                    long prefillNanos, long decodeNanos, long firstTokenNanos) {
        decoder.flush();
        return new GenerationResult(generated, decoder.text(), promptTokens, reason,
                System.currentTimeMillis() - startTime, lastLogits, error,
                prefillNanos / 1_000_000.0, decodeNanos / 1_000_000.0,
                (firstTokenNanos < 0 ? 0L : firstTokenNanos) / 1_000_000.0);
    }
}
