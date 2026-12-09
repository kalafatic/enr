package ai.enr.inference;

import ai.enr.compute.ComputeBackend;
import ai.enr.compute.DeviceInfo;
import ai.enr.compute.cpu.CpuBackend;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;
import ai.enr.inference.sample.SamplingConfig;
import ai.enr.inference.session.InferenceSession;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import org.junit.jupiter.api.Test;

import java.nio.file.Path;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Verifies that a native inference failure is surfaced as a non-empty error
 * (reason=ERROR with a message) rather than being silently swallowed into an
 * empty result. A forward-pass exception (here a throwing backend) must never
 * masquerade as a successful empty completion.
 */
class GenerationErrorPropagationTest {

    @Test
    void forwardFailureSurfacesErrorInsteadOfEmptyResult() throws Exception {
        LoadedModel model = ModelSources.open(
                Path.of("../enr-model-loader/src/test/resources/models/tiny-evo.gguf"));
        TransformerConfig config = TransformerConfig.from(model.architecture());
        Transformer transformer = new Transformer(config, new ModelWeights(model),
                new ThrowingBackend(new CpuBackend()));

        var tokenizer = new ai.enr.tokenizer.EvoBpeTokenizer(
                model.tokenizer().tokenToId(), model.tokenizer().bosTokenId(),
                model.tokenizer().eosTokenId(), model.tokenizer().unkTokenId(),
                model.tokenizer().padTokenId());

        InferenceSession session = new InferenceSession("tiny", config);
        GenerationEngine engine = new GenerationEngine(transformer);
        var result = engine.generate(session,
                new GenerationEngine.GenerationRequest(new int[]{4, 3, 5}, 8,
                        SamplingConfig.defaults(), Set.of()),
                tokenizer, null);

        assertEquals(GenerationEngine.TerminationReason.ERROR, result.reason());
        assertNotNull(result.error(), "error message must be captured");
        assertFalse(result.error().isBlank(), "error message must not be blank");
        assertTrue(result.error().contains("backend exploded"),
                "error should reference the failing component, got: " + result.error());
    }

    /** A backend that fails on the first norm call, simulating a broken forward pass. */
    private static final class ThrowingBackend implements ComputeBackend {
        private final CpuBackend delegate;

        ThrowingBackend(CpuBackend delegate) {
            this.delegate = delegate;
        }

        @Override
        public String name() {
            return "throwing";
        }

        @Override
        public DeviceInfo deviceInfo() {
            return delegate.deviceInfo();
        }

        @Override
        public FloatTensor rmsNorm(FloatTensor x, float[] weight, float eps) {
            throw new IllegalStateException("backend exploded");
        }

        @Override
        public FloatTensor matmul(FloatTensor a, FloatTensor b) {
            return delegate.matmul(a, b);
        }

        @Override
        public FloatTensor matmulQuantized(FloatTensor x, QuantizedWeight w) {
            return delegate.matmulQuantized(x, w);
        }

        @Override
        public FloatTensor softmaxRows(FloatTensor x) {
            return delegate.softmaxRows(x);
        }

        @Override
        public FloatTensor silu(FloatTensor x) {
            return delegate.silu(x);
        }

        @Override
        public FloatTensor siluMul(FloatTensor gate, FloatTensor up) {
            return delegate.siluMul(gate, up);
        }

        @Override
        public FloatTensor add(FloatTensor a, FloatTensor b) {
            return delegate.add(a, b);
        }

        @Override
        public FloatTensor mul(FloatTensor a, FloatTensor b) {
            return delegate.mul(a, b);
        }

        @Override
        public FloatTensor attention(FloatTensor q, FloatTensor k, FloatTensor v,
                                     float scale, int startPos) {
            return delegate.attention(q, k, v, scale, startPos);
        }

        @Override
        public void close() {
            delegate.close();
        }
    }
}
