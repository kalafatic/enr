import ai.enr.runtime.*;
import ai.enr.inference.hybrid.HybridComputeBackend;
import java.nio.*;
import java.nio.file.*;
import java.util.*;

public class EnrLogitsDump {
    public static void main(String[] a) throws Exception {
        Path modelPath = Path.of(a[0]);
        String id = a[1];
        String backend = a[2];
        String prompt = a[3];
        String outPrefix = a[4];
        RuntimeConfig cfg = RuntimeConfig.builder()
                .preferredBackend(backend)
                .maxConcurrentSessions(2)
                .build();
        EnrRuntime runtime = new EnrRuntime(cfg);
        try {
            ModelInstance model = runtime.loadModel(modelPath, id, backend);
            int[] encoded = model.tokenizer().encodeToArray(prompt);
            int bos = model.tokenizer().bosTokenId();
            int[] ids;
            if (bos >= 0 && (encoded.length == 0 || encoded[0] != bos)) {
                ids = new int[encoded.length + 1];
                ids[0] = bos;
                System.arraycopy(encoded, 0, ids, 1, encoded.length);
            } else {
                ids = encoded;
            }
            System.out.println("bos=" + bos + " encoded=" + Arrays.toString(encoded));
            System.out.println("backend=" + model.backend().name() + " tokens=" + Arrays.toString(ids));
            System.out.println("plan=" + (model.memoryPlan() == null ? "null" : model.memoryPlan().toJson().toString().substring(0,
                    Math.min(800, model.memoryPlan().toJson().toString().length()))));
            var session = runtime.createSession(id);
            long t0 = System.nanoTime();
            float[] logits = model.transformer().forward(ids, session.kvCache());
            long ms = (System.nanoTime() - t0) / 1_000_000L;
            System.out.println("prefillMs=" + ms + " logits=" + logits.length);
            System.out.println("kv=" + session.kvCache().metrics());
            if (model.backend() instanceof HybridComputeBackend h) {
                System.out.println("backendMetrics=" + h.metricsJson());
            }
            // Write little-endian float32 logits matching llama.cpp binary output.
            ByteBuffer bb = ByteBuffer.allocate(logits.length * 4).order(ByteOrder.LITTLE_ENDIAN);
            for (float f : logits) bb.putFloat(f);
            Files.write(Path.of(outPrefix + ".bin"), bb.array());
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < ids.length; i++) { if (i > 0) sb.append(","); sb.append(ids[i]); }
            Files.writeString(Path.of(outPrefix + "-tokens.txt"), sb.toString());
            Integer[] idx = new Integer[logits.length];
            for (int i = 0; i < idx.length; i++) idx[i] = i;
            Arrays.sort(idx, (x, y) -> Float.compare(logits[y], logits[x]));
            StringBuilder top = new StringBuilder();
            for (int i = 0; i < 10; i++) top.append(idx[i]).append("=").append(logits[idx[i]]).append(i == 9 ? "" : ", ");
            System.out.println("argmax=" + idx[0] + " top10=" + top);
            runtime.deleteSession(session.id());
        } finally {
            runtime.shutdown();
        }
    }
}
