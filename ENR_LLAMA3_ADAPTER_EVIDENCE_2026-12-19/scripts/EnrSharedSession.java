import ai.enr.inference.sample.SamplingConfig;
import ai.enr.runtime.*;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;
public class EnrSharedSession {
  public static void main(String[] a) throws Exception {
    RuntimeConfig cfg=RuntimeConfig.builder().preferredBackend("cuda").allowCudaFallback(false).maxConcurrentSessions(16).defaultMaxTokens(8).requestTimeoutSeconds(120).build();
    EnrRuntime rt=new EnrRuntime(cfg);
    try{
      ModelInstance m=rt.loadModel(Path.of(a[0]),"llama-audit","cuda");
      var s=rt.createSession(m.id());
      ExecutorService pool=Executors.newVirtualThreadPerTaskExecutor();
      CountDownLatch go=new CountDownLatch(1);
      List<Future<EnrRuntime.TextResult>> fs=new ArrayList<>();
      for(int i=0;i<2;i++){ final int k=i; fs.add(pool.submit(()->{ go.await(); var d=EnrRuntime.InferenceOptions.defaults(); var o=new EnrRuntime.InferenceOptions(8,new SamplingConfig(0f,1f,0,1f,0f,0f,42L),Set.of(),s.id(),120); return rt.infer(m.id(),"SharedSession request "+k+": hello",o,null); })); }
      go.countDown();
      StringBuilder out=new StringBuilder("{\"session_id\":\""+s.id()+"\",\"results\":[");
      boolean first=true; long t0=System.currentTimeMillis();
      for(Future<EnrRuntime.TextResult> f:fs){ var r=f.get(120,TimeUnit.SECONDS); if(!first) out.append(','); first=false; out.append("{\"reason\":\"").append(r.reason()).append("\",\"error\":").append(r.error()==null?"null":"\""+r.error().replace("\"","'")+"\"").append(",\"generated_tokens\":").append(r.generatedTokens()).append(",\"prompt_tokens\":").append(r.promptTokens()).append("}"); }
      pool.shutdown();
      out.append("],\"wall_ms\":").append(System.currentTimeMillis()-t0).append(",\"context_length\":").append(s.contextLength()).append(",\"live_sessions\":").append(rt.sessions().liveCount()).append("}");
      Files.writeString(Path.of(a[1]),out.toString()); System.out.println(out);
      rt.deleteSession(s.id()); rt.unloadModel(m.id(),false);
    } finally { rt.shutdown(); }
  }
}
