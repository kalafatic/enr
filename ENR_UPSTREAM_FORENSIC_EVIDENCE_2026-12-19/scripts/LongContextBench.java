import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.GpuTransformer;
import java.lang.management.ManagementFactory;
import java.nio.file.*;
import java.util.*;

public class LongContextBench {
  static int[] seq(int n){ int[] b={128000,3923,374,279,6864,315,9822,30,22559,449,1120,279,3363,836,13}; int[] a=new int[n]; for(int i=0;i<n;i++) a[i]=b[i%b.length]; return a; }
  static int argmax(float[] v){int b=0;for(int i=1;i<v.length;i++)if(v[i]>v[b])b=i;return b;}
  static double med(List<Double> v){Collections.sort(v);return v.get(v.size()/2);}
  static double pct(List<Double> v,double p){List<Double> s=new ArrayList<>(v);Collections.sort(s);int i=(int)Math.floor(p*(s.size()-1));return s.get(i);}
  static long vram(){try{Process p=new ProcessBuilder("nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits").redirectErrorStream(true).start();String s=new String(p.getInputStream().readAllBytes()).trim();p.waitFor();return Long.parseLong(s.split("\\R")[0].trim());}catch(Exception e){return -1;}}
  public static void main(String[] a) throws Throwable {
    LoadedModel model=ModelSources.open(Path.of(a[0])); TransformerConfig cfg=TransformerConfig.from(model.architecture());
    CudaBackend cuda=new CudaBackend(); GpuTransformer t=new GpuTransformer(cfg,new ModelWeights(model),cuda); t.ensureReadyForInference();
    boolean profile = a.length>2 && a[2].equals("profile");
    int[] ctxs;
    if(a.length>1 && !a[1].equals("-")) { String[] ps=a[1].split(","); ctxs=new int[ps.length]; for(int i=0;i<ps.length;i++)ctxs[i]=Integer.parseInt(ps[i]); }
    else ctxs=new int[]{4096,8192,16384,32768};
    // warmup short
    for(int w=0;w<2;w++){KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen()); t.forward(seq(64),kv); t.releaseSession(kv);}
    com.sun.management.ThreadMXBean tm=(com.sun.management.ThreadMXBean)ManagementFactory.getThreadMXBean();
    StringBuilder all=new StringBuilder("{\"mode\":\""+(profile?"profile":"production")+"\",\"contexts\":[");
    boolean firstCtx=true;
    for(int ctx:ctxs){
      if(!firstCtx) all.append(','); firstCtx=false;
      System.gc(); Thread.sleep(200);
      long vram0=vram();
      KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen());
      long p0=System.nanoTime();
      float[] logits=t.forward(seq(ctx),kv);
      long p1=System.nanoTime();
      int tok=argmax(logits);
      // warm decode 4 tokens (captures graph / populates split caches)
      for(int i=0;i<4;i++){logits=t.forward(new int[]{tok},kv); tok=argmax(logits);}
      int n = profile?8:32;
      List<Double> walls=new ArrayList<>(), cpus=new ArrayList<>(), allocs=new ArrayList<>();
      Map<String,double[]> prof=null;
      if(profile) cuda.beginKernelProfile();
      long d0=System.nanoTime();
      for(int i=0;i<n;i++){
        long a0=tm.getCurrentThreadAllocatedBytes(); long c0=tm.getCurrentThreadCpuTime(); long t0=System.nanoTime();
        logits=t.forward(new int[]{tok},kv); tok=argmax(logits);
        long t1=System.nanoTime(); long c1=tm.getCurrentThreadCpuTime(); long a1=tm.getCurrentThreadAllocatedBytes();
        walls.add((t1-t0)/1e6); cpus.add((c1-c0)/1e6); allocs.add((double)(a1-a0));
      }
      long d1=System.nanoTime();
      if(profile) prof=cuda.endKernelProfile();
      long vram1=vram();
      String failure=cuda.cudaGraphFailureReason();
      String failJson = failure == null ? "null" : "\"" + failure.replace("\"", "'") + "\"";
      int active=cuda.activeGraphCount();
      double totalMs=(d1-d0)/1e6;
      StringBuilder sb=new StringBuilder();
      sb.append(String.format(Locale.ROOT,"{\"context\":%d,\"prefill_ms\":%.2f,\"decode_tokens\":%d,\"decode_total_ms\":%.2f,\"decode_tps_aggregate\":%.2f,\"token_ms_median\":%.4f,\"token_ms_p05\":%.4f,\"token_ms_p95\":%.4f,\"token_ms_min\":%.4f,\"token_ms_max\":%.4f,\"cpu_ms_median\":%.4f,\"alloc_bytes_median\":%.0f,\"vram_before_mib\":%d,\"vram_after_mib\":%d,\"active_graphs\":%d,\"graph_failure\":%s",
        ctx,(p1-p0)/1e6,n,totalMs,n*1000.0/totalMs,med(walls),pct(walls,0.05),pct(walls,0.95),Collections.min(walls),Collections.max(walls),med(cpus),med(allocs),vram0,vram1,active,failJson));
      if(prof!=null){
        double tk=0,th=0; long calls=0; List<Map.Entry<String,double[]>> es=new ArrayList<>(prof.entrySet()); es.sort((x,y)->Double.compare(y.getValue()[1],x.getValue()[1]));
        sb.append(",\"calls\":").append((long)es.stream().mapToLong(e->(long)e.getValue()[0]).sum());
        sb.append(",\"ops\":{");
        boolean first=true;
        for(var e:es){ calls+=(long)e.getValue()[0]; tk+=e.getValue()[1]; th+=e.getValue()[2]; if(!first)sb.append(','); first=false;
          sb.append('"').append(e.getKey()).append("\":{\"calls\":").append((long)e.getValue()[0]).append(",\"kms\":").append(e.getValue()[1]).append(",\"hms\":").append(e.getValue()[2]).append('}');
        }
        sb.append("},\"kernel_ms\":").append(tk).append(",\"host_ms\":").append(th);
      }
      sb.append('}');
      all.append(sb);
      System.out.println("CTX_DONE "+ctx+" "+sb);
      t.releaseSession(kv);
      kv.clear();
      System.gc(); Thread.sleep(300);
    }
    all.append("]}");
    System.out.println("LONGCTX_JSON "+all);
    if(a.length>3) Files.writeString(Path.of(a[3]),all.toString());
    cuda.close();
  }
}
