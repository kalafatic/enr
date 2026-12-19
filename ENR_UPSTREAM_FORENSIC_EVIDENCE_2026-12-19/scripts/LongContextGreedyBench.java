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
public class LongContextGreedyBench {
  static int[] seq(int n){int[] b={128000,3923,374,279,6864,315,9822,30,22559,449,1120,279,3363,836,13};int[] a=new int[n];for(int i=0;i<n;i++)a[i]=b[i%b.length];return a;}
  static double med(List<Double> v){Collections.sort(v);return v.get(v.size()/2);}
  static double pct(List<Double> v,double p){List<Double> s=new ArrayList<>(v);Collections.sort(s);return s.get((int)Math.floor(p*(s.size()-1)));}
  static long vram(){try{Process p=new ProcessBuilder("nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits").redirectErrorStream(true).start();String s=new String(p.getInputStream().readAllBytes()).trim();p.waitFor();return Long.parseLong(s.split("\\R")[0].trim());}catch(Exception e){return -1;}}
  public static void main(String[] a) throws Throwable {
    LoadedModel model=ModelSources.open(Path.of(a[0])); TransformerConfig cfg=TransformerConfig.from(model.architecture());
    CudaBackend cuda=new CudaBackend(); GpuTransformer t=new GpuTransformer(cfg,new ModelWeights(model),cuda); t.ensureReadyForInference();
    String[] ps=a.length>1&&!a[1].equals("-")?a[1].split(","):new String[]{"4096","8192","16384","32768"};
    int n=32;
    com.sun.management.ThreadMXBean tm=(com.sun.management.ThreadMXBean)ManagementFactory.getThreadMXBean();
    StringBuilder all=new StringBuilder("{\"mode\":\"greedyToken\",\"contexts\":["); boolean firstCtx=true;
    for(String sp:ps){int ctx=Integer.parseInt(sp); if(!firstCtx)all.append(','); firstCtx=false;
      long v0=vram(); KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen());
      long p0=System.nanoTime(); int tok=t.greedyToken(seq(ctx),kv); long p1=System.nanoTime();
      for(int i=0;i<4;i++) tok=t.greedyToken(new int[]{tok},kv);
      List<Double> walls=new ArrayList<>(), cpus=new ArrayList<>(), allocs=new ArrayList<>();
      long d0=System.nanoTime();
      for(int i=0;i<n;i++){long a0=tm.getCurrentThreadAllocatedBytes();long c0=tm.getCurrentThreadCpuTime();long t0=System.nanoTime();
        tok=t.greedyToken(new int[]{tok},kv); long t1=System.nanoTime(); long c1=tm.getCurrentThreadCpuTime(); long a1=tm.getCurrentThreadAllocatedBytes();
        walls.add((t1-t0)/1e6); cpus.add((c1-c0)/1e6); allocs.add((double)(a1-a0));}
      long d1=System.nanoTime(); long v1=vram(); double total=(d1-d0)/1e6; double w=med(walls);
      all.append(String.format(Locale.ROOT,"{\"context\":%d,\"prefill_ms\":%.2f,\"decode_tokens\":%d,\"decode_total_ms\":%.2f,\"decode_tps_aggregate\":%.2f,\"token_ms_median\":%.4f,\"token_ms_p05\":%.4f,\"token_ms_p95\":%.4f,\"cpu_ms_median\":%.4f,\"alloc_bytes_median\":%.0f,\"vram_before_mib\":%d,\"vram_after_mib\":%d,\"active_graphs\":%d,\"graph_failure\":\"%s\"}",
        ctx,(p1-p0)/1e6,n,total,n*1000.0/total,w,pct(walls,0.05),pct(walls,0.95),med(cpus),med(allocs),v0,v1,cuda.activeGraphCount(),cuda.cudaGraphFailureReason()==null?"":cuda.cudaGraphFailureReason().replace("\"","'")));
      System.out.println("GREEDY_LONGCTX "+ctx+" tps="+String.format(Locale.ROOT,"%.2f",n*1000.0/total)+" med="+String.format(Locale.ROOT,"%.3f",w)+" p95="+String.format(Locale.ROOT,"%.3f",pct(walls,0.95)));
      t.releaseSession(kv); kv.clear(); System.gc(); Thread.sleep(200);
    }
    all.append("]}"); System.out.println("GREEDY_LONGCTX_JSON "+all);
    if(a.length>2) Files.writeString(Path.of(a[2]),all.toString());
    cuda.close();
  }
}
