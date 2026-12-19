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
public class GreedyDecodeBench {
  static int[] seq(int n){int[] b={128000,3923,374,279,6864,315,9822,30,22559,449,1120,279,3363,836,13};int[] a=new int[n];for(int i=0;i<n;i++)a[i]=b[i%b.length];return a;}
  static int argmax(float[] v){int b=0;for(int i=1;i<v.length;i++)if(v[i]>v[b])b=i;return b;}
  static double med(List<Double> v){Collections.sort(v);return v.get(v.size()/2);}
  static double pct(List<Double> v,double p){List<Double> s=new ArrayList<>(v);Collections.sort(s);return s.get((int)Math.floor(p*(s.size()-1)));}
  record R(double wall,double cpu,long alloc,int tok){}
  static Map<String,Object> run(GpuTransformer t,TransformerConfig cfg,boolean greedy,int n) throws Exception {
    com.sun.management.ThreadMXBean tm=(com.sun.management.ThreadMXBean)ManagementFactory.getThreadMXBean();
    KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen());
    try {
      int tok;
      if(greedy) tok=t.greedyToken(seq(44),kv); else {float[] l=t.forward(seq(44),kv); tok=argmax(l);}
      for(int i=0;i<8;i++){ if(greedy) tok=t.greedyToken(new int[]{tok},kv); else {float[] l=t.forward(new int[]{tok},kv);tok=argmax(l);} }
      List<Double> walls=new ArrayList<>(), cpus=new ArrayList<>(), allocs=new ArrayList<>();
      int mismatch=0;
      for(int i=0;i<n;i++){
        long a0=tm.getCurrentThreadAllocatedBytes(); long c0=tm.getCurrentThreadCpuTime(); long t0=System.nanoTime();
        if(greedy) tok=t.greedyToken(new int[]{tok},kv); else {float[] l=t.forward(new int[]{tok},kv);tok=argmax(l);}
        long t1=System.nanoTime(); long c1=tm.getCurrentThreadCpuTime(); long a1=tm.getCurrentThreadAllocatedBytes();
        walls.add((t1-t0)/1e6); cpus.add((c1-c0)/1e6); allocs.add((double)(a1-a0));
      }
      double w=med(walls);
      Map<String,Object> m=new LinkedHashMap<>();
      m.put("mode",greedy?"greedyToken":"forwardFullLogits");
      m.put("tokens",n); m.put("wall_ms_median",Math.round(w*10000)/10000.0); m.put("wall_ms_p05",Math.round(pct(walls,0.05)*10000)/10000.0); m.put("wall_ms_p95",Math.round(pct(walls,0.95)*10000)/10000.0);
      m.put("cpu_ms_median",Math.round(med(cpus)*10000)/10000.0); m.put("alloc_bytes_median",Math.round(med(allocs)));
      m.put("decode_tps",Math.round(1000.0/w*100.0)/100.0);
      return m;
    } finally {t.releaseSession(kv);}
  }
  public static void main(String[] a) throws Throwable {
    LoadedModel model=ModelSources.open(Path.of(a[0])); TransformerConfig cfg=TransformerConfig.from(model.architecture());
    CudaBackend cuda=new CudaBackend(); GpuTransformer t=new GpuTransformer(cfg,new ModelWeights(model),cuda); t.ensureReadyForInference();
    for(int w=0;w<2;w++){KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen()); t.forward(seq(64),kv); t.releaseSession(kv);}
    int n=64;
    Map<String,Object> full=run(t,cfg,false,n);
    Map<String,Object> greedy=run(t,cfg,true,n);
    StringBuilder sb=new StringBuilder("{\"full_logits\":"+full+",\"greedy_fast\":"+greedy+",\"graphs\":"+cuda.cudaGraphsAvailable()+",\"graphsRemaining\":"+cuda.activeGraphCount()+"}");
    System.out.println("GREEDY_BENCH "+sb);
    if(a.length>1) Files.writeString(Path.of(a[1]),sb.toString());
    cuda.close();
  }
}
