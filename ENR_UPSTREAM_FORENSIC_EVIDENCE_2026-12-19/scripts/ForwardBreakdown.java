import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.GpuTransformer;
import java.lang.management.ManagementFactory;
import java.lang.reflect.*;
import java.nio.file.*;
import java.util.*;
public class ForwardBreakdown {
  static int[] seq(int n){ int[] b={128000,3923,374,279,6864,315,9822,30,22559,449,1120,279,3363,836,13}; int[] a=new int[n]; for(int i=0;i<n;i++) a[i]=b[i%b.length]; return a; }
  static int argmax(float[] v){int b=0;for(int i=1;i<v.length;i++)if(v[i]>v[b])b=i;return b;}
  static double med(List<Double> v){Collections.sort(v);return v.get(v.size()/2);}
  public static void main(String[] a) throws Throwable {
    LoadedModel model=ModelSources.open(Path.of(a[0])); TransformerConfig cfg=TransformerConfig.from(model.architecture());
    CudaBackend cuda=new CudaBackend(); GpuTransformer t=new GpuTransformer(cfg,new ModelWeights(model),cuda); t.ensureReadyForInference();
    com.sun.management.ThreadMXBean tm=(com.sun.management.ThreadMXBean)ManagementFactory.getThreadMXBean();
    for(int w=0;w<2;w++){KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen()); t.forward(seq(64),kv); t.releaseSession(kv);}
    KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen());
    float[] logits=t.forward(seq(44),kv); int tok=argmax(logits);
    for(int i=0;i<4;i++){logits=t.forward(new int[]{tok},kv); tok=argmax(logits);}
    int n=64; List<Double> walls=new ArrayList<>(), cpus=new ArrayList<>(), allocs=new ArrayList<>();
    int maxGraphs=0; String failure=null;
    // warmup graph capture already done by 4 tokens if graphs enabled
    for(int i=0;i<n;i++){
      long a0=tm.getCurrentThreadAllocatedBytes();
      long c0=tm.getCurrentThreadCpuTime();
      long t0=System.nanoTime();
      logits=t.forward(new int[]{tok},kv); tok=argmax(logits);
      long t1=System.nanoTime();
      long c1=tm.getCurrentThreadCpuTime();
      long a1=tm.getCurrentThreadAllocatedBytes();
      walls.add((t1-t0)/1e6); cpus.add((c1-c0)/1e6); allocs.add((double)(a1-a0));
      maxGraphs=Math.max(maxGraphs,cuda.activeGraphCount());
    }
    failure=cuda.cudaGraphFailureReason();
    double wall=med(walls), cpu=med(cpus), alloc=med(allocs);
    String out=String.format(Locale.ROOT,"{\"graphs_enabled\":%s,\"mmvq_effective\":%s,\"wall_ms_per_token_median\":%.4f,\"cpu_time_ms_per_token_median\":%.4f,\"java_alloc_bytes_per_token_median\":%.0f,\"decode_tps\":%.2f,\"max_active_graphs\":%d,\"graph_failure\":%s}",
      cuda.cudaGraphsAvailable(), System.getProperty("enr.decode.mmvq","default-true"), wall, cpu, alloc, 1000.0/wall, maxGraphs, failure==null?"null":("\""+failure.replace("\"","'")+"\""));
    System.out.println(out);
    if(a.length>1) Files.writeString(Path.of(a[1]),out);
    t.releaseSession(kv); cuda.close();
  }
}
