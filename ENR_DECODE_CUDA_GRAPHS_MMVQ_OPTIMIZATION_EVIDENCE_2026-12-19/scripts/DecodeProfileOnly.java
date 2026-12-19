import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.GpuTransformer;
import java.nio.file.*; import java.util.*;
public class DecodeProfileOnly {
  static int[] seq(int n){ int[] b={128000,3923,374,279,6864,315,9822,30,22559,449,1120,279,3363,836,13}; int[] a=new int[n]; for(int i=0;i<n;i++) a[i]=b[i%b.length]; return a; }
  static int argmax(float[] v){int b=0;for(int i=1;i<v.length;i++)if(v[i]>v[b])b=i;return b;}
  public static void main(String[] a) throws Exception {
    LoadedModel m=ModelSources.open(Path.of(a[0])); TransformerConfig cfg=TransformerConfig.from(m.architecture());
    CudaBackend cuda=new CudaBackend(); GpuTransformer t=new GpuTransformer(cfg,new ModelWeights(m),cuda); t.ensureReadyForInference();
    for(int w=0;w<2;w++){KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen()); t.forward(seq(64),kv); t.releaseSession(kv);}
    int gen=Integer.parseInt(a[1]);
    KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen());
    float[] logits=t.forward(seq(44),kv); int tok=argmax(logits);
    // warm decode 4 unprofiled
    for(int i=0;i<4;i++){logits=t.forward(new int[]{tok},kv); tok=argmax(logits);}
    cuda.beginKernelProfile();
    long t0=System.nanoTime();
    for(int i=0;i<gen;i++){logits=t.forward(new int[]{tok},kv); tok=argmax(logits);}
    long t1=System.nanoTime();
    Map<String,double[]> p=cuda.endKernelProfile();
    double tk=0,th=0; long calls=0;
    List<Map.Entry<String,double[]>> es=new ArrayList<>(p.entrySet()); es.sort((x,y)->Double.compare(y.getValue()[1],x.getValue()[1]));
    StringBuilder ops=new StringBuilder(); boolean first=true;
    for(var e:es){calls+=(long)e.getValue()[0]; tk+=e.getValue()[1]; th+=e.getValue()[2];
      if(!first)ops.append(','); first=false;
      ops.append('"').append(e.getKey()).append("\":{\"calls\":").append((long)e.getValue()[0]).append(",\"kms\":").append(e.getValue()[1]).append(",\"hms\":").append(e.getValue()[2]).append('}');
    }
    System.out.println("{\"gen\":"+gen+",\"wall_ms\":"+((t1-t0)/1e6)+",\"calls\":"+calls+",\"kernel_ms\":"+tk+",\"host_ms\":"+th+",\"ops\":{"+ops+"}}");
    t.releaseSession(kv); cuda.close();
  }
}
