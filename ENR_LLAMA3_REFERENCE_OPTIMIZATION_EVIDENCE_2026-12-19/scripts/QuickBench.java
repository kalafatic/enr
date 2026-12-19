import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.GpuTransformer;
import java.nio.file.*;
import java.util.*;
public class QuickBench {
  static int[] seq(int n){ int[] b={128000,3923,374,279,6864,315,9822,30,22559,449,1120,279,3363,836,13}; int[] a=new int[n]; for(int i=0;i<n;i++) a[i]=b[i%b.length]; return a; }
  static int argmax(float[] v){int b=0;for(int i=1;i<v.length;i++)if(v[i]>v[b])b=i;return b;}
  static double med(List<Double> v){Collections.sort(v);return v.get(v.size()/2);}
  public static void main(String[] a) throws Exception {
    LoadedModel m=ModelSources.open(Path.of(a[0])); TransformerConfig cfg=TransformerConfig.from(m.architecture());
    CudaBackend cuda=new CudaBackend(); GpuTransformer t=new GpuTransformer(cfg,new ModelWeights(m),cuda); t.ensureReadyForInference();
    for(int w=0;w<2;w++){KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen()); t.forward(seq(64),kv); t.releaseSession(kv);}
    StringBuilder sb=new StringBuilder();
    for(int size: new int[]{128,256,512}){
      List<Double> tps=new ArrayList<>();
      for(int r=0;r<5;r++){
        KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen());
        int n=size; int[] ids=seq(n);
        long t0=System.nanoTime(); float[] logits=t.forward(ids,kv); long t1=System.nanoTime(); t.releaseSession(kv);
        double ms=(t1-t0)/1e6; tps.add(n*1000.0/ms);
      }
      sb.append("prefill"+size+"="+String.format(Locale.ROOT,"%.1f",med(tps))+" tok/s ");
    }
    for(int len: new int[]{128,256}){
      List<Double> tps=new ArrayList<>();
      for(int r=0;r<4;r++){
        KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen());
        float[] logits=t.forward(seq(44),kv); int tok=argmax(logits);
        long t0=System.nanoTime();
        for(int i=0;i<len;i++){ logits=t.forward(new int[]{tok},kv); tok=argmax(logits); }
        long t1=System.nanoTime(); t.releaseSession(kv);
        double ms=(t1-t0)/1e6; tps.add(len*1000.0/ms);
      }
      sb.append("decode"+len+"="+String.format(Locale.ROOT,"%.1f",med(tps))+" tok/s ");
    }
    System.out.println(sb);
    cuda.close();
  }
}
