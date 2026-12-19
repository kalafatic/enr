import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.GpuTransformer;
import java.nio.file.*;
import java.util.*;
public class GraphDecodeBench {
  static int[] seq(int n){ int[] b={128000,3923,374,279,6864,315,9822,30,22559,449,1120,279,3363,836,13}; int[] a=new int[n]; for(int i=0;i<n;i++) a[i]=b[i%b.length]; return a; }
  static int argmax(float[] v){int b=0;for(int i=1;i<v.length;i++)if(v[i]>v[b])b=i;return b;}
  static double med(List<Double> v){Collections.sort(v);return v.get(v.size()/2);}
  public static void main(String[] a) throws Exception {
    LoadedModel m=ModelSources.open(Path.of(a[0])); TransformerConfig cfg=TransformerConfig.from(m.architecture());
    CudaBackend cuda=new CudaBackend(); GpuTransformer t=new GpuTransformer(cfg,new ModelWeights(m),cuda); t.ensureReadyForInference();
    for(int w=0;w<2;w++){KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen()); t.forward(seq(64),kv); t.releaseSession(kv);}
    int[] sizes={32,128,256,512,1024};
    int[] reps={7,7,7,5,5};
    StringBuilder sb=new StringBuilder();
    sb.append("{\"graphsBackend\":").append(cuda.cudaGraphsAvailable()).append(",\"results\":{");
    boolean first=true;
    for(int si=0;si<sizes.length;si++){
      int size=sizes[si]; List<Double> tps=new ArrayList<>();
      List<Double> firstTokens=null;
      for(int r=0;r<reps[si];r++){
        KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen());
        float[] logits=t.forward(seq(44),kv); int tok=argmax(logits);
        long t0=System.nanoTime();
        if(r==0) firstTokens=new ArrayList<>();
        for(int i=0;i<size;i++){
          long tt0=System.nanoTime();
          logits=t.forward(new int[]{tok},kv); tok=argmax(logits);
          if(r==0 && i<8) firstTokens.add((System.nanoTime()-tt0)/1e6);
        }
        long t1=System.nanoTime(); t.releaseSession(kv);
        double ms=(t1-t0)/1e6; tps.add(size*1000.0/ms);
      }
      if(!first){sb.append(',');} first=false;
      sb.append("\"").append(size).append("\":{\"median_tps\":").append(String.format(Locale.ROOT,"%.2f",med(tps))).append(",\"tps\":[");
      for(int i=0;i<tps.size();i++){ if(i>0)sb.append(','); sb.append(String.format(Locale.ROOT,"%.2f",tps.get(i))); }
      sb.append("],\"first_token_ms\":[");
      for(int i=0;i<firstTokens.size();i++){ if(i>0)sb.append(','); sb.append(String.format(Locale.ROOT,"%.3f",firstTokens.get(i))); }
      sb.append("]}");
    }
    sb.append("},\"graphsRemaining\":").append(cuda.activeGraphCount()).append(",\"graphFailure\":\"").append(cuda.cudaGraphFailureReason()==null?"":cuda.cudaGraphFailureReason().replace("\"","'")).append("\"}");
    String txt=sb.toString();
    if(a.length>1) Files.writeString(Path.of(a[1]),txt);
    System.out.println(txt);
    cuda.close();
  }
}
