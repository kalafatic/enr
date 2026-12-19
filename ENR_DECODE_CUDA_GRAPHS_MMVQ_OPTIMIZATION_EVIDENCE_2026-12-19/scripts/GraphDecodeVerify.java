import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.GpuTransformer;
import java.lang.reflect.*;
import java.nio.file.*;
import java.util.*;
public class GraphDecodeVerify {
  static int[] seq(int n){ int[] b={128000,3923,374,279,6864,315,9822,30,22559,449,1120,279,3363,836,13}; int[] a=new int[n]; for(int i=0;i<n;i++) a[i]=b[i%b.length]; return a; }
  static int argmax(float[] v){int b=0;for(int i=1;i<v.length;i++)if(v[i]>v[b])b=i;return b;}
  static long hash(float[] v){long h=1469598103934665603L; for(float f:v){int x=Float.floatToRawIntBits(f); h^=x; h*=1099511628211L;} return h;}
  public static void main(String[] a) throws Throwable {
    LoadedModel m=ModelSources.open(Path.of(a[0])); TransformerConfig cfg=TransformerConfig.from(m.architecture());
    CudaBackend cuda=new CudaBackend(); GpuTransformer t=new GpuTransformer(cfg,new ModelWeights(m),cuda); t.ensureReadyForInference();
    System.out.println("graphsEnabledBackend="+cuda.cudaGraphsAvailable());
    // warmup
    for(int w=0;w<2;w++){KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen()); t.forward(seq(64),kv); t.releaseSession(kv);}
    // Run different prompt lengths and generation lengths; capture tokens/logits hashes.
    int[] genLens={8,32,128};
    int[] promptLens={44,17,200};
    StringBuilder out=new StringBuilder("{");
    boolean first=true;
    for(int pi=0;pi<genLens.length;pi++){
      int promptLen=promptLens[pi], gen=genLens[pi];
      KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen());
      long t0=System.nanoTime();
      float[] logits=t.forward(seq(promptLen),kv);
      int tok=argmax(logits);
      StringBuilder toks=new StringBuilder();
      float lastSum=0; long lastHash=0;
      for(int i=0;i<gen;i++){
        logits=t.forward(new int[]{tok},kv);
        tok=argmax(logits); toks.append(tok).append(',');
        lastHash=hash(logits); lastSum=logits[0];
      }
      long t1=System.nanoTime();
      int graphs=cuda.activeGraphCount();
      String reason=cuda.cudaGraphFailureReason();
      t.releaseSession(kv);
      int graphsAfter=cuda.activeGraphCount();
      if(!first) out.append(','); first=false;
      out.append("\"case_").append(pi).append("\":{\"prompt\":").append(promptLen).append(",\"gen\":").append(gen)
         .append(",\"ms\":").append((t1-t0)/1e6).append(",\"tokens\":\"").append(toks).append("\",\"lastHash\":").append(lastHash)
         .append(",\"lastSum\":").append(lastSum).append(",\"graphsDuring\":").append(graphs)
         .append(",\"graphsAfter\":").append(graphsAfter).append(",\"reason\":").append(reason==null?"null":("\""+reason.replace("\"","'")+"\""))
         .append("}");
    }
    out.append("}");
    String txt=out.toString();
    System.out.println(txt);
    if(a.length>1) Files.writeString(Path.of(a[1]),txt);
    t.releaseAllSessions(); cuda.close();
  }
}
