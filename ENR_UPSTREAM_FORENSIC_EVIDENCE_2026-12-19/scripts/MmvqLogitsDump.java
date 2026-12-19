import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.GpuTransformer;
import java.io.*; import java.nio.file.*; import java.util.*;
public class MmvqLogitsDump {
  static int[] seq(int n){ int[] b={128000,3923,374,279,6864,315,9822,30,22559,449,1120,279,3363,836,13}; int[] a=new int[n]; for(int i=0;i<n;i++) a[i]=b[i%b.length]; return a; }
  static int argmax(float[] v){int b=0;for(int i=1;i<v.length;i++)if(v[i]>v[b])b=i;return b;}
  public static void main(String[] a) throws Throwable {
    LoadedModel m=ModelSources.open(Path.of(a[0])); TransformerConfig cfg=TransformerConfig.from(m.architecture());
    CudaBackend cuda=new CudaBackend(); GpuTransformer t=new GpuTransformer(cfg,new ModelWeights(m),cuda); t.ensureReadyForInference();
    for(int w=0;w<2;w++){KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen()); t.forward(seq(64),kv); t.releaseSession(kv);}
    int[][] cases={{44,0},{44,100},{17,64},{200,50}};
    try(DataOutputStream out=new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(Path.of(a[1]))))){
      out.writeInt(cases.length);
      for(int[] c:cases){
        int p=c[0], g=c[1];
        KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen());
        float[] logits=t.forward(seq(p),kv);
        int tok=argmax(logits);
        List<Integer> toks=new ArrayList<>();
        for(int i=0;i<g;i++){
          logits=t.forward(new int[]{tok},kv); tok=argmax(logits); toks.add(tok);
        }
        out.writeInt(p); out.writeInt(g); out.writeInt(logits.length);
        for(float f:logits) out.writeFloat(f);
        out.writeInt(toks.size()); for(int x:toks) out.writeInt(x);
        t.releaseSession(kv);
      }
    }
    System.out.println("dump_ok "+a[1]);
    cuda.close();
  }
}
