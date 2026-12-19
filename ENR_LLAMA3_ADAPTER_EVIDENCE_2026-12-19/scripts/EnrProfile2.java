import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.GpuTransformer;
import java.nio.file.*;
import java.util.*;
public class EnrProfile2 {
  static int[] seq(int n){ int[] base={128000,3923,374,279,6864,315,9822,30,22559,449,1120,279,3363,836,13}; int[] a=new int[n]; for(int i=0;i<n;i++) a[i]=base[i%base.length]; return a; }
  static String profileCase(CudaBackend cuda,GpuTransformer t,TransformerConfig cfg,String name,int promptLen,int genLen) throws Exception {
    KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen());
    cuda.beginKernelProfile();
    long t0=System.nanoTime(); float[] logits=t.forward(seq(promptLen),kv); long t1=System.nanoTime();
    int tok=0; for(int i=1;i<logits.length;i++) if(logits[i]>logits[tok]) tok=i;
    for(int i=0;i<genLen;i++){ logits=t.forward(new int[]{tok},kv); tok=0; for(int j=1;j<logits.length;j++) if(logits[j]>logits[tok]) tok=j; }
    long t2=System.nanoTime();
    Map<String,double[]> p=cuda.endKernelProfile();
    t.releaseSession(kv);
    double totalKernel=0,totalHost=0; long totalCalls=0;
    for(double[] v:p.values()){ totalCalls+=(long)v[0]; totalKernel+=v[1]; totalHost+=v[2]; }
    StringBuilder sb=new StringBuilder();
    sb.append("{\"name\":\"").append(name).append("\",\"prompt_len\":").append(promptLen).append(",\"gen_len\":").append(genLen)
      .append(",\"prefill_wall_ms\":").append((t1-t0)/1e6).append(",\"decode_wall_ms\":").append((t2-t1)/1e6)
      .append(",\"total_calls\":").append(totalCalls).append(",\"sum_kernel_ms\":").append(totalKernel).append(",\"sum_host_launch_ms\":").append(totalHost).append(",\"ops\":{");
    boolean first=true;
    List<Map.Entry<String,double[]>> es=new ArrayList<>(p.entrySet()); es.sort((a,b)->Double.compare(b.getValue()[1],a.getValue()[1]));
    for(Map.Entry<String,double[]> e:es){ if(!first) sb.append(','); first=false; double[] v=e.getValue(); sb.append('\"').append(e.getKey()).append("\":{\"calls\":").append((long)v[0]).append(",\"kernel_ms\":").append(v[1]).append(",\"host_launch_ms\":").append(v[2]).append('}'); }
    sb.append("}}"); return sb.toString();
  }
  public static void main(String[] a) throws Exception {
    LoadedModel m=ModelSources.open(Path.of(a[0])); TransformerConfig cfg=TransformerConfig.from(m.architecture());
    CudaBackend cuda=new CudaBackend(); GpuTransformer t=new GpuTransformer(cfg,new ModelWeights(m),cuda); t.ensureReadyForInference();
    KVCache w=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen()); t.forward(seq(64),w); t.releaseSession(w);
    StringBuilder out=new StringBuilder("[\n");
    out.append(profileCase(cuda,t,cfg,"prefill512",512,0)).append(",\n");
    out.append(profileCase(cuda,t,cfg,"prefill2048",2048,0)).append(",\n");
    out.append(profileCase(cuda,t,cfg,"prefill8192",8192,0)).append(",\n");
    out.append(profileCase(cuda,t,cfg,"decode128",44,128)).append(",\n");
    out.append(profileCase(cuda,t,cfg,"decode512",44,512)).append(",\n");
    out.append(profileCase(cuda,t,cfg,"decode1024",44,1024)).append("\n]");
    Files.writeString(Path.of(a[1]),out.toString());
    System.out.println("ENR_PROFILE2_OK "+a[1]);
    cuda.close();
  }
}
