import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.GpuTransformer;
import java.nio.file.*;
import java.util.*;
public class EnrProfilePrefill {
  static int[] seq(int n){ int[] base={128000,3923,374,279,6864,315,9822,30,22559,449,1120,279,3363,836,13}; int[] a=new int[n]; for(int i=0;i<n;i++) a[i]=base[i%base.length]; return a; }
  static String run(CudaBackend cuda,GpuTransformer t,TransformerConfig cfg,int promptLen) throws Exception {
    KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen());
    cuda.beginKernelProfile();
    long t0=System.nanoTime(); t.forward(seq(promptLen),kv); long t1=System.nanoTime();
    Map<String,double[]> p=cuda.endKernelProfile(); t.releaseSession(kv);
    double totalKernel=0,totalHost=0; long totalCalls=0;
    StringBuilder ops=new StringBuilder();
    List<Map.Entry<String,double[]>> es=new ArrayList<>(p.entrySet()); es.sort((a,b)->Double.compare(b.getValue()[1],a.getValue()[1]));
    boolean first=true;
    for(Map.Entry<String,double[]> e:es){ totalCalls+=(long)e.getValue()[0]; totalKernel+=e.getValue()[1]; totalHost+=e.getValue()[2]; if(!first) ops.append(','); first=false; ops.append('"').append(e.getKey()).append("\":{\"calls\":").append((long)e.getValue()[0]).append(",\"kms\":").append(e.getValue()[1]).append(",\"hms\":").append(e.getValue()[2]).append('}'); }
    return "{\"prompt\":\""+promptLen+"\",\"wall_ms\":"+((t1-t0)/1e6)+",\"calls\":"+totalCalls+",\"kernel_ms\":"+totalKernel+",\"host_ms\":"+totalHost+",\"ops\":{"+ops+"}}";
  }
  public static void main(String[] a) throws Exception {
    LoadedModel m=ModelSources.open(Path.of(a[0])); TransformerConfig cfg=TransformerConfig.from(m.architecture());
    CudaBackend cuda=new CudaBackend(); GpuTransformer t=new GpuTransformer(cfg,new ModelWeights(m),cuda); t.ensureReadyForInference();
    KVCache w=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen()); t.forward(seq(64),w); t.releaseSession(w);
    StringBuilder out=new StringBuilder("["); int i=0; for(String s:a[1].split(",")){ if(i++>0) out.append(','); out.append(run(cuda,t,cfg,Integer.parseInt(s))); } out.append("]");
    Files.writeString(Path.of(a[2]),out.toString()); System.out.println("OK "+a[2]); cuda.close();
  }
}
