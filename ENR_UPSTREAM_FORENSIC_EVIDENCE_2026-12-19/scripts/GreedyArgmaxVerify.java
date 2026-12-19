import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.GpuTransformer;
import java.nio.file.*;
import java.util.*;

public class GreedyArgmaxVerify {
  static int[] seq(int n){int[] b={128000,3923,374,279,6864,315,9822,30,22559,449,1120,279,3363,836,13};int[] a=new int[n];for(int i=0;i<n;i++)a[i]=b[i%b.length];return a;}
  static int argmax(float[] v){int b=0;for(int i=1;i<v.length;i++)if(v[i]>v[b])b=i;return b;}
  public static void main(String[] a) throws Throwable {
    LoadedModel model=ModelSources.open(Path.of(a[0])); TransformerConfig cfg=TransformerConfig.from(model.architecture());
    CudaBackend cuda=new CudaBackend(); GpuTransformer t=new GpuTransformer(cfg,new ModelWeights(model),cuda); t.ensureReadyForInference();
    for(int w=0;w<2;w++){KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen()); t.forward(seq(64),kv); t.releaseSession(kv);}
    int[][] cases={{44,64},{17,128},{200,96}};
    StringBuilder out=new StringBuilder(); out.append("{\"graphsEnabledBackend\":").append(cuda.cudaGraphsAvailable()).append(",\"supportsGreedy\":").append(t.supportsGreedyToken()).append(",\"cases\":[");
    boolean first=true;
    for(int[] c:cases){
      int pl=c[0], gen=c[1];
      KVCache kvG=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen());
      KVCache kvF=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen());
      int tokG=t.greedyToken(seq(pl),kvG); float[] lF=t.forward(seq(pl),kvF); int tokF=argmax(lF);
      List<Integer> g=new ArrayList<>(), f=new ArrayList<>();
      int mismatches=tokG==tokF?0:1; double maxLogitDiff=0;
      for(int i=0;i<gen;i++){
        g.add(tokG); f.add(tokF);
        if(tokG!=tokF) mismatches++;
        if(i+1<gen){ tokG=t.greedyToken(new int[]{tokG},kvG); lF=t.forward(new int[]{tokF},kvF); tokF=argmax(lF);}
      }
      float[] lastG=t.lastLogits(kvG);
      if(lastG==null||lF==null) maxLogitDiff=Double.NaN;
      else { for(int j=0;j<lastG.length;j++) maxLogitDiff=Math.max(maxLogitDiff,Math.abs(lastG[j]-lF[j])); }
      out.append(first?"":","); first=false;
      out.append(String.format(Locale.ROOT,"{\"prompt\":%d,\"gen\":%d,\"mismatches\":%d,\"token0G\":%d,\"token0F\":%d,\"lastLogitsMaxDiff\":%.9g,\"lastTokenG\":%d,\"lastTokenF\":%d}",pl,gen,mismatches,g.get(0),f.get(0),maxLogitDiff,g.get(g.size()-1),f.get(f.size()-1)));
      System.out.println("CASE prompt="+pl+" gen="+gen+" mismatches="+mismatches+" lastLogitsMaxDiff="+maxLogitDiff);
      t.releaseSession(kvG); t.releaseSession(kvF);
    }
    out.append("],\"graphsRemaining\":").append(cuda.activeGraphCount()).append(",\"graphFailure\":\"").append(cuda.cudaGraphFailureReason()==null?"":cuda.cudaGraphFailureReason()).append("\"}");
    System.out.println("GREEDY_VERIFY "+out);
    if(a.length>1) Files.writeString(Path.of(a[1]),out.toString());
    cuda.close();
  }
}
