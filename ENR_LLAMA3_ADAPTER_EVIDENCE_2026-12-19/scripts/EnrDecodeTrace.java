import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.*;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.GpuTransformer;
import java.nio.*; import java.nio.file.*; import java.util.*;
public class EnrDecodeTrace {
 static int argmax(float[] x){int k=0;for(int i=1;i<x.length;i++)if(x[i]>x[k])k=i;return k;}
 public static void main(String[] a) throws Exception {
  LoadedModel m=ModelSources.open(Path.of(a[0])); TransformerConfig c=TransformerConfig.from(m.architecture());
  CudaBackend cuda=new CudaBackend(); GpuTransformer t=new GpuTransformer(c,new ModelWeights(m),cuda); t.ensureReadyForInference();
  KVCache kv=new KVCache(c.numBlocks(),c.numKvHeads(),c.headDim(),c.maxSeqLen());
  int[] prompt={128000,3923,374,279,6864,315,9822,30,22559,449,1120,279,3363,836,13};
  float[] logits=t.forward(prompt,kv); int tok=argmax(logits);
  int n=Integer.parseInt(a[2]); StringBuilder seq=new StringBuilder(); seq.append(tok);
  ByteBuffer bb=ByteBuffer.allocate(logits.length*4*n).order(ByteOrder.LITTLE_ENDIAN); bb.putFloat(logits[0]); // just marker
  List<Float> top1=new ArrayList<>(); top1.add(logits[tok]);
  for(int i=0;i<n;i++){ logits=t.forward(new int[]{tok},kv); tok=argmax(logits); seq.append(',').append(tok); top1.add(logits[tok]); }
  Files.writeString(Path.of(a[1]),seq.toString()+"\n"+top1.toString());
  System.out.println("OK "+a[1]+" last="+tok); t.releaseSession(kv); cuda.close();
 }
}
