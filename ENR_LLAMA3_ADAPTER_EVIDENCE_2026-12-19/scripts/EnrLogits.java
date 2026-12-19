import ai.enr.compute.cuda.CudaBackend;
import ai.enr.compute.cpu.CpuBackend;
import ai.enr.inference.Transformer;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.GpuTransformer;
import java.io.*;
import java.nio.*;
import java.nio.file.*;
import java.util.*;
public class EnrLogits {
  public static void main(String[] a) throws Exception {
    String modelPath=a[0], csv=a[1], outPath=a[2]; String mode=a.length>3?a[3]:"fused";
    String[] parts=csv.split(","); int[] ids=new int[parts.length]; for(int i=0;i<parts.length;i++) ids[i]=Integer.parseInt(parts[i].trim());
    LoadedModel model=ModelSources.open(Path.of(modelPath));
    TransformerConfig cfg=TransformerConfig.from(model.architecture());
    KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),Math.max(cfg.maxSeqLen(),1));
    float[] logits; double ms; String backendName;
    if(mode.equals("cpu")){
        CpuBackend cpu=new CpuBackend(); Transformer tr=new Transformer(cfg,new ModelWeights(model),cpu);
        long t0=System.nanoTime(); logits=tr.forward(ids,kv); ms=(System.nanoTime()-t0)/1e6; backendName="cpu"; cpu.close();
    } else {
        CudaBackend cuda=new CudaBackend(); GpuTransformer t=new GpuTransformer(cfg,new ModelWeights(model),cuda);
        if(!t.fused()) throw new IllegalStateException("not fused: "+t.fallbackReason());
        t.ensureReadyForInference();
        long t0=System.nanoTime();
        if(mode.equals("sequential")) logits=t.forwardSequential(ids,kv); else logits=t.forward(ids,kv);
        ms=(System.nanoTime()-t0)/1e6; t.releaseSession(kv); backendName="fused_cuda"; cuda.close();
    }
    ByteBuffer bb=ByteBuffer.allocate(logits.length*4).order(ByteOrder.LITTLE_ENDIAN); for(float f:logits) bb.putFloat(f); Files.write(Path.of(outPath),bb.array());
    int argmax=0; for(int i=1;i<logits.length;i++) if(logits[i]>logits[argmax]) argmax=i;
    Integer[] idx=new Integer[logits.length]; for(int i=0;i<idx.length;i++) idx[i]=i;
    Arrays.sort(idx,(x,y)->Float.compare(logits[y],logits[x]));
    StringBuilder sb=new StringBuilder();
    sb.append("{\"engine\":\"enr_logits\",\"n_tokens\":").append(ids.length).append(",\"n_vocab\":").append(logits.length)
      .append(",\"argmax\":").append(argmax).append(",\"top5\":[");
    for(int i=0;i<5;i++){ if(i>0) sb.append(','); sb.append("{\"id\":").append(idx[i]).append(",\"logit\":").append(logits[idx[i]]).append('}'); }
    sb.append("],\"decode_ms\":").append(ms).append(",\"backend\":\"").append(backendName).append("\",\"mode\":\"").append(mode).append("\"}");
    System.out.println(sb);
  }
}
