import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.GpuTransformer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

public class EnrEngineBench {
    static long now(){ return System.nanoTime(); }
    static double ms(long dt){ return dt/1_000_000.0; }
    static int[] seq(int n){
        int[] base={128000,3923,374,279,6864,315,9822,30,22559,449,1120,279,3363,836,13};
        int[] a=new int[n];
        for(int i=0;i<n;i++) a[i]=base[i%base.length];
        return a;
    }
    static int argmax(float[] v){ int b=0; for(int i=1;i<v.length;i++) if(v[i]>v[b]) b=i; return b; }
    public static void main(String[] args) throws Exception {
        Path modelPath=Path.of(args[0]); Path out=Path.of(args[1]);
        long load0=now();
        LoadedModel model=ModelSources.open(modelPath);
        TransformerConfig cfg=TransformerConfig.from(model.architecture());
        CudaBackend cuda=new CudaBackend();
        GpuTransformer t=new GpuTransformer(cfg,new ModelWeights(model),cuda);
        if(!t.fused()) throw new IllegalStateException("not fused: "+t.fallbackReason());
        t.ensureReadyForInference();
        double loadMs=ms(now()-load0);
        List<String> lines=new ArrayList<>();
        lines.add("{");
        lines.add("  \"engine\":\"enr_engine_direct\",");
        lines.add("  \"java\":\""+System.getProperty("java.version")+"\",");
        lines.add("  \"model_path\":\""+modelPath+"\",");
        lines.add("  \"load_ms\":"+loadMs+",");
        List<Integer> prefillSizes=List.of(32,128,512,1024,2048,4096,8192,16384,32768);
        Map<Integer,Integer> prefillReps=Map.of(32,5,128,5,512,5,1024,3,2048,3,4096,2,8192,2,16384,2,32768,2);
        lines.add("  \"prefill\":{");
        boolean firstSize=true;
        for(int size:prefillSizes){
            if(!firstSize) lines.set(lines.size()-1, lines.get(lines.size()-1)+",");
            firstSize=false;
            lines.add("    \""+size+"\":[");
            boolean firstRep=true;
            for(int r=0;r<prefillReps.get(size);r++){
                int[] ids=seq(size);
                KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen());
                long t0=now(); float[] logits=t.forward(ids,kv); double dm=ms(now()-t0); t.releaseSession(kv);
                if(!firstRep) lines.set(lines.size()-1, lines.get(lines.size()-1)+",");
                firstRep=false;
                lines.add("      {\"rep\":"+r+",\"tokens\":"+size+",\"ms\":"+dm+",\"tps\":"+(size*1000.0/dm)+",\"argmax\":"+argmax(logits)+"}");
            }
            lines.add("    ]");
        }
        lines.add("  },");
        List<Integer> decodeSizes=List.of(32,128,256,512,1024);
        Map<Integer,Integer> decodeReps=Map.of(32,5,128,5,256,5,512,3,1024,3);
        lines.add("  \"decode\":{");
        boolean firstD=true;
        for(int size:decodeSizes){
            if(!firstD) lines.set(lines.size()-1, lines.get(lines.size()-1)+",");
            firstD=false;
            lines.add("    \""+size+"\":[");
            boolean firstRep=true;
            for(int r=0;r<decodeReps.get(size);r++){
                KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen());
                int[] prompt=seq(44);
                float[] logits=t.forward(prompt,kv);
                int tok=argmax(logits);
                long t0=now();
                for(int i=0;i<size;i++){
                    logits=t.forward(new int[]{tok},kv);
                    tok=argmax(logits);
                }
                double dm=ms(now()-t0); t.releaseSession(kv);
                if(!firstRep) lines.set(lines.size()-1, lines.get(lines.size()-1)+",");
                firstRep=false;
                lines.add("      {\"rep\":"+r+",\"tokens\":"+size+",\"ms\":"+dm+",\"tps\":"+(size*1000.0/dm)+",\"argmax\":"+tok+"}");
            }
            lines.add("    ]");
        }
        lines.add("  }");
        lines.add("}");
        Files.writeString(out,String.join("\n",lines)+"\n");
        System.out.println("ENR_ENGINE_BENCH_OK "+out+" load_ms="+loadMs);
        cuda.close();
    }
}
