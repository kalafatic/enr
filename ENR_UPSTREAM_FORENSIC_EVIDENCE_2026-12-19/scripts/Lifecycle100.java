import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.sample.SamplingConfig;
import ai.enr.runtime.EnrRuntime;
import ai.enr.runtime.ModelInstance;
import ai.enr.runtime.RuntimeConfig;
import java.nio.file.*;
import java.util.*;
public class Lifecycle100 {
  static long vram() {
    try { Process p=new ProcessBuilder("nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits").redirectErrorStream(true).start();
      String s=new String(p.getInputStream().readAllBytes()).trim(); p.waitFor(); return Long.parseLong(s.split("\\R")[0].trim()); }
    catch(Exception e){return -1;}
  }
  public static void main(String[] a) throws Throwable {
    Path model=Path.of(a[0]); Path out=Path.of(a[1]); int cycles=Integer.parseInt(a[2]);
    RuntimeConfig cfg=RuntimeConfig.builder().preferredBackend("cuda").allowCudaFallback(false).defaultMaxTokens(8).requestTimeoutSeconds(120).build();
    EnrRuntime rt=new EnrRuntime(cfg);
    long base=vram(); List<Long> gpuAfter=new ArrayList<>(); List<Double> loadMs=new ArrayList<>(),unloadMs=new ArrayList<>(),inferMs=new ArrayList<>();
    List<Integer> tokens=new ArrayList<>(); int ok=0; List<String> failures=new ArrayList<>();
    StringBuilder cyclesJson=new StringBuilder("[");
    try {
      for(int c=0;c<cycles;c++){
        try {
          long t0=System.nanoTime(); String mid="life-"+c; ModelInstance mi=rt.loadModel(model,mid,"cuda"); double lms=(System.nanoTime()-t0)/1e6; loadMs.add(lms);
          if(mi.backend() instanceof CudaBackend cb && !cb.isClosed()) { /* ready */ } else throw new IllegalStateException("backend not ready");
          var opts=new EnrRuntime.InferenceOptions(8,new SamplingConfig(0f,1f,0,1f,0f,0f,42L),java.util.Set.of(),null,120);
          long i0=System.nanoTime(); var res=rt.infer(mi.id(),"LifecycleCycle"+c+": What is the capital of France?",opts,null); double ims=(System.nanoTime()-i0)/1e6; inferMs.add(ims);
          if(res.failed()) throw new IllegalStateException("infer failed: "+res.error());
          if(res.generatedTokens()<=0) throw new IllegalStateException("no tokens");
          tokens.add(res.generatedTokens());
          // Graph execs must have been destroyed when the request session released (or on unload below).
          CudaBackend cback=(CudaBackend)mi.backend();
          int graphsAfterInfer=cback.activeGraphCount();
          String reason=cback.cudaGraphFailureReason();
          long u0=System.nanoTime(); String id=mi.id(); rt.unloadModel(id,true); double ums=(System.nanoTime()-u0)/1e6; unloadMs.add(ums);
          if(!cback.isClosed()) throw new IllegalStateException("backend not closed after unload");
          if(cback.activeGraphCount()!=0) throw new IllegalStateException("graph exec leaked after unload: "+cback.activeGraphCount());
          if(reason!=null) throw new IllegalStateException("graph path failed: "+reason);
          long g=vram(); gpuAfter.add(g);
          ok++;
          if(c>0) cyclesJson.append(',');
          cyclesJson.append(String.format(Locale.ROOT,"{\"cycle\":%d,\"load_ms\":%.2f,\"infer_ms\":%.2f,\"unload_ms\":%.2f,\"tokens\":%d,\"graphs_after_infer\":%d,\"graphs_after_unload\":0,\"vram_mib\":%d}",c,lms,ims,ums,res.generatedTokens(),graphsAfterInfer,g));
        } catch(Throwable t) {
          failures.add("cycle "+c+": "+t); cyclesJson.append(c>0?",":"").append(String.format(Locale.ROOT,"{\"cycle\":%d,\"error\":\"%s\"}",c,t.toString().replace("\"","'")));
          try { rt.unloadModel("life-"+c, true); } catch(Throwable ignored){}
        }
        if((c+1)%10==0) System.out.println("lifecycle cycle="+(c+1)+" ok="+ok+" vram="+vram()+" failures="+failures.size());
      }
    } finally { try{rt.shutdown();}catch(Throwable ignored){} }
    cyclesJson.append("]");
    long finalGpu=vram();
    long minGpu=Long.MAX_VALUE,maxGpu=Long.MIN_VALUE; for(long g:gpuAfter){minGpu=Math.min(minGpu,g);maxGpu=Math.max(maxGpu,g);}
    Collections.sort(loadMs); Collections.sort(unloadMs); Collections.sort(inferMs);
    double medLoad=loadMs.isEmpty()?0:loadMs.get(loadMs.size()/2);
    double medUnload=unloadMs.isEmpty()?0:unloadMs.get(unloadMs.size()/2);
    double medInfer=inferMs.isEmpty()?0:inferMs.get(inferMs.size()/2);
    String summary=String.format(Locale.ROOT,"{\"cycles\":%d,\"ok\":%d,\"failures\":%d,\"baseline_vram_mib\":%d,\"final_vram_mib\":%d,\"vram_min_after_unload\":%d,\"vram_max_after_unload\":%d,\"vram_drift_mib\":%d,\"load_ms_median\":%.2f,\"unload_ms_median\":%.2f,\"infer_ms_median\":%.2f,\"tokens\":%s,\"failure_list\":%s,\"cycles_raw\":%s}",
      cycles,ok,failures.size(),base,finalGpu,minGpu,maxGpu,finalGpu-base,medLoad,medUnload,medInfer,tokens.toString(),failures.toString().replace("\"","'"),cyclesJson);
    Files.writeString(out,summary);
    System.out.println("LIFECYCLE_DONE "+out+" ok="+ok+"/"+cycles+" vram="+base+"->"+finalGpu+" drift="+(finalGpu-base)+" failures="+failures.size());
    if(ok!=cycles || finalGpu-base>=300) System.exit(2);
  }
}
