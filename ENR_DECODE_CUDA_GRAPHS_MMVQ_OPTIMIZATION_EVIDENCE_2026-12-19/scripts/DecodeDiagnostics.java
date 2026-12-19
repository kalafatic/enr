import ai.enr.compute.cuda.CudaBackend;
import ai.enr.compute.cuda.CudaDriver;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.GpuTransformer;
import java.lang.management.ManagementFactory;
import java.lang.reflect.*;
import java.nio.file.*;
import java.util.*;

public class DecodeDiagnostics {
  static int[] seq(int n){ int[] b={128000,3923,374,279,6864,315,9822,30,22559,449,1120,279,3363,836,13}; int[] a=new int[n]; for(int i=0;i<n;i++) a[i]=b[i%b.length]; return a; }
  static int argmax(float[] v){int b=0;for(int i=1;i<v.length;i++)if(v[i]>v[b])b=i;return b;}
  static double med(List<Double> v){Collections.sort(v);return v.get(v.size()/2);}
  static Field field(Class<?> c,String n)throws Exception{Field f=c.getDeclaredField(n);f.setAccessible(true);return f;}
  static Method method(Class<?> c,String n,Class<?>... p)throws Exception{Method m=c.getDeclaredMethod(n,p);m.setAccessible(true);return m;}
  static class Ctx {
    GpuTransformer t; CudaBackend cuda;
    int dModel,kvDim,dff,vocab,numBlocks,heads,kvHeads,headDim,ropeDim,kvElementBytes;
    long logitsOff,partialOff,mlOff,qxOff,sxOff,offOff;
    long[] qPtr; int[] qType; long[] normPtr;
    Method mRmsnorm,mQkv,mAttention,mGemvAdd,mGateUp,mGemv;
    Field fsScratch,fsPos,fsCap,fsKvK,fsKvV;
  }
  static Ctx initCtx(GpuTransformer t,CudaBackend cuda,Object sess) throws Exception {
    Ctx c=new Ctx(); c.t=t; c.cuda=cuda; Class<?> gc=GpuTransformer.class;
    c.dModel=(int)field(gc,"dModel").get(t); c.kvDim=(int)field(gc,"kvDim").get(t); c.dff=(int)field(gc,"dff").get(t);
    c.vocab=(int)field(gc,"vocab").get(t); c.numBlocks=(int)field(gc,"numBlocks").get(t);
    c.heads=(int)field(gc,"heads").get(t); c.kvHeads=(int)field(gc,"kvHeads").get(t);
    c.headDim=(int)field(gc,"headDim").get(t); c.ropeDim=(int)field(gc,"ropeDim").get(t);
    c.kvElementBytes=(int)field(gc,"kvElementBytes").get(t);
    c.logitsOff=(long)field(gc,"logitsOffsetFloats").get(t);
    c.partialOff=(long)field(gc,"decodePartialOffsetFloats").get(t);
    c.mlOff=(long)field(gc,"decodeMlOffsetFloats").get(t);
    c.qxOff=(long)field(gc,"qxOffsetFloats").get(t);
    c.sxOff=(long)field(gc,"sxOffsetFloats").get(t);
    c.offOff=(long)field(gc,"offOffsetFloats").get(t);
    c.qPtr=(long[])field(gc,"qPtr").get(t); c.qType=(int[])field(gc,"qType").get(t);
    c.normPtr=(long[])field(gc,"normPtr").get(t);
    c.mRmsnorm=method(gc,"rmsnorm",long.class,long.class,long.class);
    c.mQkv=method(gc,"qkvGemv",long.class,long.class,int.class,long.class,int.class,long.class,int.class,long.class,long.class,long.class,int.class,int.class,int.class,int.class);
    c.mAttention=method(gc,"attention",long.class,long.class,long.class,long.class,long.class,long.class,int.class,int.class,long.class,long.class);
    c.mGemvAdd=method(gc,"gemvAdd",long.class,long.class,int.class,long.class,int.class,int.class,long.class,long.class,long.class);
    c.mGateUp=method(gc,"gateUpSilu",long.class,long.class,int.class,long.class,int.class,long.class,int.class,int.class,long.class,long.class,long.class);
    c.mGemv=method(gc,"gemv",long.class,long.class,int.class,long.class,int.class,int.class);
    Class<?> sc=sess.getClass();
    c.fsScratch=field(sc,"scratch"); c.fsPos=field(sc,"pos"); c.fsCap=field(sc,"capacity");
    c.fsKvK=field(sc,"kvK"); c.fsKvV=field(sc,"kvV");
    return c;
  }
  static void launchDecode(Ctx c,Object sess,int token,int pos) throws Exception {
    int dModel=c.dModel,kvDim=c.kvDim,dff=c.dff,numBlocks=c.numBlocks;
    long scratch=(long)c.fsScratch.get(sess);
    int capacity=(int)c.fsCap.get(sess);
    long kvK=(long)c.fsKvK.get(sess), kvV=(long)c.fsKvV.get(sess);
    long x=scratch;
    long xn=scratch+dModel*4L;
    long q=scratch+2L*dModel*4L;
    long k=scratch+3L*dModel*4L;
    long v=scratch+3L*dModel*4L+kvDim*4L;
    long attn=scratch+3L*dModel*4L+2L*kvDim*4L;
    long gate=scratch+4L*dModel*4L+2L*kvDim*4L;
    long up=gate+dff*4L;
    long h=up+dff*4L;
    long qx=scratch+c.qxOff*4L, sx=scratch+c.sxOff*4L, off=scratch+c.offOff*4L;
    long partial=scratch+c.partialOff*4L, ml=scratch+c.mlOff*4L;
    int grid=(dModel+255)/256;
    c.cuda.launchRaw(c.cuda.fnEmbedding(),new long[]{c.qPtr[0],x},new int[]{token,dModel,c.qType[0]},grid,1,256,1,0);
    long kvLayerBytes=(long)c.kvHeads*capacity*c.headDim*c.kvElementBytes;
    for(int layer=0;layer<numBlocks;layer++){
      int tq=1+layer*7;
      c.mRmsnorm.invoke(c.t,x,c.normPtr[2*layer],xn);
      c.mQkv.invoke(c.t,xn,c.qPtr[tq],c.qType[tq],c.qPtr[tq+1],c.qType[tq+1],
          c.qPtr[tq+2],c.qType[tq+2],q,k,v,dModel,dModel,kvDim,pos);
      long kvKLayer=kvK+(long)layer*kvLayerBytes;
      long kvVLayer=kvV+(long)layer*kvLayerBytes;
      c.mAttention.invoke(c.t,kvKLayer,kvVLayer,k,v,q,attn,pos,capacity,partial,ml);
      c.mGemvAdd.invoke(c.t,attn,c.qPtr[tq+3],c.qType[tq+3],x,dModel,dModel,qx,sx,off);
      c.mRmsnorm.invoke(c.t,x,c.normPtr[2*layer+1],xn);
      c.mGateUp.invoke(c.t,xn,c.qPtr[tq+4],c.qType[tq+4],c.qPtr[tq+5],c.qType[tq+5],h,dModel,dff,qx,sx,off);
      c.mGemvAdd.invoke(c.t,h,c.qPtr[tq+6],c.qType[tq+6],x,dff,dModel,qx,sx,off);
    }
    c.mRmsnorm.invoke(c.t,x,c.normPtr[2*numBlocks],xn);
    c.mGemv.invoke(c.t,xn,c.qPtr[0],c.qType[0],scratch+c.logitsOff*4L,dModel,c.vocab);
  }
  public static void main(String[] a) throws Throwable {
    LoadedModel model=ModelSources.open(Path.of(a[0]));
    TransformerConfig cfg=TransformerConfig.from(model.architecture());
    CudaBackend cuda=new CudaBackend();
    GpuTransformer t=new GpuTransformer(cfg,new ModelWeights(model),cuda);
    t.ensureReadyForInference();
    Field fSessions=field(GpuTransformer.class,"sessions");
    com.sun.management.ThreadMXBean tm=(com.sun.management.ThreadMXBean)ManagementFactory.getThreadMXBean();
    // warmup
    for(int w=0;w<2;w++){KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen()); t.forward(seq(64),kv); t.releaseSession(kv);}
    // validation: same prompt/token, production vs replicated launches
    int[] prompt=seq(44);
    KVCache kvRef=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen());
    float[] logitsProd=t.forward(prompt,kvRef);
    int tok=argmax(logitsProd);
    float[] ref=t.forward(new int[]{tok},kvRef);
    KVCache kvDyn=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen());
    t.forward(prompt,kvDyn);
    Map<?,?> sessions=(Map<?,?>)fSessions.get(t);
    Object sDyn=sessions.get(kvDyn);
    Ctx c=initCtx(t,cuda,sDyn);
    int pos=(int)c.fsPos.get(sDyn); long scratch=(long)c.fsScratch.get(sDyn);
    launchDecode(c,sDyn,tok,pos);
    cuda.syncDevice();
    float[] dyn=cuda.downloadFloats(scratch+c.logitsOff*4L,c.vocab);
    double maxDiff=0; for(int i=0;i<c.vocab;i++) maxDiff=Math.max(maxDiff,Math.abs((double)ref[i]-dyn[i]));
    System.out.printf(Locale.ROOT,"validation maxDiff=%.9g argmax_ref=%d argmax_dyn=%d%n",maxDiff,argmax(ref),argmax(dyn));
    t.releaseSession(kvRef); t.releaseSession(kvDyn);
    // timing session
    KVCache kvT=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen());
    long prompt0=System.nanoTime();
    float[] logitsT=t.forward(prompt,kvT);
    long prompt1=System.nanoTime();
    Object sT=sessions.get(kvT);
    Ctx ct=initCtx(t,cuda,sT);
    long scratchT=(long)ct.fsScratch.get(sT);
    int posT=(int)ct.fsPos.get(sT);
    for(int i=0;i<4;i++){
      tok=argmax(logitsT);
      launchDecode(ct,sT,tok,posT); cuda.syncDevice();
      logitsT=cuda.downloadFloats(scratchT+ct.logitsOff*4L,ct.vocab);
      posT++; ct.fsPos.setInt(sT,posT);
    }
    List<Double> cpuMs=new ArrayList<>(), syncMs=new ArrayList<>(), gpuEvtMs=new ArrayList<>(), dlMs=new ArrayList<>(), totalMs=new ArrayList<>();
    List<Double> javaAlloc=new ArrayList<>(); long vram0=cuda.allocatedVramBytes(); long vramLast=vram0;
    int n=64;
    for(int i=0;i<n;i++){
      tok=argmax(logitsT);
      long alloc0=tm.getCurrentThreadAllocatedBytes();
      long t0=System.nanoTime();
      long ev0=CudaDriver.cuEventCreate(); CudaDriver.cuEventRecord(ev0,0L);
      launchDecode(ct,sT,tok,posT);
      long tLaunch=System.nanoTime();
      long ev1=CudaDriver.cuEventCreate(); CudaDriver.cuEventRecord(ev1,0L);
      cuda.syncDevice();
      long tSync=System.nanoTime();
      double elev=CudaDriver.cuEventElapsedTime(ev0,ev1);
      CudaDriver.cuEventDestroy(ev0); CudaDriver.cuEventDestroy(ev1);
      long dl0=System.nanoTime();
      float[] dl=cuda.downloadFloats(scratchT+ct.logitsOff*4L,ct.vocab);
      long dl1=System.nanoTime();
      long alloc1=tm.getCurrentThreadAllocatedBytes();
      logitsT=dl; posT++; ct.fsPos.setInt(sT,posT);
      cpuMs.add((tLaunch-t0)/1e6); syncMs.add((tSync-tLaunch)/1e6); gpuEvtMs.add(elev);
      dlMs.add((dl1-dl0)/1e6); totalMs.add((dl1-t0)/1e6);
      javaAlloc.add((double)(alloc1-alloc0)); vramLast=cuda.allocatedVramBytes();
    }
    System.out.printf(Locale.ROOT,"prefill_ms=%.3f prompt_tokens=%d capacity=%d vocab=%d gen=%d%n",(prompt1-prompt0)/1e6,prompt.length,(int)ct.fsCap.get(sT),ct.vocab,n);
    System.out.printf(Locale.ROOT,"cpu_dispatch_ms median=%.4f min=%.4f max=%.4f%n",med(cpuMs),Collections.min(cpuMs),Collections.max(cpuMs));
    System.out.printf(Locale.ROOT,"gpu_event_ms median=%.4f min=%.4f max=%.4f%n",med(gpuEvtMs),Collections.min(gpuEvtMs),Collections.max(gpuEvtMs));
    System.out.printf(Locale.ROOT,"sync_ms median=%.4f min=%.4f max=%.4f%n",med(syncMs),Collections.min(syncMs),Collections.max(syncMs));
    System.out.printf(Locale.ROOT,"download_ms median=%.4f min=%.4f max=%.4f%n",med(dlMs),Collections.min(dlMs),Collections.max(dlMs));
    System.out.printf(Locale.ROOT,"total_ms median=%.4f min=%.4f max=%.4f tps=%.2f%n",med(totalMs),Collections.min(totalMs),Collections.max(totalMs),n*1000.0/med(totalMs));
    System.out.printf(Locale.ROOT,"java_alloc_bytes_per_token median=%.0f min=%.0f max=%.0f%n",med(javaAlloc),Collections.min(javaAlloc),Collections.max(javaAlloc));
    System.out.printf(Locale.ROOT,"vram_before=%d vram_after=%d delta=%d%n",vram0,vramLast,vramLast-vram0);
    try(java.lang.foreign.Arena arena=java.lang.foreign.Arena.ofConfined()){
      long ctx=CudaDriver.cuCtxGetCurrent(arena);
      System.out.printf(Locale.ROOT,"context_handle=0x%x%n",ctx);
    }
    t.releaseSession(kvT);
    cuda.close();
  }
}
