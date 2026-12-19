import ai.enr.compute.cuda.CudaBackend;
import ai.enr.compute.cuda.CudaDriver;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.GpuTransformer;
import java.lang.reflect.*;
import java.nio.file.*;
import java.util.*;
import java.util.function.IntConsumer;
public class OpBenchMmvq {
  static int[] seq(int n){ int[] b={128000,3923,374,279,6864,315,9822,30,22559,449,1120,279,3363,836,13}; int[] a=new int[n]; for(int i=0;i<n;i++) a[i]=b[i%b.length]; return a; }
  static Field f(Class<?> c,String n)throws Exception{Field x=c.getDeclaredField(n);x.setAccessible(true);return x;}
  static Method m(Class<?> c,String n,Class<?>... p)throws Exception{Method x=c.getDeclaredMethod(n,p);x.setAccessible(true);return x;}
  interface LayerOp { void run(int layer) throws Throwable; }
  static double timeToken(CudaBackend cuda,int tokens,int numBlocks,LayerOp op) throws Throwable {
    // warm one full layer sweep
    for(int l=0;l<numBlocks;l++) op.run(l);
    cuda.syncDevice();
    long e0=CudaDriver.cuEventCreate(); long e1=CudaDriver.cuEventCreate();
    CudaDriver.cuEventRecord(e0,0L);
    for(int t=0;t<tokens;t++) for(int l=0;l<numBlocks;l++) op.run(l);
    CudaDriver.cuEventRecord(e1,0L);
    cuda.syncDevice();
    double ms=CudaDriver.cuEventElapsedTime(e0,e1)/tokens;
    CudaDriver.cuEventDestroy(e0); CudaDriver.cuEventDestroy(e1);
    return ms;
  }
  static double timeSimple(CudaBackend cuda,int tokens,Runnable r) throws Throwable {
    r.run(); cuda.syncDevice();
    long e0=CudaDriver.cuEventCreate(); long e1=CudaDriver.cuEventCreate();
    CudaDriver.cuEventRecord(e0,0L); for(int t=0;t<tokens;t++) r.run(); CudaDriver.cuEventRecord(e1,0L);
    cuda.syncDevice();
    double ms=CudaDriver.cuEventElapsedTime(e0,e1)/tokens;
    CudaDriver.cuEventDestroy(e0); CudaDriver.cuEventDestroy(e1); return ms;
  }
  public static void main(String[] a) throws Throwable {
    LoadedModel model=ModelSources.open(Path.of(a[0])); TransformerConfig cfg=TransformerConfig.from(model.architecture());
    CudaBackend cuda=new CudaBackend(); GpuTransformer t=new GpuTransformer(cfg,new ModelWeights(model),cuda); t.ensureReadyForInference();
    for(int w=0;w<2;w++){KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen()); t.forward(seq(64),kv); t.releaseSession(kv);}
    KVCache kv=new KVCache(cfg.numBlocks(),cfg.numKvHeads(),cfg.headDim(),cfg.maxSeqLen());
    t.forward(seq(44),kv);
    Class<?> gc=GpuTransformer.class;
    Map<?,?> sessions=(Map<?,?>)f(gc,"sessions").get(t); Object s=sessions.get(kv);
    Class<?> sc=s.getClass();
    long scratch=(long)f(sc,"scratch").get(s); int cap=(int)f(sc,"capacity").get(s);
    int dModel=(int)f(gc,"dModel").get(t),kvDim=(int)f(gc,"kvDim").get(t),dff=(int)f(gc,"dff").get(t),vocab=(int)f(gc,"vocab").get(t),numBlocks=(int)f(gc,"numBlocks").get(t);
    long logitsOff=(long)f(gc,"logitsOffsetFloats").get(t),qxOff=(long)f(gc,"qxOffsetFloats").get(t),sxOff=(long)f(gc,"sxOffsetFloats").get(t),offOff=(long)f(gc,"offOffsetFloats").get(t),mmvqOff=(long)f(gc,"mmvqOffsetFloats").get(t);
    long[] qPtr=(long[])f(gc,"qPtr").get(t); int[] qType=(int[])f(gc,"qType").get(t); long[] normPtr=(long[])f(gc,"normPtr").get(t);
    Method mQkv=m(gc,"qkvGemv",long.class,long.class,int.class,long.class,int.class,long.class,int.class,long.class,long.class,long.class,int.class,int.class,int.class,int.class);
    Method mGemvAdd=m(gc,"gemvAdd",long.class,long.class,int.class,long.class,int.class,int.class,long.class,long.class,long.class);
    Method mGateUp=m(gc,"gateUpSilu",long.class,long.class,int.class,long.class,int.class,long.class,int.class,int.class,long.class,long.class,long.class);
    Method mGemv=m(gc,"gemv",long.class,long.class,int.class,long.class,int.class,int.class);
    Method mRopeDual=m(gc,"ropeDual",long.class,long.class,int.class);
    Method mRmsnorm=m(gc,"rmsnorm",long.class,long.class,long.class);
    long x=scratch, xn=scratch+dModel*4L, q=scratch+2L*dModel*4L, k=scratch+3L*dModel*4L, v=scratch+3L*dModel*4L+kvDim*4L,
         attn=scratch+3L*dModel*4L+2L*kvDim*4L, gate=scratch+4L*dModel*4L+2L*kvDim*4L, up=gate+dff*4L, h=up+dff*4L;
    long qx=scratch+qxOff*4L,sx=scratch+sxOff*4L,off=scratch+offOff*4L, yq=scratch+mmvqOff*4L, logits=scratch+logitsOff*4L;
    int tokens=5;
    double qkvFp=timeToken(cuda,tokens,numBlocks,l->{int tq=1+l*7;mQkv.invoke(t,xn,qPtr[tq],qType[tq],qPtr[tq+1],qType[tq+1],qPtr[tq+2],qType[tq+2],q,k,v,dModel,dModel,kvDim,0);});
    double qkvMm=timeToken(cuda,tokens,numBlocks,l->{int tq=1+l*7;
      cuda.launchRaw(cuda.fnQuantizeQ8_1Decode(),new long[]{xn,yq},new int[]{dModel},dModel/256,1,256,1,0);
      launchMmvq(cuda,qType[tq],yq,qPtr[tq],q,dModel,dModel,false);
      launchMmvq(cuda,qType[tq+1],yq,qPtr[tq+1],k,dModel,kvDim,false);
      launchMmvq(cuda,qType[tq+2],yq,qPtr[tq+2],v,dModel,kvDim,false);
      mRopeDual.invoke(t,q,k,0);});
    double oFp=timeToken(cuda,tokens,numBlocks,l->{int tq=1+l*7;mGemvAdd.invoke(t,attn,qPtr[tq+3],qType[tq+3],q,dModel,dModel,qx,sx,off);});
    double oMm=timeToken(cuda,tokens,numBlocks,l->{int tq=1+l*7;
      cuda.launchRaw(cuda.fnQuantizeQ8_1Decode(),new long[]{attn,yq},new int[]{dModel},dModel/256,1,256,1,0);
      launchMmvq(cuda,qType[tq+3],yq,qPtr[tq+3],q,dModel,dModel,true);});
    double guFp=timeToken(cuda,tokens,numBlocks,l->{int tq=1+l*7;mGateUp.invoke(t,xn,qPtr[tq+4],qType[tq+4],qPtr[tq+5],qType[tq+5],h,dModel,dff,qx,sx,off);});
    double guMm=timeToken(cuda,tokens,numBlocks,l->{int tq=1+l*7;
      cuda.launchRaw(cuda.fnQuantizeQ8_1Decode(),new long[]{xn,yq},new int[]{dModel},dModel/256,1,256,1,0);
      long fn=qType[tq+4]==12?cuda.fnMmvqGateUpSiluQ4K():cuda.fnMmvqGateUpSiluQ6K();
      cuda.launchRaw(fn,new long[]{yq,qPtr[tq+4],qPtr[tq+5],h},new int[]{dModel,dff},dff,1,128,1,0);});
    double dnFp=timeToken(cuda,tokens,numBlocks,l->{int tq=1+l*7;mGemvAdd.invoke(t,h,qPtr[tq+6],qType[tq+6],q,dff,dModel,qx,sx,off);});
    double dnMm=timeToken(cuda,tokens,numBlocks,l->{int tq=1+l*7;
      cuda.launchRaw(cuda.fnQuantizeQ8_1Decode(),new long[]{h,yq},new int[]{dff},dff/256,1,256,1,0);
      launchMmvq(cuda,qType[tq+6],yq,qPtr[tq+6],q,dff,dModel,true);});
    double lmFp=timeSimple(cuda,tokens,()->{try{mGemv.invoke(t,xn,qPtr[0],qType[0],logits,dModel,vocab);}catch(Exception e){throw new RuntimeException(e);}});
    double lmMm=timeSimple(cuda,tokens,()->{try{
      cuda.launchRaw(cuda.fnQuantizeQ8_1Decode(),new long[]{xn,yq},new int[]{dModel},dModel/256,1,256,1,0);
      launchMmvq(cuda,qType[0],yq,qPtr[0],logits,dModel,vocab,false);}catch(Throwable e){throw new RuntimeException(e);}});
    double qz=timeSimple(cuda,tokens,()->{try{cuda.launchRaw(cuda.fnQuantizeQ8_1Decode(),new long[]{xn,yq},new int[]{dModel},dModel/256,1,256,1,0);}catch(Throwable e){throw new RuntimeException(e);}});
    double rms=timeToken(cuda,tokens,numBlocks,l->{mRmsnorm.invoke(t,x,normPtr[2*l],xn);});
    double fp=qkvFp+oFp+guFp+dnFp+lmFp;
    double mm=qkvMm+oMm+guMm+dnMm+lmMm;
    StringBuilder sb=new StringBuilder();
    sb.append(String.format(Locale.ROOT,"{\"qkv_fp_ms\":%.4f,\"qkv_mmvq_ms\":%.4f,\"o_fp_ms\":%.4f,\"o_mmvq_ms\":%.4f,\"gateup_fp_ms\":%.4f,\"gateup_mmvq_ms\":%.4f,\"down_fp_ms\":%.4f,\"down_mmvq_ms\":%.4f,\"logits_fp_ms\":%.4f,\"logits_mmvq_ms\":%.4f,\"quantize_per_call_ms\":%.4f,\"rmsnorm_all_layers_ms\":%.4f,\"sum_fp_ms\":%.4f,\"sum_mmvq_partial_ms\":%.4f,\"projected_with_mmvq_non_qkv_ms\":%.4f}",
      qkvFp,qkvMm,oFp,oMm,guFp,guMm,dnFp,dnMm,lmFp,lmMm,qz,rms,fp,mm, qkvFp+oMm+guMm+dnMm+lmMm));
    System.out.println(sb);
    if(a.length>1) Files.writeString(Path.of(a[1]),sb.toString());
    t.releaseSession(kv); cuda.close();
  }
  static void launchMmvq(CudaBackend cuda,int type,long yq,long w,long y,int in,int out,boolean add) throws Throwable {
    long fn;
    if(type==12) fn=add?cuda.fnMmvqQ4KAdd():cuda.fnMmvqQ4K();
    else fn=add?cuda.fnMmvqQ6KAdd():cuda.fnMmvqQ6K();
    cuda.launchRaw(fn,new long[]{yq,w,y},new int[]{in,out},out,1,128,1,0);
  }
}
