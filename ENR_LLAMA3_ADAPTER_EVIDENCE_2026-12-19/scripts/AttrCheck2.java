import ai.enr.compute.cuda.*;
import java.lang.reflect.*;
public class AttrCheck2 {
 public static void main(String[] a) throws Exception {
  CudaBackend c=new CudaBackend(); c.ensureFusedReady();
  String[] names={"fnGemmQ4KMmqMma","fnGemmQ6KMmqMma","fnAttentionPrefillMmaMw16F16","fnAttentionDecodeWarpsF16","fnGemvQ4KWarp","fnGemvQ6KWarp","fnQkvRopeFused","fnGemvQ4KAdd","fnGemvQ6KAdd","fnGateUpSiluQ4K"};
  for(String n:names){ try{ Field f=CudaBackend.class.getDeclaredField(n); f.setAccessible(true); long fn=(long)f.get(c);
    int[] attrs={0,1,3,4}; StringBuilder sb=new StringBuilder(n+":");
    for(int at:attrs){ try{ int v=CudaDriver.cuFuncGetAttribute(at,fn); sb.append(" a").append(at).append("=").append(v);}catch(Throwable e){sb.append(" a").append(at).append("=ERR");} }
    System.out.println(sb); }catch(Exception e){System.out.println(n+" "+e);} }
  c.close();
 }
}
