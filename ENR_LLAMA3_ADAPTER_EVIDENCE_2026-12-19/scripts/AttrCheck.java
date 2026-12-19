import ai.enr.compute.cuda.*;
import java.lang.reflect.*;
public class AttrCheck {
 public static void main(String[] a) throws Exception {
  CudaBackend c=new CudaBackend(); c.ensureFusedReady();
  String[] names={"fnAttentionPrefillMmaMw","fnAttentionPrefillMmaMw16","fnAttentionPrefillMmaMwF16","fnAttentionPrefillMmaMw16F16","fnAttentionDecodeWarps","fnAttentionDecodeWarpsF16","fnGemmQ4KMmqMma","fnGemmQ4KMmqMmaJ128","fnGateUpSiluQ4K","fnQkvRopeFused"};
  for(String n:names){ try{ Field f=CudaBackend.class.getDeclaredField(n); f.setAccessible(true); long fn=(long)f.get(c);
    int[] attrs={0,1,3,4};
    StringBuilder sb=new StringBuilder(n+":");
    for(int at:attrs){ try{ int v=CudaDriver.cuFuncGetAttribute(at,fn); sb.append(" a").append(at).append("=").append(v);}catch(Throwable e){sb.append(" a").append(at).append("=ERR(").append(e.getMessage()).append(")");} }
    System.out.println(sb);
   }catch(Exception e){System.out.println(n+" "+e);} }
  c.close();
 }
}
