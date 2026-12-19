import ai.enr.compute.cuda.CudaBackend;
public class MmvqSimple {
  static int f16(float f){return Float.floatToFloat16(f)&0xffff;}
  public static void main(String[] a) throws Throwable {
    int in=3072, out=1;
    float[] x=new float[in]; java.util.Arrays.fill(x,1.0f);
    byte[] w=new byte[out*(in/256)*144];
    for(int b=0;b<in/256;b++){int base=b*144; int dd=f16(1.0f); w[base]=(byte)dd; w[base+1]=(byte)(dd>>>8); w[base+2]=0; w[base+3]=0; for(int i=0;i<4;i++){w[base+4+i]=1; w[base+8+i]=0; w[base+12+i]=1;} for(int i=16;i<144;i++) w[base+i]=0x11;}

    CudaBackend cuda=new CudaBackend();
    long dx=cuda.uploadRawFloats(x); long dw=cuda.uploadRawBytes(w);
    long yq=cuda.allocateDevice((long)(in/32)*36); long dy=cuda.allocateDevice(4);
    cuda.launchRaw(cuda.fnQuantizeQ8_1Decode(),new long[]{dx,yq},new int[]{in},in/256,1,256,1,0);
    cuda.launchRaw(cuda.fnMmvqQ4K(),new long[]{yq,dw,dy},new int[]{in,out},out,1,128,1,0);
    cuda.syncDevice();
    float[] got=cuda.downloadFloats(dy,out);
    float[] qb=cuda.downloadFloats(yq,(in/32)*9);
    System.out.println("got="+got[0]);
    for(int b=0;b<in/32;b++){
      int ds=Float.floatToRawIntBits(qb[b*9]);
      int qs=Float.floatToRawIntBits(qb[b*9+1]);
      System.out.printf("b=%d ds=0x%x d=%f sum=%f qs0=0x%x%n",b,ds,Float.float16ToFloat((short)(ds&0xffff)),Float.float16ToFloat((short)(ds>>>16)),qs);
    }
    cuda.close();
  }
}
