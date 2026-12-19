import ai.enr.compute.cuda.CudaBackend;
import ai.enr.core.gguf.GgufQuant;
import java.util.*;
public class MmvqDebug3072 {
  static int f16(float f){ // simple via Float.floatToFloat16? Java has Float.floatToFloat16 since 20
    return Float.floatToFloat16(f) & 0xffff;
  }
  static float h16(int h){ return Float.float16ToFloat((short)h); }
  static byte[] genQ4(int rows,int in){
    int blocksPerRow=in/256; byte[] w=new byte[rows*blocksPerRow*144];
    for(int r=0;r<rows;r++) for(int b=0;b<blocksPerRow;b++){
      int o=(r*blocksPerRow+b)*144;
      int d=f16(0.01f+r*0.001f+b*0.0005f), dm=f16(0.005f+r*0.0002f);
      w[o]=(byte)d; w[o+1]=(byte)(d>>>8); w[o+2]=(byte)dm; w[o+3]=(byte)(dm>>>8);
      for(int i=4;i<16;i++) w[o+i]=(byte)(0x11 + i*3);
      Random rnd=new Random(1234+r*31+b*7);
      for(int i=16;i<144;i++) w[o+i]=(byte)rnd.nextInt(256);
    }
    return w;
  }
  static byte[] genQ6(int rows,int in){
    int blocksPerRow=in/256; byte[] w=new byte[rows*blocksPerRow*210];
    for(int r=0;r<rows;r++) for(int b=0;b<blocksPerRow;b++){
      int o=(r*blocksPerRow+b)*210;
      Random rnd=new Random(5678+r*17+b*13);
      for(int i=0;i<208;i++) w[o+i]=(byte)rnd.nextInt(256);
      int d=f16(0.02f+r*0.001f+b*0.0005f);
      w[o+208]=(byte)d; w[o+209]=(byte)(d>>>8);
    }
    return w;
  }
  static float[] quantRef(float[] x,int in,int[] q8int){
    // block_q8_1 layout 36 bytes per 32: int0 ds(d low,sum high), int1..8 qs
    int nb=in/32;
    for(int b=0;b<nb;b++){
      float amax=0,sum=0;
      for(int i=0;i<32;i++){float v=x[b*32+i]; amax=Math.max(amax,Math.abs(v)); sum+=v;}
      float d=amax/127.0f;
      int[] qv=new int[32];
      for(int i=0;i<32;i++){ float v=x[b*32+i]; int q = amax==0?0:(int)(Math.signum(v)*Math.floor(Math.abs(v/d)+0.5f)); // roundf half away from zero? C roundf round half away
        qv[i]=q; }
      int hd=f16(d), hs=f16(sum);
      q8int[b*9]=hd | (hs<<16);
      for(int i=0;i<8;i++){
        int w=0;
        for(int k=0;k<4;k++) w |= (qv[i*4+k]&0xff) << (8*k);
        q8int[b*9+1+i]=w;
      }
    }
    float[] xh=new float[in];
    for(int b=0;b<nb;b++){ float d=h16(q8int[b*9]&0xffff); for(int i=0;i<32;i++){ int qb=(q8int[b*9+1+(i>>2)]>>((i&3)*8))&0xff; if(qb>=128) qb-=256; xh[b*32+i]=d*qb; } }
    return xh;
  }
  public static void main(String[] a) throws Throwable {
    int in=3072,out=1;
    float[] x=new float[in]; Random rnd=new Random(42); for(int i=0;i<in;i++) x[i]=(float)(rnd.nextGaussian());
    for(int type: new int[]{GgufQuant.GGML_TYPE_Q4_K,GgufQuant.GGML_TYPE_Q6_K}){
      byte[] w = type==GgufQuant.GGML_TYPE_Q4_K? genQ4(out,in):genQ6(out,in);
      CudaBackend cuda=new CudaBackend();
      long dx=cuda.uploadRawFloats(x); long dw=cuda.uploadRawBytes(w);
      long yq=cuda.allocateDevice((long)(in/32)*36);
      long dy=cuda.allocateDevice((long)out*4);
      cuda.launchRaw(cuda.fnQuantizeQ8_1Decode(), new long[]{dx,yq}, new int[]{in}, in/256,1,256,1,0);
      cuda.launchRaw(type==GgufQuant.GGML_TYPE_Q4_K?cuda.fnMmvqQ4K():cuda.fnMmvqQ6K(),
          new long[]{yq,dw,dy}, new int[]{in,out}, out,1,128,1,0);
      cuda.syncDevice();
      float[] got=cuda.downloadFloats(dy,out);
      float[] qbitsF=cuda.downloadFloats(yq,(in/32)*9);
      int[] q8=new int[(in/32)*9]; for(int i=0;i<q8.length;i++) q8[i]=Float.floatToRawIntBits(qbitsF[i]);
      int[] refQ=new int[(in/32)*9]; float[] xh=quantRef(x,in,refQ);
      int qdiff=0; for(int i=0;i<q8.length;i++) if(q8[i]!=refQ[i]) qdiff++;
      float[] wf=GgufQuant.dequantize(type,w,(long)out*in);
      double maxDiff=0,maxRel=0; double refSq=0,sq=0;
      for(int r=0;r<out;r++){
        double ref=0; for(int i=0;i<in;i++) ref+=(double)wf[r*in+i]*xh[i];
        double diff=got[r]-ref; maxDiff=Math.max(maxDiff,Math.abs(diff)); refSq+=ref*ref; sq+=diff*diff;
        System.out.printf(Locale.ROOT,"type=%d r=%d got=%f ref=%f diff=%f%n",type,r,got[r],ref,diff);
      }
      System.out.printf(Locale.ROOT,"type=%d qdiff=%d/%d relRMS=%f q0ds=0x%x refQ0ds=0x%x qfirstint=0x%x ref=%x%n",type,qdiff,q8.length,Math.sqrt(sq/refSq),q8[0],refQ[0],q8[1],refQ[1]);
      cuda.freeDevicePtr(dx,x.length*4L); cuda.freeDevicePtr(dw,w.length); cuda.freeDevicePtr(yq,(in/32)*36L); cuda.freeDevicePtr(dy,out*4L); cuda.close();
    }
  }
}
