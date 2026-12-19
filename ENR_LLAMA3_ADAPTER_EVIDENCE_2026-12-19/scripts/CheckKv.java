import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.*;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.GpuTransformer;
import java.nio.file.*;
public class CheckKv {
 public static void main(String[] a) throws Exception {
  LoadedModel m=ModelSources.open(Path.of(a[0])); TransformerConfig c=TransformerConfig.from(m.architecture());
  CudaBackend cuda=new CudaBackend(); GpuTransformer t=new GpuTransformer(c,new ModelWeights(m),cuda);
  var f=GpuTransformer.class.getDeclaredField("kvHalf"); f.setAccessible(true);
  var e=GpuTransformer.class.getDeclaredField("kvElementBytes"); e.setAccessible(true);
  System.out.println("prop="+System.getProperty("enr.kv.precision")+" kvHalf="+f.get(t)+" elem="+e.get(t)+" fused="+t.fused());
  cuda.close();
 }
}
