import ai.enr.inference.arch.*;
import java.nio.file.*;
import java.util.*;
public class ArchIntrospect {
  static String q(String s){ return s==null?"null":"\""+s.replace("\"","'")+"\""; }
  public static void main(String[] a) throws Exception {
    List<String> out=new ArrayList<>(); out.add("[");
    boolean first=true;
    for(String p:a){
      Path path=Path.of(p);
      if(!Files.isRegularFile(path)) continue;
      long t0=System.currentTimeMillis();
      ExecutionPlan plan=new ModelIntrospector().introspect(path);
      ArchitectureDescriptor d=plan.descriptor();
      Map<String,Object> row=new LinkedHashMap<>();
      row.put("path",p); row.put("file_size",Files.size(path)); row.put("introspect_ms",System.currentTimeMillis()-t0);
      row.put("family",d.family()); row.put("vocabSize",d.vocabSize()); row.put("dModel",d.dModel()); row.put("numHeads",d.numHeads()); row.put("numKvHeads",d.numKvHeads()); row.put("numBlocks",d.numBlocks()); row.put("dff",d.dff()); row.put("maxSeqLen",d.maxSeqLen());
      row.put("executable",plan.executable()); row.put("missing",plan.missing().stream().map(m->m.capability()+": "+m.reason()).toList());
      row.put("requiredCapabilities",d.requiredCapabilities().stream().map(Enum::name).sorted().toList());
      row.put("hasSsm",d.hasSsm()); row.put("hasMoe",d.hasMoe()); row.put("isHybrid",d.isHybrid()); row.put("hasMla",d.mla()!=null);
      System.out.println("ARCH_INTROSPECT "+path+" family="+d.family()+" blocks="+d.numBlocks()+" executable="+plan.executable()+" missing="+row.get("missing")+" ms="+row.get("introspect_ms"));
      // manual json
      StringBuilder sb=new StringBuilder(); sb.append("{");
      boolean f=true; for(var e:row.entrySet()){ if(!f) sb.append(','); f=false; sb.append('"').append(e.getKey()).append("\":"); Object v=e.getValue(); if(v==null) sb.append("null"); else if(v instanceof Number||v instanceof Boolean) sb.append(v); else if(v instanceof List) { sb.append('['); boolean ff=true; for(Object x:(List<?>)v){ if(!ff) sb.append(','); ff=false; sb.append(q(String.valueOf(x))); } sb.append(']'); } else sb.append(q(String.valueOf(v))); }
      sb.append("}"); out.add(sb.toString());
    }
    out.add("]"); Files.writeString(Path.of("/tmp/opencode/threeway_2026-12-19/raw/arch_introspect.json"),String.join("\n",out));
  }
}
