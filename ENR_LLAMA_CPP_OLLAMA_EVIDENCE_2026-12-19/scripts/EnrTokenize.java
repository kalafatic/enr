import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.tokenizer.EvoBpeTokenizer;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.security.MessageDigest;
import java.util.*;
public class EnrTokenize {
  static String hex(byte[] b){ StringBuilder sb=new StringBuilder(); for(byte x:b) sb.append(String.format("%02x",x)); return sb.toString(); }
  public static void main(String[] a) throws Exception {
    LoadedModel m=ModelSources.open(Path.of(a[0]));
    EvoBpeTokenizer tok=new EvoBpeTokenizer(m.tokenizer().tokenToId(),m.tokenizer().bosTokenId(),m.tokenizer().eosTokenId(),m.tokenizer().unkTokenId(),m.tokenizer().padTokenId(),m.tokenizer().merges(),m.tokenizer().tokenTypes(),m.tokenizer().preTokenizer());
    List<String> lines=Files.readAllLines(Path.of(a[1]),StandardCharsets.UTF_8);
    try(PrintWriter out=new PrintWriter(Files.newBufferedWriter(Path.of(a[2]),StandardCharsets.UTF_8))){
      int idx=0;
      for(String line:lines){ if(line.isEmpty()) continue; String text=new String(Base64.getDecoder().decode(line),StandardCharsets.UTF_8); int[] ids=tok.encodeToArray(text);
        StringBuilder sb=new StringBuilder(); for(int i=0;i<ids.length;i++){if(i>0)sb.append(',');sb.append(ids[i]);}
        MessageDigest md=MessageDigest.getInstance("SHA-256"); md.update(sb.toString().getBytes(StandardCharsets.UTF_8));
        out.println("{\"index\":"+(idx++)+",\"count\":"+ids.length+",\"sha256\":\""+hex(md.digest())+"\"}");
      }
    }
    System.out.println("ENR_TOKENIZE_OK count="+lines.size());
  }
}
