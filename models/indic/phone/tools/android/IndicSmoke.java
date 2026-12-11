import com.kittenml.multimodal.Engine;
import com.kittenml.multimodal.Model;
import java.io.DataInputStream;
import java.io.FileInputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * indic-conformer through the Multimodal.cpp Android AAR (Java API -> JNI -> libmultimodal.so -> vcn-arm64 plugin), without
 * an APK: dex this with the AAR's classes.jar and run it with app_process.
 *   app_process -Djava.library.path=DIR DIR IndicSmoke PACK FIXTURES.bin [n_clips] [language] [options_json]
 * One JSON line per clip: wall ms of Model.transcribe (Java float[] in, JSON string out) and the transcript JSON.
 */
public class IndicSmoke {
  private static int le32(DataInputStream in) throws Exception {
    byte[] b = new byte[4];
    in.readFully(b);
    return ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).getInt();
  }

  private static String esc(String s) {
    StringBuilder o = new StringBuilder();
    for (char c : s.toCharArray()) {
      if (c == '"' || c == '\\') o.append('\\').append(c);
      else if (c < 0x20) o.append(String.format("\\u%04x", (int) c));
      else o.append(c);
    }
    return o.toString();
  }

  public static void main(String[] a) throws Exception {
    String pack = a[0], fx = a[1];
    int nmax = a.length > 2 ? Integer.parseInt(a[2]) : 1 << 30;
    String lang = a.length > 3 ? a[3] : "hi";
    String opts = a.length > 4 ? a[4] : null;
    System.out.println("{\"kind\":\"build_info\",\"info\":" + Engine.buildInfo() + "}");
    long t0 = System.nanoTime();
    try (Engine e = new Engine(0, null)) {
      Model m = e.load("indic-conformer", pack, opts);
      System.out.println("{\"kind\":\"load\",\"load_ms\":" + (System.nanoTime() - t0) / 1e6 + ",\"info\":" + m.info() + "}");
      try (DataInputStream in = new DataInputStream(new FileInputStream(fx))) {
        byte[] magic = new byte[4];
        in.readFully(magic);
        int n = le32(in);
        double sumMs = 0, sumAudio = 0;
        for (int i = 0; i < n && i < nmax; ++i) {
          byte[] id = new byte[le32(in)];
          in.readFully(id);
          int ns = le32(in);
          byte[] raw = new byte[ns * 2];
          in.readFully(raw);
          ByteBuffer bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
          float[] pcm = new float[ns];
          for (int k = 0; k < ns; ++k) pcm[k] = bb.getShort() / 32768.0f;
          long s0 = System.nanoTime();
          String r = m.transcribe(pcm, 16000, lang);
          double ms = (System.nanoTime() - s0) / 1e6, audio = ns / 16.0;
          if (i >= 3) { sumMs += ms; sumAudio += audio; }
          System.out.println("{\"kind\":\"req\",\"i\":" + i + ",\"id\":\"" + esc(new String(id, "UTF-8")) + "\",\"audio_ms\":"
              + audio + ",\"ms\":" + ms + ",\"result\":" + r + "}");
        }
        System.out.println("{\"kind\":\"summary\",\"path\":\"aar-jni\",\"rtf_after_3\":" + (sumAudio > 0 ? sumMs / sumAudio : 0) + "}");
      }
    }
  }
}
