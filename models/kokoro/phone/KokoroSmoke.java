import com.kittenml.multimodal.Engine;
import com.kittenml.multimodal.Model;

import java.io.BufferedReader;
import java.io.FileOutputStream;
import java.io.FileReader;
import java.util.ArrayList;
import java.util.List;

/**
 * Kokoro through the Multimodal.cpp Android AAR (classes.jar + libmultimodal.so + libmultimodal_jni.so + libmm_kokoro.so), run
 * on the phone with app_process (no APK): the Java API an app uses. Loads the kokoro plugin with phoneme input,
 * synthesizes the fixtures' phoneme strings (6th column of timed.tsv), writes s16le PCM per fixture and prints one JSON
 * line per request plus a summary (first request twice: repeat_identical).
 *   app_process -cp classes.dex / KokoroSmoke PACK TIMED_TSV OUT_DIR OPTIONS_JSON|file:PATH [THREADS]
 */
public class KokoroSmoke {
  public static void main(String[] args) throws Exception {
    String pack = args[0], tsv = args[1], out = args[2], opts = args[3];
    if (opts.startsWith("file:")) opts = new String(java.nio.file.Files.readAllBytes(java.nio.file.Paths.get(opts.substring(5))), "UTF-8").trim();
    int threads = args.length > 4 ? Integer.parseInt(args[4]) : 2;
    List<String[]> fx = new ArrayList<>();
    try (BufferedReader r = new BufferedReader(new FileReader(tsv))) {
      for (String line; (line = r.readLine()) != null; ) {
        String[] c = line.split("\t", -1);
        if (c.length >= 6) fx.add(new String[] {c[0], c[5]});
      }
    }
    System.out.println("{\"build_info\":" + Engine.buildInfo() + "}");
    try (Engine e = new Engine(threads, null)) {
      long l0 = System.nanoTime();
      Model m = e.load("kokoro", pack, opts);
      System.out.println("{\"load_ms\":" + (System.nanoTime() - l0) / 1e6 + ",\"info\":" + m.info() + "}");
      byte[] first = null;
      double totalMs = 0, totalAudio = 0;
      for (String[] f : fx) {
        long s0 = System.nanoTime();
        byte[] pcm = m.synthesize(f[1], "af_heart", 0, 1.0f);
        double ms = (System.nanoTime() - s0) / 1e6;
        totalMs += ms;
        totalAudio += pcm.length / 2 / 24000.0;
        if (first == null) first = pcm;
        try (FileOutputStream o = new FileOutputStream(out + "/" + f[0] + ".s16")) { o.write(pcm); }
        System.out.println("{\"id\":\"" + f[0] + "\",\"bytes\":" + pcm.length + ",\"ms\":" + ms + "}");
      }
      byte[] again = m.synthesize(fx.get(0)[1], "af_heart", 0, 1.0f);
      System.out.println("{\"summary\":true,\"requests\":" + fx.size() + ",\"rtf_agg\":" + (totalMs / 1000.0 / totalAudio)
          + ",\"repeat_identical\":" + java.util.Arrays.equals(first, again) + "}");
    }
    System.out.println("{\"result\":\"PASS\"}");
  }
}
