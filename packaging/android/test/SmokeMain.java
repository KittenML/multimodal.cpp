import com.kittenml.multimodal.Engine;
import com.kittenml.multimodal.Model;

/**
 * AAR smoke on a phone without an APK: dex this with the AAR's classes.jar and run it with app_process
 * (packaging/android/smoke_device.sh). Loads every model named on the command line (name=pack) plus stub-tts and
 * stub-asr, synthesizes / transcribes, streams with an early cancel, and prints one JSON line per check.
 */
public class SmokeMain {
  public static void main(String[] args) throws Exception {
    System.out.println("{\"build_info\":" + Engine.buildInfo() + "}");
    try (Engine e = new Engine(2, null)) {
      Model tts = e.load("stub-tts", null, null);
      long t0 = System.nanoTime();
      byte[] pcm = tts.synthesize("Hello from the phone.", null, 7, 1.0f);
      byte[] pcm2 = tts.synthesize("Hello from the phone.", null, 7, 1.0f);
      System.out.println("{\"check\":\"stub-tts synthesize\",\"bytes\":" + pcm.length + ",\"repeat_identical\":"
          + java.util.Arrays.equals(pcm, pcm2) + ",\"ms\":" + (System.nanoTime() - t0) / 1e6 + "}");
      final int[] chunks = {0};
      tts.stream("A longer text that streams in several chunks so that the callback can cancel it early.", null, 7,
          1.0f, c -> ++chunks[0] < 2);
      System.out.println("{\"check\":\"stub-tts stream cancel\",\"chunks_before_cancel\":" + chunks[0] + "}");
      Model asr = e.load("stub-asr", null, null);
      float[] tone = new float[16000];
      for (int i = 0; i < tone.length; ++i) tone[i] = (float) (0.1 * Math.sin(2 * Math.PI * 440 * i / 16000.0));
      String transcript = asr.transcribe(tone, 16000, null);
      System.out.println("{\"check\":\"stub-asr transcribe\",\"result\":" + transcript + "}");
      String segmented = asr.transcribe(tone, 16000, null, null, Model.Timestamps.SEGMENT, null);
      String plain = asr.transcribe(tone, 16000, null, null, Model.Timestamps.NONE, null);
      if (!transcript.equals(segmented) || !plain.contains("\"segments\":[]")
          || !plain.contains("stub transcript: 16000 samples at 16000 Hz")) {
        throw new AssertionError("explicit ASR timestamp modes");
      }
      for (String a : args) {
        String[] kv = a.split("=", 2);
        long l0 = System.nanoTime();
        Model m = e.load(kv[0], kv.length > 1 ? kv[1] : null, null);
        double loadMs = (System.nanoTime() - l0) / 1e6;
        String info = m.info();
        if (info.contains("\"task\":\"tts\"")) {
          long s0 = System.nanoTime();
          byte[] out = m.synthesize("The quick brown fox jumps over the lazy dog.", null, 7, 1.0f);
          System.out.println("{\"check\":\"" + kv[0] + " synthesize\",\"info\":" + info + ",\"load_ms\":" + loadMs
              + ",\"bytes\":" + out.length + ",\"ms\":" + (System.nanoTime() - s0) / 1e6 + "}");
        } else {
          System.out.println("{\"check\":\"" + kv[0] + " load\",\"info\":" + info + ",\"load_ms\":" + loadMs + "}");
        }
      }
    }
    System.out.println("{\"result\":\"PASS\"}");
  }
}
