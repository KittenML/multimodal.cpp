package ai.kittenml.multimodal.sanophone;

import android.app.Activity;
import android.app.ActivityManager;
import android.os.*;
import android.widget.*;
import org.json.*;
import java.io.*;
import java.nio.*;
import java.security.MessageDigest;
import java.util.*;

/**
 * sano-phone A/B harness: one fresh app process runs one round of one arm (audio.cpp bar or Multimodal.cpp).
 * The app processes the shared fixtures (1 cold, 6 warmup,
 * 6 timed), same request span (request start -> generate -> f32le write + fsync -> complete, on
 * SystemClock.elapsedRealtimeNanos), same 100 ms memory sampler (/proc/self/status). Changes: the arm, thread
 * count and round label come from intent extras; a round writes evidence/<label>/; the Multimodal.cpp arm also records
 * its in-engine G2P and synthesis ms.
 * updated arms: "aar" = the production path, Multimodal.cpp's "sano" plugin through the Multimodal.cpp Android AAR
 * (com.kittenml.multimodal.Engine/Model over multimodal.h; Model.synthesize returns s16le, converted to float here and
 * written as f32le like every arm, so the conversion is charged to this arm); "aarstream" = the same AAR's streaming
 * call (Model.stream, exact units; records the first chunk); "vendor" = the Ampixa sanoTTS MIT C runtime (SANO-22,
 * 1 thread); "multimodal" = the initial direct JNI (parity reference only). "fixtures" picks the bundle's fixture file
 * (default fixtures.json; quality captures use quality152.json with "deadline" raised).
 * Start: am start -n ai.kittenml.multimodal.sanophone/.MainActivity --es engine aar|aarstream|audiocpp|audiocpphead|ort|vendor|multimodal
 *        --ei threads 2 --es label r00-vp-t2 [--es pin 7,6] [--ei fuse 7] [--es units 64 | s:16,32,64] [--ei spin 200]
 *        [--es fixtures quality152.json] [--ei deadline 900] [--ei ortspin 0] --ez start true
 */
public final class MainActivity extends Activity {
    private static final String PROCESS_NONCE = UUID.randomUUID().toString();
    private TextView state; private Button start; private File evidence;
    private volatile boolean sampling = false;
    private String engine = "none", label = "unset", pin = "", units = "", fixturesName = "fixtures.json", gguf = "", pcmFmt = "f32"; private int threads = 2, fuse = 7, spin = 0, deadlineS = 240, ortSpin = 1;
    private com.kittenml.multimodal.Engine aarEngine; private com.kittenml.multimodal.Model aarModel; private long firstChunkNs = -1;
    private static long now() { return SystemClock.elapsedRealtimeNanos(); }
    private void status(String text) { runOnUiThread(() -> { state.setText(text); state.setContentDescription(text); }); }
    @Override public void onCreate(Bundle b) {
        super.onCreate(b); getWindow().addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        LinearLayout box = new LinearLayout(this); box.setOrientation(LinearLayout.VERTICAL);
        state = new TextView(this); state.setContentDescription("READY"); state.setText("READY");
        start = new Button(this); start.setText("Run round"); start.setContentDescription("voice-start");
        box.addView(state); box.addView(start); setContentView(box);
        evidence = new File(Objects.requireNonNull(getExternalFilesDir(null)), "evidence"); evidence.mkdirs();
        android.content.Intent it = getIntent();
        if (it.getStringExtra("engine") != null) engine = it.getStringExtra("engine");
        if (it.getStringExtra("label") != null) label = it.getStringExtra("label");
        if (it.getStringExtra("pin") != null) pin = it.getStringExtra("pin");
        if (it.getStringExtra("units") != null) units = it.getStringExtra("units");
        threads = it.getIntExtra("threads", 2); fuse = it.getIntExtra("fuse", 7); spin = it.getIntExtra("spin", 0);
        if (it.getStringExtra("fixtures") != null) fixturesName = it.getStringExtra("fixtures");
        if (it.getStringExtra("gguf") != null) gguf = it.getStringExtra("gguf"); if (!gguf.matches("[A-Za-z0-9_.-]{0,60}")) gguf = "";
        if ("s16".equals(it.getStringExtra("pcmfmt"))) pcmFmt = "s16";
        ortSpin = it.getIntExtra("ortspin", 1); deadlineS = it.getIntExtra("deadline", 240);
        start.setOnClickListener(v -> { start.setEnabled(false); new Thread(this::runRound, "voice-bench").start(); });
        if (it.getBooleanExtra("start", false)) start.post(() -> start.performClick());
    }
    private static byte[] read(InputStream in, int max) throws Exception {
        ByteArrayOutputStream out = new ByteArrayOutputStream(); byte[] buf = new byte[65536]; int n;
        while ((n = in.read(buf)) != -1) { if (out.size() + n > max) throw new IOException("input cap"); out.write(buf, 0, n); } return out.toByteArray();
    }
    private static String hex(byte[] raw) { StringBuilder s = new StringBuilder(); for (byte b : raw) s.append(String.format(Locale.ROOT, "%02x", b & 255)); return s.toString(); }
    private static String sha(File f) throws Exception { MessageDigest d = MessageDigest.getInstance("SHA-256"); try (InputStream in = new FileInputStream(f)) { byte[] buf = new byte[65536]; int n; while ((n = in.read(buf)) != -1) d.update(buf, 0, n); } return hex(d.digest()); }
    private static void write(File f, byte[] bytes) throws Exception { if (!f.createNewFile()) throw new IOException("output exists"); try (FileOutputStream out = new FileOutputStream(f)) { out.write(bytes); out.getFD().sync(); } }
    private static void json(File f, JSONObject o) throws Exception { write(f, o.toString().getBytes("UTF-8")); }
    private File assets() throws Exception {
        File root = new File(getFilesDir(), "bundle"); root.mkdirs();
        JSONObject manifest = new JSONObject(new String(read(getAssets().open("bundle-manifest.json"), 1048576), "UTF-8"));
        JSONObject files = manifest.getJSONObject("files"); Iterator<String> keys = files.keys();
        while (keys.hasNext()) {
            String name = keys.next(); if (name.startsWith("/") || name.contains("..") || name.contains("\\")) throw new IOException("asset path");
            File out = new File(root, name); out.getParentFile().mkdirs();
            if (!out.exists()) try (InputStream in = getAssets().open("bundle/" + name); FileOutputStream dst = new FileOutputStream(out)) { byte[] b = new byte[65536]; int n; while ((n = in.read(b)) != -1) dst.write(b, 0, n); dst.getFD().sync(); }
            if (!sha(out).equals(files.getJSONObject(name).getString("sha256")) || out.length() != files.getJSONObject(name).getLong("bytes")) throw new IOException("asset hash");
        } return root;
    }
    private JSONObject memory() throws Exception {
        Debug.MemoryInfo m = new Debug.MemoryInfo(); Debug.getMemoryInfo(m); PowerManager pm = (PowerManager) getSystemService(POWER_SERVICE);
        JSONObject o = new JSONObject(); o.put("time_ns", now()); o.put("process_pss_bytes", m.getTotalPss() * 1024L); o.put("native_heap_allocated_bytes", Debug.getNativeHeapAllocatedSize()); o.put("thermal_status", pm.getCurrentThermalStatus());
        try (InputStream in = new FileInputStream("/proc/self/status")) { o.put("proc_status", new String(read(in, 32768), "UTF-8")); }
        return o;
    }
    private JSONObject hardware() throws Exception {
        ActivityManager.MemoryInfo m = new ActivityManager.MemoryInfo(); ((ActivityManager) getSystemService(ACTIVITY_SERVICE)).getMemoryInfo(m);
        JSONObject o = memory(); o.put("pid", android.os.Process.myPid()); o.put("process_nonce", PROCESS_NONCE); o.put("build_fingerprint", Build.FINGERPRINT); o.put("device", Build.DEVICE); o.put("model", Build.MODEL); o.put("manufacturer", Build.MANUFACTURER); o.put("hardware", Build.HARDWARE); o.put("os_release", Build.VERSION.RELEASE); o.put("sdk", Build.VERSION.SDK_INT); o.put("abis", new JSONArray(Arrays.asList(Build.SUPPORTED_ABIS))); o.put("physical_memory_total_bytes", m.totalMem); o.put("available_memory_bytes", m.availMem);
        if (Build.VERSION.SDK_INT >= 31) { o.put("soc_manufacturer", Build.SOC_MANUFACTURER); o.put("soc_model", Build.SOC_MODEL); }
        o.put("backend", "cpu"); o.put("engine", engine); o.put("threads", threads); o.put("pin", pin); o.put("fuse", fuse); o.put("units", units); o.put("spin_us", spin); o.put("label", label); o.put("fixtures", fixturesName); o.put("gguf", gguf); o.put("pcm_format", pcmFmt); o.put("ort_spin", ortSpin); o.put("NPU", "NOT RUN");
        if (engine.startsWith("aar")) o.put("multimodal_build_info", new JSONObject(com.kittenml.multimodal.Engine.buildInfo())); return o;
    }
    // lanes.json for the AAR engine: the built-in table does not list the GPL "sano" plugin.
    private static final String LANES = "{\"schema\":\"multimodal.lanes.v1\",\"notes\":\"sano-phone app harness\",\"entries\":[{\"model\":\"sano\",\"lane\":\"android-arm64\",\"mode\":\"default\",\"backend\":\"arm-sano\",\"tier\":\"X\",\"precision\":\"fp32\",\"evidence\":\"sano-phone-s003\",\"status\":\"active\"}]}";
    private long create(File root) throws Exception {
        String libs = getApplicationInfo().nativeLibraryDir;
        if (engine.equals("audiocpp")) return AudioCppEngine.createNative(root.getPath(), libs, threads);
        if (engine.equals("audiocpphead")) return AudioCppHeadEngine.createNative(root.getPath(), libs, threads);
        if (engine.equals("multimodal")) return MultimodalEngine.createNative(root.getPath(), libs, threads, pin, fuse, units, spin);
        if (engine.equals("vendor")) return VendorEngine.createNative(root.getPath(), libs, threads);
        if (engine.equals("ort")) return OrtEngine.createNative(root.getPath(), libs, threads, ortSpin);
        if (engine.equals("aar") || engine.equals("aarstream")) {
            File lanes = new File(getFilesDir(), "lanes.json");
            if (!lanes.exists()) write(lanes, LANES.getBytes("UTF-8"));
            JSONObject opt = new JSONObject(); opt.put("threads", threads); opt.put("fuse_banks", fuse); opt.put("spin_us", spin);
            opt.put("espeak_library", libs + "/libespeak-ng.so"); opt.put("espeak_data", root.getPath() + "/espeak-ng-data");
            if (!pin.isEmpty()) opt.put("pin", pin);
            if (!gguf.isEmpty()) opt.put("gguf", root.getPath() + "/amy/" + gguf);
            if (!units.isEmpty()) { String u = units.startsWith("s:") ? units.substring(2) : units; opt.put("units", engine.equals("aar")); opt.put("unit_frames", u); if (units.startsWith("s:")) opt.put("prefix_single", true); }
            aarEngine = new com.kittenml.multimodal.Engine(threads, null, lanes.getPath());
            // Multimodal.cpp's pack = bundle/vcpack (pre-packed weights + config.json); audio.cpp keeps bundle/amy, which must
            // hold one GGUF only (audio.cpp refuses a model dir with 2 GGUF files). "--es gguf amy-f32.gguf" loads the
            // original GGUF from bundle/amy instead (load-time attribution row).
            aarModel = aarEngine.load("sano", root.getPath() + "/vcpack", opt.toString());
            return 1;
        }
        throw new IOException("unknown engine " + engine);
    }
    private static float[] s16ToFloat(byte[] pcm) {
        ByteBuffer b = ByteBuffer.wrap(pcm).order(ByteOrder.LITTLE_ENDIAN); float[] out = new float[pcm.length / 2];
        for (int i = 0; i < out.length; i++) out[i] = b.getShort() / 32767.0f;  // exact inverse of lrint(x * 32767)
        return out;
    }
    private float[] generate(long h, String text) throws Exception {
        firstChunkNs = -1;
        if (engine.equals("audiocpp")) return AudioCppEngine.generateNative(h, text);
        if (engine.equals("audiocpphead")) return AudioCppHeadEngine.generateNative(h, text);
        if (engine.equals("multimodal")) return MultimodalEngine.generateNative(h, text);
        if (engine.equals("vendor")) return VendorEngine.generateNative(h, text);
        if (engine.equals("ort")) return OrtEngine.generateNative(h, text);
        if (engine.equals("aar")) return s16ToFloat(aarModel.synthesize(text, null, -1, 1.0f));
        if (engine.equals("aarstream")) {
            final ByteArrayOutputStream acc = new ByteArrayOutputStream();
            aarModel.stream(text, null, -1, 1.0f, chunk -> { if (firstChunkNs < 0) firstChunkNs = now(); acc.write(chunk, 0, chunk.length); return true; });
            return s16ToFloat(acc.toByteArray());
        }
        throw new IOException("unknown engine " + engine);
    }
    private void close(long h) {
        if (engine.equals("audiocpp")) AudioCppEngine.closeNative(h);
        else if (engine.equals("audiocpphead")) AudioCppHeadEngine.closeNative(h);
        else if (engine.equals("multimodal")) MultimodalEngine.closeNative(h);
        else if (engine.equals("vendor")) VendorEngine.closeNative(h);
        else if (engine.equals("ort")) OrtEngine.closeNative(h);
        else { aarModel = null; if (aarEngine != null) aarEngine.close(); aarEngine = null; }
    }
    private void request(long handle, JSONObject input, String phase, File round, OutputStream ledger) throws Exception {
        String id = input.getString("id"), text = input.getString("text"); if (!id.matches("[A-Za-z0-9_-]{1,80}") || text.length() > 1200) throw new IOException("fixture cap");
        JSONObject row = new JSONObject(); row.put("id", id); row.put("phase", phase); row.put("text", text); row.put("request_start_ns", now());
        float[] pcm = generate(handle, text); long ready = now();
        if (pcm.length == 0 || pcm.length > 22050 * 90) throw new IOException("PCM size");
        boolean s16 = pcmFmt.equals("s16");  // quality captures only (never timed claims): int16 = rint(clamp(x) * 32767), the plugin's own PCM conversion
        ByteBuffer chunk = ByteBuffer.allocate(65536).order(ByteOrder.LITTLE_ENDIAN); File f = new File(round, phase + "-" + id + (s16 ? ".s16le" : ".f32le")); if (!f.createNewFile()) throw new IOException("PCM exists");
        try (FileOutputStream out = new FileOutputStream(f)) { for (float sample : pcm) { if (!Float.isFinite(sample)) throw new IOException("nonfinite PCM"); if (chunk.remaining() < 4) { out.write(chunk.array(), 0, chunk.position()); chunk.clear(); } if (s16) chunk.putShort((short) Math.rint(Math.max(-1.0f, Math.min(1.0f, sample)) * 32767.0f)); else chunk.putFloat(sample); } out.write(chunk.array(), 0, chunk.position()); out.getFD().sync(); }
        long finished = now(); row.put("pcm_ready_ns", ready); row.put("complete_ns", finished); row.put("samples", pcm.length); row.put("sample_rate", 22050); row.put("channels", 1); row.put("duration_seconds", pcm.length / 22050.0); row.put("pcm_sha256", sha(f)); row.put("pcm_file", f.getName()); row.put("rtf_including_output_delivery", (finished - row.getLong("request_start_ns")) / 1e9 / (pcm.length / 22050.0));
        row.put("ttfa_pcm_ready_ns", ready - row.getLong("request_start_ns"));
        if (engine.equals("multimodal")) { double[] t = MultimodalEngine.lastTimingsNative(handle); row.put("engine_g2p_ms", t[0]); row.put("engine_synth_ms", t[1]); row.put("engine_first_unit_ms", t[2]); }
        if (firstChunkNs > 0) row.put("first_chunk_ns", firstChunkNs - row.getLong("request_start_ns"));
        ledger.write((row.toString() + "\n").getBytes("UTF-8")); ledger.flush(); ((FileOutputStream) ledger).getFD().sync();
    }
    private void runRound() {
        File dir = new File(evidence, label); long handle = 0; Thread sampler = null; boolean succeeded = false;
        try {
            if (!label.matches("[A-Za-z0-9_-]{1,60}") || !dir.mkdir()) throw new IOException("label invalid or already used");
            json(new File(dir, "start.json"), hardware()); status("RUNNING " + label);
            File root = assets(); if (!fixturesName.matches("[A-Za-z0-9_.-]{1,60}")) throw new IOException("fixtures name"); JSONObject fixtures = new JSONObject(new String(read(new FileInputStream(new File(root, fixturesName)), 4194304), "UTF-8"));
            json(new File(dir, "preload.json"), memory());
            sampling = true; final File rd = dir;
            sampler = new Thread(() -> { try (FileOutputStream out = new FileOutputStream(new File(rd, "memory.jsonl"))) { while (sampling) { out.write((memory().toString() + "\n").getBytes("UTF-8")); out.flush(); Thread.sleep(100); } out.getFD().sync(); } catch (Exception e) { try { json(new File(rd, "sampler-failure.json"), new JSONObject().put("error", e.getClass().getSimpleName())); } catch (Exception ignored) {} } }, "memory-sampler"); sampler.start();
            long coldStart = now(); handle = create(root); long loaded = now();
            try (FileOutputStream rows = new FileOutputStream(new File(dir, "requests.jsonl"))) {
                request(handle, fixtures.getJSONObject("cold"), "cold", dir, rows);
                for (String phase : new String[]{"warmup", "timed"}) { JSONArray values = fixtures.optJSONArray(phase); if (values == null) continue; for (int i = 0; i < values.length(); i++) { if (now() - coldStart > deadlineS * 1000000000L) throw new IOException("round deadline"); request(handle, values.getJSONObject(i), phase, dir, rows); } }
            }
            json(new File(dir, "timing.json"), new JSONObject().put("cold_model_start_ns", coldStart).put("model_loaded_ns", loaded).put("model_load_ns", loaded - coldStart).put("frontend_inside_each_request", true).put("precomputed_inputs", false));
            json(new File(dir, "postrun.json"), memory());
            close(handle); handle = 0; sampling = false; sampler.join(2000); if (sampler.isAlive()) throw new IOException("sampler cleanup");
            if (new File(dir, "sampler-failure.json").exists()) throw new IOException("sampler failed");
            json(new File(dir, "end.json"), hardware());
            succeeded = true;
        } catch (Throwable e) { try { json(new File(dir, "failure.json"), new JSONObject().put("error_type", e.getClass().getSimpleName()).put("error", String.valueOf(e.getMessage()))); } catch (Exception ignored) {} }
        finally {
            sampling = false; if (handle != 0) close(handle);
            try { if (sampler != null) sampler.join(2000); if (sampler != null && sampler.isAlive()) succeeded = false;
                JSONObject index = new JSONObject(); JSONArray files = new JSONArray(); for (File f : Objects.requireNonNull(dir.listFiles())) { JSONObject x = new JSONObject(); x.put("name", f.getName()); x.put("bytes", f.length()); x.put("sha256", sha(f)); files.put(x); } index.put("label", label); index.put("engine", engine); index.put("threads", threads); index.put("process_nonce", PROCESS_NONCE); index.put("files", files); index.put("status", succeeded ? "CAPTURE COMPLETE" : "FAILED; partial evidence retained"); json(new File(dir, "index.json"), index);
            } catch (Exception ignored) { succeeded = false; } status((succeeded ? "COMPLETE " : "FAILED ") + label);
        }
    }
}
