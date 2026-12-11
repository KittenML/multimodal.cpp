package com.kittenml.multimodal;

/**
 * One Multimodal.cpp engine on the phone's CPU. Load models with {@link #load}; close() frees everything.
 * Every method is thread-safe; synthesize/stream/transcribe block the calling thread (run them off the UI thread).
 */
public final class Engine implements AutoCloseable {
  static {
    System.loadLibrary("multimodal");
    System.loadLibrary("multimodal_jni");
  }

  private long handle;

  /** @param threads host worker threads (0 = default); @param cpuset e.g. "6-7" for the prime cores, or null. */
  public Engine(int threads, String cpuset) { this(threads, cpuset, null); }

  /** Creates an engine with an optional model registry JSON file on the device. */
  public Engine(int threads, String cpuset, String lanesJsonPath) {
    handle = nativeCreate(threads, cpuset, lanesJsonPath);
  }

  public Engine() { this(0, null); }

  /** JSON: version, git sha, ABI, ISA and the model plugins compiled into this AAR. */
  public static String buildInfo() { return nativeBuildInfo(); }

  /** Loads a model plugin (e.g. "kokoro", "mithi", "sano") from a pack directory on the device. */
  public Model load(String name, String pack, String optionsJson) {
    return new Model(this, nativeLoad(handle(), name, pack, optionsJson));
  }

  /** Loads a model using a mode from the engine's model registry. */
  public Model load(String name, String pack, String mode, String optionsJson) {
    return new Model(this, nativeLoadWithMode(handle(), name, pack, mode, optionsJson));
  }

  long handle() {
    if (handle == 0) throw new IllegalStateException("engine is closed");
    return handle;
  }

  @Override
  public synchronized void close() {
    if (handle != 0) {
      nativeDestroy(handle);
      handle = 0;
    }
  }

  private static native String nativeBuildInfo();
  private static native long nativeCreate(int threads, String cpuset, String lanesJsonPath);
  private static native void nativeDestroy(long engine);
  private static native long nativeLoad(long engine, String name, String pack, String optionsJson);
  private static native long nativeLoadWithMode(long engine, String name, String pack, String mode,
                                                String optionsJson);
}
