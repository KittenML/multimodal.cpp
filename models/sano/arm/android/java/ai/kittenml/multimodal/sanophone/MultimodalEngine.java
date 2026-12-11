package ai.kittenml.multimodal.sanophone;

/** Multimodal.cpp Sano arm (libsano_jni.so). Loaded only when this arm runs. */
final class MultimodalEngine {
    static { System.loadLibrary("sano_jni"); }
    static native long createNative(String root, String library, int threads, String pin, int fuse, String units, int spinUs);
    static native float[] generateNative(long handle, String text);
    static native double[] lastTimingsNative(long handle);
    static native void closeNative(long handle);
}
