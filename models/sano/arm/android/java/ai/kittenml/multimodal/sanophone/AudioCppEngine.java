package ai.kittenml.multimodal.sanophone;

/** audio.cpp bar arm (JNI adapter, libvoiceboard_jni.so). Loaded only when this arm runs. */
final class AudioCppEngine {
    static { System.loadLibrary("voiceboard_jni"); }
    static native long createNative(String root, String library, int threads);
    static native float[] generateNative(long handle, String text);
    static native void closeNative(long handle);
}
