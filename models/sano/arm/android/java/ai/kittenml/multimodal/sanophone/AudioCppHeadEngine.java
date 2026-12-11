package ai.kittenml.multimodal.sanophone;

/** audio.cpp upstream HEAD arm (fairness row; libvoiceboard_head_jni.so -> libaudiocpp_head.so). Loaded only when this arm runs. */
final class AudioCppHeadEngine {
    static { System.loadLibrary("voiceboard_head_jni"); }
    static native long createNative(String root, String library, int threads);
    static native float[] generateNative(long handle, String text);
    static native void closeNative(long handle);
}
