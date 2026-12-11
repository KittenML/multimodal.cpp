package ai.kittenml.multimodal.sanophone;

/** ONNX Runtime arm (best generic runtime; KittenML Piper-signature ONNX export of amy); see native/ort_arm.h. */
final class OrtEngine {
    static { System.loadLibrary("sano_ort_jni"); }
    private OrtEngine() {}
    static native long createNative(String root, String libs, int threads, int spin);
    static native float[] generateNative(long handle, String text);
    static native void closeNative(long handle);
}
