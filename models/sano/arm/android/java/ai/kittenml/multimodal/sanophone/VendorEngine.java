package ai.kittenml.multimodal.sanophone;

/** Vendor MIT runtime arm (plan SANO-22): Ampixa sanoTTS C runtime, single-threaded; see native/vendor_arm.h. */
final class VendorEngine {
    static { System.loadLibrary("sano_vendor_jni"); }
    private VendorEngine() {}
    static native long createNative(String root, String libs, int threads);
    static native float[] generateNative(long handle, String text);
    static native void closeNative(long handle);
}
