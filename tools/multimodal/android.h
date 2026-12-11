#pragma once

#if defined(__ANDROID__)
namespace mm {

// Fill MULTIMODAL_HOME, TMPDIR and SSL_CERT_FILE when an Android shell (Termux or adb) leaves them unusable.
void prepare_android_environment();
// The number of performance cores to use out of the available ones (big and mid clusters, not LITTLE).
unsigned android_performance_cores(unsigned available);

}  // namespace mm
#endif
