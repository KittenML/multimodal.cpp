// Registers the KittenTTS plugins that models/kitten_tts/CMakeLists.txt built (MM_KITTEN_TTS_PLUGINS).
#include "vc/model.h"
#include "vc/registry.h"

#ifdef MM_KITTEN_TTS_KITTEN
MM_DECLARE_PLUGINS(kitten);  // plugin.cc: the Lite engine
#endif
#ifdef MM_KITTEN_TTS_NATIVE
MM_DECLARE_PLUGINS(kitten_native);  // native_plugin.cc: the Lite engine
#endif
#ifdef MM_KITTEN_TTS_KITTEN2
MM_DECLARE_PLUGINS(kitten2);  // kt2n_plugin.cc (CUDA, HIP) or tq2_plugin.cc (TQ2_1 CPU SDK)
#endif

MM_DECLARE_PLUGINS(kitten_tts) {
#ifdef MM_KITTEN_TTS_KITTEN
  mm_register_plugins_kitten(registry);
#endif
#ifdef MM_KITTEN_TTS_NATIVE
  mm_register_plugins_kitten_native(registry);
#endif
#ifdef MM_KITTEN_TTS_KITTEN2
  mm_register_plugins_kitten2(registry);
#endif
  (void)registry;
}
