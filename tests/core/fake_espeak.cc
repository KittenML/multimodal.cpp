// An eSpeak that answers every text with a foreign word between language marks, tied as the real one ties them.
#if defined(_WIN32)
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

EXPORT int espeak_Initialize(int, int, const char*, int) { return 24000; }
EXPORT int espeak_SetVoiceByName(const char*) { return 0; }
EXPORT int espeak_Terminate() { return 0; }
EXPORT const char* espeak_TextToPhonemes(const void** text, int, int) {
  *text = nullptr;
  return "sə (^e^n)wiːk(^f^r) k(^e^n-^u^s)";
}
