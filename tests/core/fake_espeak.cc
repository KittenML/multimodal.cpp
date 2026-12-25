// An eSpeak that answers every text with a foreign word between language marks, tied as the real one ties them. A text
// with a digit comes back in braces, to show what was asked for at once.
#include <cctype>
#include <string>
#if defined(_WIN32)
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

EXPORT int espeak_Initialize(int, int, const char*, int) { return 24000; }
EXPORT int espeak_SetVoiceByName(const char*) { return 0; }
EXPORT int espeak_Terminate() { return 0; }
EXPORT const char* espeak_TextToPhonemes(const void** text, int, int) {
  static thread_local std::string heard;
  heard = static_cast<const char*>(*text);
  *text = nullptr;
  for (const char c : heard)
    if (std::isdigit(static_cast<unsigned char>(c))) return (heard = "{" + heard + "}").c_str();
  return "sə (^e^n)wiːk(^f^r) k(^e^n-^u^s)";
}
