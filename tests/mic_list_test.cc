#undef NDEBUG
#include <cassert>

#include "../tools/multimodal/mic_list.h"

int main() {
  using namespace mm;

  // macOS without a microphone, as FFmpeg 9 prints it: a screen is no microphone, and the errors are not either.
  const auto none = avfoundation_microphones(
      "[AVFoundation indev @ 0x1] AVFoundation video devices:\n"
      "[AVFoundation indev @ 0x1] [0] Capture screen 0\n"
      "[AVFoundation indev @ 0x1] AVFoundation audio devices:\n"
      "[in#0 @ 0x2] Error opening input: Input/output error\n"
      "Error opening input file .\n"
      "Error opening input files: Input/output error\n");
  assert(none && none->empty());

  // With microphones: the numbers are FFmpeg's, and a name may have brackets.
  const auto mac = avfoundation_microphones(
      "[AVFoundation indev @ 0x1] AVFoundation video devices:\n"
      "[AVFoundation indev @ 0x1] [0] FaceTime HD Camera\n"
      "[AVFoundation indev @ 0x1] [1] Capture screen 0\n"
      "[AVFoundation indev @ 0x1] AVFoundation audio devices:\n"
      "[AVFoundation indev @ 0x1] [0] MacBook Pro Microphone\n"
      "[AVFoundation indev @ 0x1] [1] USB Audio [Desk]\n"
      "[in#0 @ 0x2] Error opening input: Input/output error\n");
  assert(mac && mac->size() == 2);
  assert(microphone_list(*mac, true) ==
         "Microphones, for --mic NUMBER or NAME:\n  0  MacBook Pro Microphone\n  1  USB Audio [Desk]\n");

  // FFmpeg that could not list at all is not the same as no microphone.
  assert(!avfoundation_microphones("Unknown input format: 'avfoundation'\n"));

  // PulseAudio and PipeWire: a monitor records the speakers.
  const auto pulse = pulse_microphones(
      "Auto-detected sources for pulse:\n"
      "  alsa_output.pci-0000_00_1f.3.analog-stereo.monitor [Monitor of Built-in Audio Analog Stereo] (none)\n"
      "* alsa_input.pci-0000_00_1f.3.analog-stereo [Built-in Audio Analog Stereo] (none)\n"
      "  alsa_input.usb-Mic-00.mono-fallback [USB [Desk] Mono] (none)\n");
  assert(pulse && pulse->size() == 2);
  assert(microphone_list(*pulse, false) ==
         "Microphones, for --mic NAME:\n"
         "  alsa_input.pci-0000_00_1f.3.analog-stereo  Built-in Audio Analog Stereo  (default)\n"
         "  alsa_input.usb-Mic-00.mono-fallback  USB [Desk] Mono\n");
  assert(!pulse_microphones(
      "Auto-detected sources for pulse:\nCannot list sources: Generic error in an external library\n"));

  // FFmpeg 4.4, as on Ubuntu 22.04, ends a line after the description, and its complaint has a full stop.
  const auto older = pulse_microphones(
      "Auto-detected sources for pulse:\n"
      "  alsa_output.pci-0000_00_1f.3.analog-stereo.monitor [Monitor of Built-in Audio Analog Stereo]\n"
      "* alsa_input.pci-0000_00_1f.3.analog-stereo [Built-in Audio Analog Stereo]\n");
  assert(older && microphone_list(*older, false) ==
                      "Microphones, for --mic NAME:\n"
                      "  alsa_input.pci-0000_00_1f.3.analog-stereo  Built-in Audio Analog Stereo  (default)\n");
  assert(!pulse_microphones("Auto-detected sources for pulse:\nCannot list sources.\n"));
  const auto older_alsa =
      alsa_microphones("Auto-detected sources for alsa:\n  sysdefault:CARD=PCH [Default Audio Device]\n");
  assert(older_alsa && older_alsa->size() == 1);

  // ALSA: one line for each card.
  const auto alsa = alsa_microphones(
      "Auto-detected sources for alsa:\r\n"
      "  null [Discard all samples (playback) or generate zero samples (capture)] (none)\r\n"
      "  pipewire [PipeWire Sound Server] (none)\r\n"
      "* default [Default ALSA Output (currently PipeWire Media Server)] (none)\r\n"
      "  hw:CARD=PCH,DEV=0 [Direct hardware device without any conversions] (none)\r\n"
      "  plughw:CARD=PCH,DEV=0 [Hardware device with all software conversions] (none)\r\n"
      "  sysdefault:CARD=PCH [Default Audio Device] (none)\r\n"
      "  front:CARD=PCH,DEV=0 [Front output / input] (none)\r\n"
      "  dsnoop:CARD=PCH,DEV=0 [Direct sample snooping device] (none)\r\n");
  assert(alsa && microphone_list(*alsa, false) == "Microphones, for --mic NAME:\n  alsa:sysdefault:CARD=PCH\n");
  const auto no_card = alsa_microphones(
      "Auto-detected sources for alsa:\n"
      "  null [Discard all samples (playback) or generate zero samples (capture)] (none)\n");
  assert(no_card && no_card->empty());

  // --mic on Windows. A short name is not meant by a longer one that starts with it; a cut name is.
  const std::vector<WaveName> windows{{"Line In", false}, {"CABLE Output (VB-Audio Virtual", true}};
  assert(named_microphone(windows, "Line In") == 0u);
  assert(named_microphone(windows, "Line") == 0u);
  assert(!named_microphone(windows, "Line In 2"));
  assert(named_microphone(windows, "CABLE") == 1u);
  assert(named_microphone(windows, "CABLE Output (VB-Audio Virtual Cable)") == 1u);
  assert(named_microphone(windows, "1") == 1u);
  assert(!named_microphone(windows, "2"));
  assert(named_microphone({{"Line In", false}, {"Line In 2", false}}, "Line In 2") == 1u);
}
