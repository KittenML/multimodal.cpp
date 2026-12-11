package com.kittenml.multimodal;

import java.nio.charset.StandardCharsets;

/** A loaded model. TTS: synthesize / stream (PCM s16le mono). ASR: transcribe (float32 mono) -> JSON. */
public final class Model {
  public enum Timestamps {
    DEFAULT(-1), NONE(0), SEGMENT(1), WORD(2);

    private final int value;

    Timestamps(int value) {
      this.value = value;
    }
  }

  private final Engine engine;
  private final long id;

  Model(Engine engine, long id) {
    this.engine = engine;
    this.id = id;
  }

  /** JSON: name, task (tts|asr), sample_rate, caps, backend, lane, tier (X|P). */
  public String info() { return nativeInfo(engine.handle(), id); }

  /** The whole utterance as one PCM buffer. seed < 0 = unseeded. */
  public byte[] synthesize(String text, String voice, long seed, float speed) {
    return nativeSynthesize(engine.handle(), id, text, voice, seed, seed >= 0, speed);
  }

  /** Synthesize with a language hint and model-specific request controls as JSON. */
  public byte[] synthesize(String text, String voice, long seed, float speed, String language, String controlJson) {
    return nativeSynthesizeWithOptions(engine.handle(), id, text, voice, seed, seed >= 0, speed,
                                       language, controlJson);
  }

  /** Streams PCM chunks to cb as the engine produces them; returns after the last chunk (or a cancel). */
  public void stream(String text, String voice, long seed, float speed, AudioCallback cb) {
    nativeStream(engine.handle(), id, text, voice, seed, seed >= 0, speed, cb);
  }

  /** Stream with the same request controls as synthesize. Delivery depends on the model's capabilities. */
  public void stream(String text, String voice, long seed, float speed, String language, String controlJson,
                     AudioCallback cb) {
    nativeStreamWithOptions(engine.handle(), id, text, voice, seed, seed >= 0, speed, language, controlJson, cb);
  }

  /** Offline transcription returning text, segments and any model-specific fields. */
  public String transcribe(float[] pcm, int sampleRate, String language) {
    return transcribe(pcm, sampleRate, language, null, Timestamps.DEFAULT, null);
  }

  /**
   * Transcribes audio with an optional initial prompt and model-specific JSON controls.
   * DEFAULT uses segment timestamps when the model advertises them.
   * Word timestamps, when supported, are returned in the model-specific fields.
   */
  public String transcribe(float[] pcm, int sampleRate, String language, String prompt,
                           Timestamps timestamps, String controlJson) {
    if (pcm == null || timestamps == null) {
      throw new IllegalArgumentException("PCM and timestamp mode are required");
    }
    byte[] result = nativeTranscribeWithOptions(engine.handle(), id, pcm, sampleRate, language,
                                                asrUtf8(prompt), timestamps.value, asrUtf8(controlJson));
    return new String(result, StandardCharsets.UTF_8);
  }

  private static byte[] asrUtf8(String value) {
    if (value == null) return null;
    if (value.indexOf('\0') >= 0) {
      throw new IllegalArgumentException("ASR options may not contain NUL");
    }
    return value.getBytes(StandardCharsets.UTF_8);
  }

  private static native String nativeInfo(long engine, long model);
  private static native byte[] nativeSynthesize(long engine, long model, String text, String voice, long seed,
                                                boolean hasSeed, float speed);
  private static native void nativeStream(long engine, long model, String text, String voice, long seed,
                                          boolean hasSeed, float speed, AudioCallback cb);
  private static native byte[] nativeSynthesizeWithOptions(long engine, long model, String text, String voice,
                                                           long seed, boolean hasSeed, float speed, String language,
                                                           String controlJson);
  private static native void nativeStreamWithOptions(long engine, long model, String text, String voice, long seed,
                                                     boolean hasSeed, float speed, String language, String controlJson,
                                                     AudioCallback cb);
  private static native byte[] nativeTranscribeWithOptions(long engine, long model, float[] pcm, int sampleRate,
                                                          String language, byte[] prompt, int timestamps,
                                                          byte[] controlJson);
}
